import os
import time
import argparse
from pathlib import Path
import cv2
import torch
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# ==============================================================================
# 1. EVALUACIÓN DE UN VIDEO INDIVIDUAL CON YOLOV11
# ==============================================================================
def evaluar_video(video_path, model, device, conf_thresh=0.5, min_consecutive_frames=3):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, 0.0, 0, 0.0

    caida_detectada = False
    max_fall_conf = 0.0
    consecutive_fall_count = 0
    total_frames = 0

    t_inicio = time.perf_counter()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        # Inferencia con YOLOv11 (resolución 640x640)
        results = model(
            frame,
            conf=conf_thresh,
            iou=0.45,
            imgsz=640,
            device=device,
            verbose=False
        )

        frame_has_fall = False
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    conf = float(boxes.conf[i].cpu().numpy())

                    # Clase 0 corresponde a "Fallen"
                    if cls_id == 0:
                        frame_has_fall = True
                        if conf > max_fall_conf:
                            max_fall_conf = conf

        # Validación temporal consecutiva
        if frame_has_fall:
            consecutive_fall_count += 1
            if consecutive_fall_count >= min_consecutive_frames:
                caida_detectada = True
        else:
            consecutive_fall_count = 0

    cap.release()
    duracion = time.perf_counter() - t_inicio
    return caida_detectada, max_fall_conf, total_frames, duracion

# ==============================================================================
# 2. EJECUTOR DEL BENCHMARK
# ==============================================================================
def run_benchmark(archive_path, csv_punpayut_path, conf_thresh=0.5, min_consecutive=3, device="auto"):
    # 1. Resolver dispositivo de cómputo (GPU/CPU)
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    print(f"Dispositivo de cómputo seleccionado: {resolved_device.upper()}")

    # 2. Descargar y cargar el modelo YOLOv11 desde Hugging Face
    repo_id = "melihuzunoglu/human-fall-detection"
    filename = "best.pt"
    print(f"Descargando/Cargando modelo YOLOv11 desde Hugging Face ({repo_id})...")
    
    model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    model = YOLO(model_path)
    print(f"Modelo cargado exitosamente desde: {model_path}")

    # 3. Cargar la lista de 1000 videos de referencia
    if not os.path.exists(csv_punpayut_path):
        raise FileNotFoundError(f"No se encontró el archivo CSV de referencia: {csv_punpayut_path}")

    df_ref = pd.read_csv(csv_punpayut_path)
    print(f"Cargados {len(df_ref)} videos de referencia desde '{csv_punpayut_path}'")

    fall_dir = os.path.join(archive_path, "Fall", "Raw_Video")
    no_fall_dir = os.path.join(archive_path, "No_Fall", "Raw_Video")

    print("\n" + "="*65)
    print(f"🚀 INICIANDO BENCHMARK: medtrix-AI (YOLOv11 Fall Detection)")
    print(f"📁 Total Videos a procesar:   {len(df_ref)}")
    print(f"🎯 Umbral de Confianza:      {conf_thresh * 100:.0f}%")
    print(f"⏱️ Mínimo Frames Consecutivos: {min_consecutive}")
    print("="*65 + "\n")

    resultados = []
    tp, fn, tn, fp = 0, 0, 0, 0
    total_frames_procesados = 0
    tiempo_total_procesamiento = 0.0

    for i, row in df_ref.iterrows():
        video_name = row["Video"]
        clase_real = row["Clase_Real"]

        if clase_real == "Fall":
            v_path = os.path.join(fall_dir, video_name)
        else:
            v_path = os.path.join(no_fall_dir, video_name)

        if not os.path.exists(v_path):
            print(f"⚠️ Video no encontrado: {v_path}")
            continue

        detected, max_conf, frames, dur = evaluar_video(
            v_path, model, resolved_device, conf_thresh, min_consecutive
        )

        total_frames_procesados += frames
        tiempo_total_procesamiento += dur
        fps_video = frames / dur if dur > 0 else 0

        # Matriz de Confusión
        if clase_real == "Fall":
            if detected:
                tp += 1
                estado = "✅ Verdadero Positivo (TP)"
            else:
                fn += 1
                estado = "❌ Falso Negativo (FN)"
        else:
            if not detected:
                tn += 1
                estado = "✅ Verdadero Negativo (TN)"
            else:
                fp += 1
                estado = "⚠️ Falso Positivo (FP)"

        resultados.append({
            "Video": video_name, "Clase_Real": clase_real, "Detectado": detected,
            "Max_Confianza": round(max_conf, 4), "Frames": frames,
            "FPS": round(fps_video, 2), "Resultado": estado
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(df_ref):
            print(f"[{i + 1:4d}/{len(df_ref)}] {video_name:<20} -> {estado:<28} (Conf Max: {max_conf*100:5.1f}% | {fps_video:4.1f} FPS)")

    # ==============================================================================
    # 3. CÁLCULO DE MÉTRICAS GLOBALES
    # ==============================================================================
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fps_global = total_frames_procesados / tiempo_total_procesamiento if tiempo_total_procesamiento > 0 else 0

    print("\n" + "="*65)
    print("📊 RESULTADOS FINALES: EVALUACIÓN CUANTITATIVA (MEDTRIX-AI / YOLOV11)")
    print("="*65)
    print(f"Total Videos Procesados:          {total}")
    print(f"Total Fotogramas (Frames):        {total_frames_procesados}")
    print(f"Tiempo Total de Procesamiento:    {tiempo_total_procesamiento:.2f} s ({tiempo_total_procesamiento/60:.2f} min)")
    print(f"Velocidad Promedio de Inferencia: {fps_global:.2f} FPS")
    print("-" * 65)
    print(f"Matriz de Confusión:")
    print(f"  Verdaderos Positivos (TP) [Caída detectada]:   {tp}")
    print(f"  Falsos Negativos     (FN) [Caída omitida]:     {fn}")
    print(f"  Verdaderos Negativos (TN) [Normal respetado]:  {tn}")
    print(f"  Falsos Positivos     (FP) [Falsa alarma]:      {fp}")
    print("-" * 65)
    print(f"Exactitud    (Accuracy):          {accuracy * 100:.2f}%")
    print(f"Precisión    (Precision):         {precision * 100:.2f}%")
    print(f"Sensibilidad (Recall / TPR):      {recall * 100:.2f}%")
    print(f"F1-Score:                         {f1 * 100:.2f}%")
    print("="*65)

    out_csv = "metricas_medtrix_dataset.csv"
    pd.DataFrame(resultados).to_csv(out_csv, index=False)
    print(f"\n📁 Reporte guardado en: '{out_csv}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark medtrix-AI YOLOv11 sobre los 1000 videos")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Ruta a la carpeta 'archive'")
    parser.add_argument("--ref_csv", type=str, default="metricas_punpayut_dataset.csv", help="Ruta al CSV de referencia")
    parser.add_argument("--conf", type=float, default=0.5, help="Umbral de confianza para detección")
    parser.add_argument("--consecutive", type=int, default=3, help="Mínimo de frames consecutivos para confirmar caída")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Dispositivo")
    args = parser.parse_args()

    run_benchmark(
        archive_path=args.dataset_dir,
        csv_punpayut_path=args.ref_csv,
        conf_thresh=args.conf,
        min_consecutive=args.consecutive,
        device=args.device
    )