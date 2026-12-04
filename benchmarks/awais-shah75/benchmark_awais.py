import os
import time
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import pandas as pd

# Importamos los módulos modulares desde el script original del repositorio
from fall_detection_all_in_one import (
    PoseDetector,
    OcclusionEngine,
    KinematicExtractor,
    SimpleTracker,
    FallStateMachine
)

# ==============================================================================
# 1. EVALUACIÓN DE UN VIDEO INDIVIDUAL (HEADLESS, SIN RENDERIZADO VISUAL)
# ==============================================================================
def evaluar_video(video_path, detector, device, conf_thresh=0.35):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, 0.0, 0, 0.0

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 or np.isnan(video_fps) or video_fps > 120:
        video_fps = 30.0

    # Inicializamos instancias limpias por video para evitar contaminación histórica
    tracker = SimpleTracker(iou_thresh=0.25, max_missing=20)
    occlusion_engine = OcclusionEngine(conf_threshold=0.25)
    kinematics = KinematicExtractor(fps=video_fps)
    # Configuramos inactividad reactiva para evaluar clips de corta y mediana duración
    state_machine = FallStateMachine(
        fps=video_fps,
        fall_velocity_thresh=1.2,
        flat_angle_thresh=55.0,
        inactivity_sec=1.5
    )

    caida_detectada = False
    max_v_descent = 0.0
    total_frames = 0

    t_inicio = time.perf_counter()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        total_frames += 1

        # 1. Estimación de Pose con YOLOv8-Pose
        detections = detector.detect(frame)
        tracklets = tracker.update(detections)

        for track in tracklets:
            curr_bbox = track.bbox_history[-1]
            raw_kps = track.raw_kps_history[-1]

            # 2. Imputación Cinemática ante Oclusiones
            imputed_kps, occ_mask, occ_stats = occlusion_engine.process_keypoints(
                current_kps=raw_kps,
                history_kps=track.imputed_kps_history,
                bbox=curr_bbox
            )
            track.imputed_kps_history[-1] = imputed_kps

            centroid = ((curr_bbox[0] + curr_bbox[2]) / 2.0, (curr_bbox[1] + curr_bbox[3]) / 2.0)
            in_zone, zone_name = occlusion_engine.is_in_occlusion_zone(centroid)
            track.in_occlusion_zone = in_zone
            track.occlusion_zone_name = zone_name

            # 3. Extracción de Métricas Cinemáticas (Ángulo, Velocidad Vertical, etc.)
            features = kinematics.extract_features(
                keypoints_history=track.imputed_kps_history,
                bbox_history=track.bbox_history,
                occlusion_stats=occ_stats
            )

            v_y = features.get("vertical_velocity", 0.0)
            if v_y > max_v_descent:
                max_v_descent = v_y

            # 4. Transición en la Máquina de Estados (FSM)
            state, state_info = state_machine.step(track, features, occ_stats)

            # Si la FSM registra el evento dinámico o caída confirmada
            if state in [
                FallStateMachine.STATE_FALL_DETECTED,
                FallStateMachine.STATE_IMPACT,
                FallStateMachine.STATE_CONFIRMED_FALL
            ]:
                caida_detectada = True

    cap.release()
    duracion = time.perf_counter() - t_inicio
    return caida_detectada, max_v_descent, total_frames, duracion

# ==============================================================================
# 2. EJECUTOR PRINCIPAL DEL BENCHMARK
# ==============================================================================
def run_benchmark(archive_path, csv_punpayut_path, model_name="yolov8n-pose.pt", conf=0.35, device="auto"):
    # Resolver dispositivo
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device
    print(f"⚙️ Dispositivo de cómputo: {resolved_device.upper()}")

    # Cargar detector de pose YOLOv8
    detector = PoseDetector(model_name=model_name, conf_thresh=conf, device=resolved_device)

    # Cargar lista de 1.000 videos idénticos
    if not os.path.exists(csv_punpayut_path):
        raise FileNotFoundError(f"No se encontró el archivo CSV de referencia: {csv_punpayut_path}")

    df_ref = pd.read_csv(csv_punpayut_path)
    print(f"Cargados {len(df_ref)} videos de referencia desde '{csv_punpayut_path}'")

    fall_dir = os.path.join(archive_path, "Fall", "Raw_Video")
    no_fall_dir = os.path.join(archive_path, "No_Fall", "Raw_Video")

    print("\n" + "="*65)
    print(f"🚀 INICIANDO BENCHMARK: AwaisShah75 (YOLOv8-Pose + Cinemática FSM)")
    print(f"📁 Total Videos a procesar: {len(df_ref)}")
    print(f"🎯 Umbral Confianza Pose:   {conf * 100:.0f}%")
    print("="*65 + "\n")

    resultados = []
    tp, fn, tn, fp = 0, 0, 0, 0
    total_frames_procesados = 0
    tiempo_total_procesamiento = 0.0

    for i, row in df_ref.iterrows():
        video_name = row["Video"]
        clase_real = row["Clase_Real"]

        v_path = os.path.join(fall_dir if clase_real == "Fall" else no_fall_dir, video_name)

        if not os.path.exists(v_path):
            print(f"⚠️ Video no encontrado: {v_path}")
            continue

        detected, max_v, frames, dur = evaluar_video(
            v_path, detector, resolved_device, conf_thresh=conf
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
            "Max_V_Descent": round(max_v, 2), "Frames": frames,
            "FPS": round(fps_video, 2), "Resultado": estado
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(df_ref):
            print(f"[{i + 1:4d}/{len(df_ref)}] {video_name:<20} -> {estado:<28} (V_max: +{max_v:4.2f} h/s | {fps_video:4.1f} FPS)")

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
    print("📊 RESULTADOS FINALES: EVALUACIÓN CUANTITATIVA (AWAISSHAH75 / FSM)")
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

    out_csv = "metricas_awais_dataset.csv"
    pd.DataFrame(resultados).to_csv(out_csv, index=False)
    print(f"\n📁 Reporte guardado en: '{out_csv}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark AwaisShah75 sobre los 1000 videos")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Ruta a la carpeta 'archive'")
    parser.add_argument("--ref_csv", type=str, default="metricas_punpayut_dataset.csv", help="Ruta al CSV de referencia")
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt", help="Modelo YOLO Pose")
    parser.add_argument("--conf", type=float, default=0.35, help="Umbral de detección de keypoints")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Dispositivo")
    args = parser.parse_args()

    run_benchmark(
        archive_path=args.dataset_dir,
        csv_punpayut_path=args.ref_csv,
        model_name=args.model,
        conf=args.conf,
        device=args.device
    )