import os
import time
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import pandas as pd
from ultralytics import YOLO

# Importamos la clase del modelo LSTM definida en el repositorio
from lstm_model import LSTMClassifier

# ==============================================================================
# 1. EXTRACCIÓN DE CARACTERÍSTICAS GEOMÉTRICAS (CÓDIGO ORIGINAL DEL REPO)
# ==============================================================================
def extract_features(kp):
    try:
        nose = kp[0]
        l_shoulder = kp[5]
        r_shoulder = kp[6]
        l_hip = kp[11]
        r_hip = kp[12]
        
        mid_shoulder = (l_shoulder + r_shoulder) / 2.0
        mid_hip = (l_hip + r_hip) / 2.0
        
        dx = mid_hip[0] - mid_shoulder[0]
        dy = mid_hip[1] - mid_shoulder[1]
        
        angle = np.degrees(np.arctan2(dy, dx))
        torso = np.linalg.norm(mid_hip - mid_shoulder)
        head_dist = np.linalg.norm(nose - mid_hip)
        
        return [float(angle), float(torso), float(head_dist)]
    except Exception:
        return [90.0, 0.0, 0.0]

# ==============================================================================
# 2. EVALUACIÓN DE UN VIDEO INDIVIDUAL (HEADLESS)
# ==============================================================================
def evaluar_video(video_path, pose_model, lstm_model, device, window_size=40):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, 0, 0.0

    caida_detectada = False
    total_frames = 0
    sequence = []

    t_inicio = time.perf_counter()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        # 1. Inferencia YOLOv8n-Pose
        results = pose_model(frame, verbose=False, device=device)

        feat = [90.0, 0.0, 0.0]
        if results and len(results) > 0 and results[0].keypoints is not None:
            kp_data = results[0].keypoints.xy
            if len(kp_data) > 0 and len(kp_data[0]) > 0:
                kp = kp_data[0].cpu().numpy()
                feat = extract_features(kp)

        sequence.append(feat)

        # 2. Inferencia LSTM en ventana de 40 frames
        if len(sequence) >= window_size:
            window = np.array(sequence[-window_size:], dtype=np.float32)
            input_tensor = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                out = lstm_model(input_tensor)
                pred = torch.argmax(out, dim=1).item()

            if pred == 1:
                caida_detectada = True

    cap.release()
    duracion = time.perf_counter() - t_inicio
    return caida_detectada, total_frames, duracion

# ==============================================================================
# 3. EJECUTOR DEL BENCHMARK
# ==============================================================================
def run_benchmark(archive_path, csv_punpayut_path, device_choice="auto", window_size=40):
    # Resolver dispositivo
    if device_choice == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_choice)
    print(f"⚙️ Dispositivo de cómputo: {device}")

    # Cargar YOLOv8n-Pose
    print("Cargando YOLOv8n-Pose...")
    pose_model = YOLO("yolov8n-pose.pt")

    # Cargar modelo LSTM
    model_path = "lstm_fall_model.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el modelo LSTM en: {model_path}")

    print(f"Cargando modelo LSTM desde: {model_path}...")
    lstm_model = LSTMClassifier(input_dim=3, hidden_dim=64, output_dim=2).to(device)
    lstm_model.load_state_dict(torch.load(model_path, map_location=device))
    lstm_model.eval()

    # Cargar CSV de referencia con los 1000 videos
    if not os.path.exists(csv_punpayut_path):
        raise FileNotFoundError(f"No se encontró el CSV de referencia: {csv_punpayut_path}")

    df_ref = pd.read_csv(csv_punpayut_path)
    print(f"Cargados {len(df_ref)} videos de referencia desde '{csv_punpayut_path}'")

    fall_dir = os.path.join(archive_path, "Fall", "Raw_Video")
    no_fall_dir = os.path.join(archive_path, "No_Fall", "Raw_Video")

    print("\n" + "="*65)
    print(f"🚀 INICIANDO BENCHMARK: mmprojectsuniv (YOLOv8-Pose + LSTM)")
    print(f"📁 Total Videos a procesar: {len(df_ref)}")
    print(f"⏱️ Tamaño de Ventana LSTM:  {window_size} frames")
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

        detected, frames, dur = evaluar_video(v_path, pose_model, lstm_model, device, window_size)

        marca = "⏱️ <40 frames" if frames < window_size else ""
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
            "Frames": frames, "FPS": round(fps_video, 2), "Resultado": estado,
            "Observacion": marca
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(df_ref):
            print(f"[{i + 1:4d}/{len(df_ref)}] {video_name:<20} -> {estado:<28} ({fps_video:4.1f} FPS)")

    # ==============================================================================
    # 4. CÁLCULO DE MÉTRICAS GLOBALES
    # ==============================================================================
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fps_global = total_frames_procesados / tiempo_total_procesamiento if tiempo_total_procesamiento > 0 else 0

    print("\n" + "="*65)
    print("📊 RESULTADOS FINALES: EVALUACIÓN CUANTITATIVA (YOLOV8-POSE + LSTM)")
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

    out_csv = "metricas_lstm_dataset.csv"
    pd.DataFrame(resultados).to_csv(out_csv, index=False)
    print(f"\n📁 Reporte guardado en: '{out_csv}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8-Pose + LSTM sobre los 1000 videos")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Ruta a la carpeta 'archive'")
    parser.add_argument("--ref_csv", type=str, default="metricas_punpayut_dataset.csv", help="Ruta al CSV de referencia")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Dispositivo")
    parser.add_argument("--window", type=int, default=40, help="Tamaño de la ventana de fotogramas LSTM")
    args = parser.parse_args()

    run_benchmark(
        archive_path=args.dataset_dir,
        csv_punpayut_path=args.ref_csv,
        device_choice=args.device,
        window_size=args.window
    )