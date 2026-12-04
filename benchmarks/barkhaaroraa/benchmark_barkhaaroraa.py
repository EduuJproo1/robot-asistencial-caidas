import os
import time
import argparse
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

mp_pose = mp.solutions.pose

def evaluar_video_continuo(video_path, pose_estimator):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, 0, 0.0

    caida_detectada = False
    total_frames = 0
    
    # Guardamos el historial de hombros de los últimos 30 frames (~1 seg)
    historial_hombros_y = deque(maxlen=30)
    
    t_inicio = time.perf_counter()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        height, width, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose_estimator.process(image_rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            # 11: Left Shoulder, 12: Right Shoulder
            ls_y = landmarks[11].y * height
            rs_y = landmarks[12].y * height
            ls_vis = landmarks[11].visibility
            rs_vis = landmarks[12].visibility

            if ls_vis > 0.5 and rs_vis > 0.5:
                avg_shoulder_y = (ls_y + rs_y) / 2.0

                # Si tenemos historial previo, comparamos contra la posición más alta (menor Y) registrada
                if len(historial_hombros_y) >= 10:
                    standing_shoulder_y = min(historial_hombros_y)
                    
                    # Umbral: si los hombros bajaron más del 40% respecto a la altura de pie
                    if avg_shoulder_y > (standing_shoulder_y * 1.4):
                        caida_detectada = True

                historial_hombros_y.append(avg_shoulder_y)

    cap.release()
    duracion = time.perf_counter() - t_inicio
    return caida_detectada, total_frames, duracion

def run_benchmark(archive_path, csv_punpayut_path):
    df_ref = pd.read_csv(csv_punpayut_path)
    fall_dir = os.path.join(archive_path, "Fall", "Raw_Video")
    no_fall_dir = os.path.join(archive_path, "No_Fall", "Raw_Video")

    print("\n" + "="*65)
    print(f"🚀 BENCHMARK CORREGIDO: barkhaaroraa (Heurística Frame-a-Frame)")
    print(f"📁 Total Videos a procesar: {len(df_ref)}")
    print("="*65 + "\n")

    resultados = []
    tp, fn, tn, fp = 0, 0, 0, 0
    total_frames_procesados = 0
    tiempo_total_procesamiento = 0.0

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        for i, row in df_ref.iterrows():
            video_name = row["Video"]
            clase_real = row["Clase_Real"]
            v_path = os.path.join(fall_dir if clase_real == "Fall" else no_fall_dir, video_name)

            if not os.path.exists(v_path):
                continue

            detected, frames, dur = evaluar_video_continuo(v_path, pose)

            total_frames_procesados += frames
            tiempo_total_procesamiento += dur
            fps_video = frames / dur if dur > 0 else 0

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
                "Frames": frames, "FPS": round(fps_video, 2), "Resultado": estado
            })

            if (i + 1) % 50 == 0 or (i + 1) == len(df_ref):
                print(f"[{i + 1:4d}/{len(df_ref)}] {video_name:<20} -> {estado:<28} ({fps_video:4.1f} FPS)")

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fps_global = total_frames_procesados / tiempo_total_procesamiento if tiempo_total_procesamiento > 0 else 0

    print("\n" + "="*65)
    print("📊 RESULTADOS FINALES: EVALUACIÓN HEURÍSTICA CONTINUA")
    print("="*65)
    print(f"Total Videos:                 {total}")
    print(f"Tiempo Total de Ejecución: {tiempo_total_procesamiento:.2f} s ({tiempo_total_procesamiento/60:.2f} min)")
    print(f"Velocidad Promedio:           {fps_global:.2f} FPS")
    print("-" * 65)
    print(f"TP: {tp} | FN: {fn} | TN: {tn} | FP: {fp}")
    print(f"Exactitud  (Accuracy):         {accuracy * 100:.2f}%")
    print(f"Precisión  (Precision):        {precision * 100:.2f}%")
    print(f"Sensibilidad (Recall / TPR):   {recall * 100:.2f}%")
    print(f"F1-Score:                      {f1 * 100:.2f}%")
    print("="*65)

    pd.DataFrame(resultados).to_csv("metricas_barkhaaroraa_corregido.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--ref_csv", type=str, default="metricas_punpayut_dataset.csv")
    args = parser.parse_args()
    run_benchmark(args.dataset_dir, args.ref_csv)