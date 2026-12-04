import os
import time
import argparse
from pathlib import Path
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

# Importamos los extractores de características propios del repositorio
from src.features import (TemporalTracker, VoteSmoother, WindowFeaturizer,
                          extract_static)

ROOT_DIR = Path(__file__).resolve().parent
MODELS = {
    "frame": ROOT_DIR / "models" / "fall_detector_frame.pkl",
    "window": ROOT_DIR / "models" / "fall_detector_window.pkl",
    "motion": ROOT_DIR / "models" / "fall_detector_window_motion.pkl",
}

mp_pose = mp.solutions.pose

# ==============================================================================
# 1. FUNCIÓN PARA EVALUAR UN VIDEO
# ==============================================================================
def evaluar_video(video_path, model, model_type, bundle, fall_index, pose_estimator):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, 0.0, 0, 0.0

    # Obtenemos los FPS nativos del video para sincronización temporal
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 or np.isnan(video_fps):
        video_fps = 30.0

    tracker = TemporalTracker()
    featurizer = WindowFeaturizer() if model_type == "window" else None
    smoother = VoteSmoother(bundle["smoothing"])

    caida_detectada = False
    max_fall_prob = 0.0
    total_frames = 0

    t_inicio = time.perf_counter()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Tiempo simulado basado en el número de frame (independiente de la velocidad de la CPU)
        sim_time = total_frames / video_fps
        total_frames += 1

        # Detección de pose con MediaPipe (sin flip horizontal)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose_estimator.process(image_rgb)

        fall_prob = 0.0
        if results.pose_landmarks:
            feats = tracker.update(sim_time, extract_static(results, frame.shape))
            if feats is not None and featurizer is not None:
                feats = featurizer.update(sim_time, feats)
            
            if feats is not None:
                X = np.array(feats, dtype=np.float32).reshape(1, -1)
                fall_prob = float(model.predict_proba(X)[0][fall_index])
                
                if fall_prob > max_fall_prob:
                    max_fall_prob = fall_prob

                # El votador de suavizado dispara la alarma de caída
                if smoother.update(sim_time, fall_prob):
                    caida_detectada = True
        else:
            tracker.reset()
            if featurizer is not None:
                featurizer.reset()

    cap.release()
    duracion = time.perf_counter() - t_inicio
    return caida_detectada, max_fall_prob, total_frames, duracion

# ==============================================================================
# 2. EJECUTOR DEL BENCHMARK
# ==============================================================================
def run_benchmark(archive_path, csv_punpayut_path, model_choice="window"):
    # 1. Cargar el modelo Random Forest
    model_path = MODELS.get(model_choice)
    if not model_path or not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo en: {model_path}")

    print(f"Cargando modelo '{model_choice}' desde: {model_path.name}...")
    bundle = joblib.load(model_path)
    model = bundle["model"]
    model_type = bundle.get("type", "window")
    fall_index = list(model.classes_).index(1)

    # 2. Cargar la lista exacta de videos evaluados en el benchmark anterior
    if not os.path.exists(csv_punpayut_path):
        raise FileNotFoundError(f"No se encontró el archivo CSV de referencia: {csv_punpayut_path}")

    df_ref = pd.read_csv(csv_punpayut_path)
    print(f"Cargados {len(df_ref)} videos de referencia desde '{csv_punpayut_path}'")

    fall_dir = os.path.join(archive_path, "Fall", "Raw_Video")
    no_fall_dir = os.path.join(archive_path, "No_Fall", "Raw_Video")

    print("\n" + "="*65)
    print(f"🚀 INICIANDO BENCHMARK: Ramandeep-AI (Random Forest - {model_choice})")
    print(f"📁 Total Videos a procesar: {len(df_ref)}")
    print("="*65 + "\n")

    resultados = []
    tp, fn, tn, fp = 0, 0, 0, 0
    total_frames_procesados = 0
    tiempo_total_procesamiento = 0.0

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      enable_segmentation=False,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        for i, row in df_ref.iterrows():
            video_name = row["Video"]
            clase_real = row["Clase_Real"]

            # Ubicar el video según su clase
            if clase_real == "Fall":
                v_path = os.path.join(fall_dir, video_name)
            else:
                v_path = os.path.join(no_fall_dir, video_name)

            if not os.path.exists(v_path):
                print(f"⚠️ Video no encontrado: {v_path}")
                continue

            detected, max_conf, frames, dur = evaluar_video(
                v_path, model, model_type, bundle, fall_index, pose
            )

            total_frames_procesados += frames
            tiempo_total_procesamiento += dur
            fps_video = frames / dur if dur > 0 else 0

            # Evaluar resultado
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

            if (i + 1) % 25 == 0 or (i + 1) == len(df_ref):
                print(f"[{i + 1:4d}/{len(df_ref)}] {video_name:<20} -> {estado:<28} ({fps_video:4.1f} FPS)")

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
    print("📊 RESULTADOS FINALES: EVALUACIÓN CUANTITATIVA (RAMANDEEP-AI)")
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

    # Guardar en CSV
    out_csv = f"metricas_ramandeep_{model_choice}_dataset.csv"
    pd.DataFrame(resultados).to_csv(out_csv, index=False)
    print(f"\n📁 Reporte guardado en: '{out_csv}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Ramandeep-AI sobre los mismos 1000 videos")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Ruta a la carpeta 'archive'")
    parser.add_argument("--ref_csv", type=str, default="metricas_punpayut_dataset.csv", help="Ruta al CSV generado por punpayut")
    parser.add_argument("--model", type=str, default="window", choices=["frame", "window", "motion"], help="Variante del modelo")
    args = parser.parse_args()

    run_benchmark(archive_path=args.dataset_dir, csv_punpayut_path=args.ref_csv, model_choice=args.model)