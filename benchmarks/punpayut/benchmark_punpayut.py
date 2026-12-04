import os
import glob
import time
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
import tensorflow.lite as tflite
import pandas as pd
import argparse
import random

# ==============================================================================
# 1. CONFIGURACIÓN Y DEFINICIÓN DE KEYPOINTS (IDÉNTICO A FALL-DETECTOR.PY)
# ==============================================================================
MODEL_PATH = 'fall_detection_transformer.tflite'
INPUT_TIMESTEPS = 30
FALL_CONFIDENCE_THRESHOLD = 0.90
MIN_KEYPOINT_CONFIDENCE_FOR_NORMALIZATION = 0.3

mp_pose = mp.solutions.pose

MEDIAPIPE_TO_YOUR_KEYPOINTS_MAPPING = {
    mp_pose.PoseLandmark.NOSE: 'Nose',
    mp_pose.PoseLandmark.LEFT_EYE: 'Left Eye',
    mp_pose.PoseLandmark.RIGHT_EYE: 'Right Eye',
    mp_pose.PoseLandmark.LEFT_EAR: 'Left Ear',
    mp_pose.PoseLandmark.RIGHT_EAR: 'Right Ear',
    mp_pose.PoseLandmark.LEFT_SHOULDER: 'Left Shoulder',
    mp_pose.PoseLandmark.RIGHT_SHOULDER: 'Right Shoulder',
    mp_pose.PoseLandmark.LEFT_ELBOW: 'Left Elbow',
    mp_pose.PoseLandmark.RIGHT_ELBOW: 'Right Elbow',
    mp_pose.PoseLandmark.LEFT_WRIST: 'Left Wrist',
    mp_pose.PoseLandmark.RIGHT_WRIST: 'Right Wrist',
    mp_pose.PoseLandmark.LEFT_HIP: 'Left Hip',
    mp_pose.PoseLandmark.RIGHT_HIP: 'Right Hip',
    mp_pose.PoseLandmark.LEFT_KNEE: 'Left Knee',
    mp_pose.PoseLandmark.RIGHT_KNEE: 'Right Knee',
    mp_pose.PoseLandmark.LEFT_ANKLE: 'Left Ankle',
    mp_pose.PoseLandmark.RIGHT_ANKLE: 'Right Ankle'
}

YOUR_KEYPOINT_NAMES_TRAINING = [
    'Nose', 'Left Eye', 'Right Eye', 'Left Ear', 'Right Ear',
    'Left Shoulder', 'Right Shoulder', 'Left Elbow', 'Right Elbow',
    'Left Wrist', 'Right Wrist', 'Left Hip', 'Right Hip',
    'Left Knee', 'Right Knee', 'Left Ankle', 'Right Ankle'
]
SORTED_YOUR_KEYPOINT_NAMES = sorted(YOUR_KEYPOINT_NAMES_TRAINING)
KEYPOINT_DICT_TRAINING = {name: i for i, name in enumerate(SORTED_YOUR_KEYPOINT_NAMES)}
NUM_KEYPOINTS_TRAINING = len(KEYPOINT_DICT_TRAINING)
NUM_FEATURES = NUM_KEYPOINTS_TRAINING * 3

# ==============================================================================
# 2. FUNCIONES MATEMÁTICAS Y DE PREPROCESAMIENTO
# ==============================================================================
def get_kpt_indices_training_order(keypoint_name):
    if keypoint_name not in KEYPOINT_DICT_TRAINING:
        raise ValueError(f"Keypoint name '{keypoint_name}' not found.")
    kp_idx = KEYPOINT_DICT_TRAINING[keypoint_name]
    return kp_idx * 3, kp_idx * 3 + 1, kp_idx * 3 + 2

def normalize_skeleton_frame(frame_features_sorted, min_confidence=MIN_KEYPOINT_CONFIDENCE_FOR_NORMALIZATION):
    normalized_frame = np.copy(frame_features_sorted)
    ref_kp_names = {'ls': 'Left Shoulder', 'rs': 'Right Shoulder', 'lh': 'Left Hip', 'rh': 'Right Hip'}
    
    try:
        ls_x_idx, ls_y_idx, ls_c_idx = get_kpt_indices_training_order(ref_kp_names['ls'])
        rs_x_idx, rs_y_idx, rs_c_idx = get_kpt_indices_training_order(ref_kp_names['rs'])
        lh_x_idx, lh_y_idx, lh_c_idx = get_kpt_indices_training_order(ref_kp_names['lh'])
        rh_x_idx, rh_y_idx, rh_c_idx = get_kpt_indices_training_order(ref_kp_names['rh'])
    except ValueError:
        return frame_features_sorted

    ls_x, ls_y, ls_c = frame_features_sorted[ls_x_idx], frame_features_sorted[ls_y_idx], frame_features_sorted[ls_c_idx]
    rs_x, rs_y, rs_c = frame_features_sorted[rs_x_idx], frame_features_sorted[rs_y_idx], frame_features_sorted[rs_c_idx]
    lh_x, lh_y, lh_c = frame_features_sorted[lh_x_idx], frame_features_sorted[lh_y_idx], frame_features_sorted[lh_c_idx]
    rh_x, rh_y, rh_c = frame_features_sorted[rh_x_idx], frame_features_sorted[rh_y_idx], frame_features_sorted[rh_c_idx]

    mid_shoulder_x, mid_shoulder_y = np.nan, np.nan
    valid_ls, valid_rs = ls_c > min_confidence, rs_c > min_confidence
    if valid_ls and valid_rs: mid_shoulder_x, mid_shoulder_y = (ls_x + rs_x) / 2, (ls_y + rs_y) / 2
    elif valid_ls: mid_shoulder_x, mid_shoulder_y = ls_x, ls_y
    elif valid_rs: mid_shoulder_x, mid_shoulder_y = rs_x, rs_y

    mid_hip_x, mid_hip_y = np.nan, np.nan
    valid_lh, valid_rh = lh_c > min_confidence, rh_c > min_confidence
    if valid_lh and valid_rh: mid_hip_x, mid_hip_y = (lh_x + rh_x) / 2, (lh_y + rh_y) / 2
    elif valid_lh: mid_hip_x, mid_hip_y = lh_x, lh_y
    elif valid_rh: mid_hip_x, mid_hip_y = rh_x, rh_y

    if np.isnan(mid_hip_x) or np.isnan(mid_hip_y):
        return frame_features_sorted

    reference_height = np.nan
    if not np.isnan(mid_shoulder_y) and not np.isnan(mid_hip_y):
        reference_height = np.abs(mid_shoulder_y - mid_hip_y)

    perform_scaling = not (np.isnan(reference_height) or reference_height < 1e-5)

    for kp_name_sorted in SORTED_YOUR_KEYPOINT_NAMES:
        x_col, y_col, _ = get_kpt_indices_training_order(kp_name_sorted)
        normalized_frame[x_col] -= mid_hip_x
        normalized_frame[y_col] -= mid_hip_y
        if perform_scaling:
            normalized_frame[x_col] /= reference_height
            normalized_frame[y_col] /= reference_height

    return normalized_frame

def extract_and_normalize_features(pose_results):
    frame_features_sorted = np.zeros(NUM_FEATURES, dtype=np.float32)
    if pose_results.pose_landmarks:
        landmarks = pose_results.pose_landmarks.landmark
        for mp_landmark_enum, your_kp_name in MEDIAPIPE_TO_YOUR_KEYPOINTS_MAPPING.items():
            if your_kp_name in KEYPOINT_DICT_TRAINING:
                try:
                    lm = landmarks[mp_landmark_enum.value]
                    x_idx, y_idx, c_idx = get_kpt_indices_training_order(your_kp_name)
                    frame_features_sorted[x_idx] = lm.x
                    frame_features_sorted[y_idx] = lm.y
                    frame_features_sorted[c_idx] = lm.visibility
                except IndexError:
                    pass
    return normalize_skeleton_frame(frame_features_sorted)

# ==============================================================================
# 3. EVALUACIÓN DE UN VIDEO INDIVIDUAL (HEADLESS, SIN VENTANA)
# ==============================================================================
def evaluar_video(video_path, interpreter, input_details, output_details, pose_estimator):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, 0.0, 0, 0.0

    feature_sequence = deque(maxlen=INPUT_TIMESTEPS)
    caida_detectada = False
    max_probabilidad = 0.0
    total_frames = 0

    t_inicio = time.perf_counter()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        # Conversión a RGB para MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = pose_estimator.process(image_rgb)

        # Extracción y buffer temporal
        current_features = extract_and_normalize_features(results)
        feature_sequence.append(current_features)

        # Inferencia TFLite al completar ventana de 30 frames
        if len(feature_sequence) == INPUT_TIMESTEPS:
            model_input_data = np.array(feature_sequence, dtype=np.float32)
            model_input_data = np.expand_dims(model_input_data, axis=0)

            interpreter.set_tensor(input_details[0]['index'], model_input_data)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])
            prob_caida = float(output_data[0][0])

            if prob_caida > max_probabilidad:
                max_probabilidad = prob_caida

            if prob_caida >= FALL_CONFIDENCE_THRESHOLD:
                caida_detectada = True
                # Si deseas terminar el video apenas detecta la caída para acelerar:
                # break

    cap.release()
    duracion = time.perf_counter() - t_inicio
    return caida_detectada, max_probabilidad, total_frames, duracion

# ==============================================================================
# 4. EJECUTOR PRINCIPAL DEL BENCHMARK
# ==============================================================================
def run_benchmark(archive_path, max_videos=None):
    # Cargar TFLite
    print(f"Cargando modelo TFLite: {MODEL_PATH}...")
    interpreter = tflite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Buscar rutas de videos en el dataset
    fall_dir = os.path.join(archive_path, "Fall", "Raw_Video")
    no_fall_dir = os.path.join(archive_path, "No_Fall", "Raw_Video")

    fall_videos = sorted(glob.glob(os.path.join(fall_dir, "*.mp4")) + glob.glob(os.path.join(fall_dir, "*.avi")))
    no_fall_videos = sorted(glob.glob(os.path.join(no_fall_dir, "*.mp4")) + glob.glob(os.path.join(no_fall_dir, "*.avi")))

    if max_videos is not None:
        random.seed(42)

        fall_videos = random.sample(
            fall_videos,
            min(max_videos, len(fall_videos))
        )

        no_fall_videos = random.sample(
            no_fall_videos,
            min(max_videos, len(no_fall_videos))
        )

    total_fall = len(fall_videos)
    total_no_fall = len(no_fall_videos)

    print("\n" + "="*65)
    print(f"🚀 INICIANDO BENCHMARK: punpayut / Fall-Detection (TFLite)")
    print(f"📁 Videos de Caída encontrados:    {total_fall}")
    print(f"📁 Videos de No Caída encontrados: {total_no_fall}")
    print(f"🎯 Umbral de Confianza:            {FALL_CONFIDENCE_THRESHOLD * 100:.0f}%")
    print("="*65 + "\n")

    if total_fall == 0 or total_no_fall == 0:
        print("⚠️ ERROR: No se encontraron videos. Verifica la ruta al dataset 'archive'.")
        return

    resultados = []
    tp, fn, tn, fp = 0, 0, 0, 0
    total_frames_procesados = 0
    tiempo_total_procesamiento = 0.0

    with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as pose:

        # 1. EVALUAR VIDEOS DE CAÍDA (Ground Truth = 1)
        print("--- [1/2] Evaluando Videos de CAÍDAS REALES ---")
        for i, v_path in enumerate(fall_videos, 1):
            v_name = os.path.basename(v_path)
            detected, max_conf, frames, dur = evaluar_video(v_path, interpreter, input_details, output_details, pose)
            
            total_frames_procesados += frames
            tiempo_total_procesamiento += dur
            fps_video = frames / dur if dur > 0 else 0

            if detected:
                tp += 1
                estado = "✅ Verdadero Positivo (TP)"
            else:
                fn += 1
                estado = "❌ Falso Negativo (FN)"

            resultados.append({
                "Video": v_name, "Clase_Real": "Fall", "Detectado": detected,
                "Max_Confianza": round(max_conf, 4), "Frames": frames,
                "FPS": round(fps_video, 2), "Resultado": estado
            })
            print(f"[{i}/{total_fall}] {v_name:<20} -> {estado:<28} (Conf Max: {max_conf*100:5.1f}% | {fps_video:4.1f} FPS)")

        # 2. EVALUAR VIDEOS DE NO CAÍDA (Ground Truth = 0)
        print("\n--- [2/2] Evaluando Videos de ACTIVIDADES NORMALES (NO CAÍDAS) ---")
        for i, v_path in enumerate(no_fall_videos, 1):
            v_name = os.path.basename(v_path)
            detected, max_conf, frames, dur = evaluar_video(v_path, interpreter, input_details, output_details, pose)
            
            total_frames_procesados += frames
            tiempo_total_procesamiento += dur
            fps_video = frames / dur if dur > 0 else 0

            if not detected:
                tn += 1
                estado = "✅ Verdadero Negativo (TN)"
            else:
                fp += 1
                estado = "⚠️ Falso Positivo (FP)"

            resultados.append({
                "Video": v_name, "Clase_Real": "No_Fall", "Detectado": detected,
                "Max_Confianza": round(max_conf, 4), "Frames": frames,
                "FPS": round(fps_video, 2), "Resultado": estado
            })
            print(f"[{i}/{total_no_fall}] {v_name:<20} -> {estado:<28} (Conf Max: {max_conf*100:5.1f}% | {fps_video:4.1f} FPS)")

    # ==============================================================================
    # 5. CÁLCULO DE MÉTRICAS GLOBALES
    # ==============================================================================
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fps_global = total_frames_procesados / tiempo_total_procesamiento if tiempo_total_procesamiento > 0 else 0

    print("\n" + "="*65)
    print("📊 RESULTADOS FINALES: EVALUACIÓN CUANTITATIVA")
    print("="*65)
    print(f"Total Videos Procesados:      {total}")
    print(f"Total Fotogramas (Frames):    {total_frames_procesados}")
    print(f"Tiempo Total de Procesamiento: {tiempo_total_procesamiento:.2f} segundos")
    print(f"Tiempo Total de Procesamiento: {tiempo_total_procesamiento / 60:.2f} minutos")
    print(f"Velocidad Promedio de Inferencia: {fps_global:.2f} FPS")
    print("-" * 65)
    print(f"Matriz de Confusión:")
    print(f"  Verdaderos Positivos (TP) [Caída detectada]:   {tp}")
    print(f"  Falsos Negativos     (FN) [Caída omitida]:     {fn}")
    print(f"  Verdaderos Negativos (TN) [Normal respetado]:  {tn}")
    print(f"  Falsos Positivos     (FP) [Falsa alarma]:      {fp}")
    print("-" * 65)
    print(f"Exactitud  (Accuracy):         {accuracy * 100:.2f}%")
    print(f"Precisión  (Precision):        {precision * 100:.2f}%")
    print(f"Sensibilidad (Recall / TPR):   {recall * 100:.2f}%")
    print(f"F1-Score:                      {f1 * 100:.2f}%")
    print("="*65)

    # Guardar en CSV
    df = pd.DataFrame(resultados)
    csv_file = "metricas_punpayut_dataset.csv"
    df.to_csv(csv_file, index=False)
    print(f"\n📁 Reporte detallado guardado exitosamente en: '{csv_file}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark para punpayut/Fall-Detection sobre dataset Le2i/Archive")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Ruta a la carpeta 'archive'")
    parser.add_argument("--max_videos", type=int, default=None, help="Límite opcional de videos por clase para prueba rápida (ej: 30)")
    args = parser.parse_args()

    run_benchmark(archive_path=args.dataset_dir, max_videos=args.max_videos)