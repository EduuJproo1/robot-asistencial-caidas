"""
Punto de Entrada Principal (Main Pipeline) del Sistema de Detección y Guiado.
Integra Visión (FallDetector), Alertas (AlertManager) y Voz (VoiceManager).
"""

import argparse
import os
from pathlib import Path
import time
import cv2
from dotenv import load_dotenv
import mediapipe as mp
import numpy as np
import re

from src.fall_detector import FallDetector, FallState, Posture
from src.alert_manager import AlertManager
from src.detector_config import DetectorConfig
from src.voice_manager import VoiceManager, VoiceCommand

# Integracion fisica Etapa 4 (carga de GPIO diferida hasta --navegacion).
from src.motor_controller import MotorConfig, MotorController
from src.obstacle_sensor import UltrasonicoFrontal
from src.seguimiento_controller import (
    SeguimientoFrontal, NIVEL_A_COMANDO, torso_actual_valido, fmt,
)
import csv
import math
from datetime import datetime

load_dotenv()

mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles
mp_pose_connections = (
    mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
)

_POSTURE_LABELS = {
    Posture.STANDING: "VERTICAL / ERGUIDO",
    Posture.GROUND: "SUELO (HORIZONTAL)",
    Posture.SEATED_STABLE: "SENTADO (ESTABLE)",
    Posture.AMBIGUOUS: "POSTURA AMBIGUA",
}

_POSTURE_COLORS = {
    Posture.STANDING: (180, 220, 180),
    Posture.GROUND: (0, 165, 255),
    Posture.SEATED_STABLE: (255, 220, 130),
    Posture.AMBIGUOUS: (150, 150, 150),
}


def draw_punpayut_landmarks(
    frame: np.ndarray,
    landmarks
) -> np.ndarray:
    """Dibuja los landmarks corporales estimados por MediaPipe Tasks."""

    if landmarks is None:
        return frame

    mp_drawing.draw_landmarks(
        image=frame,
        landmark_list=landmarks.landmark,
        connections=mp_pose_connections,
        landmark_drawing_spec=(
            mp_drawing_styles.get_default_pose_landmarks_style()
        ),
    )

    return frame


def draw_hud_and_telemetry(
    frame: np.ndarray, result, fps: float, confirm_sec: float,
    emergencia_voz_activa: bool = False,
    emergencia_caida_activa: bool = False,
    recuperacion_solicitada: bool = False,
) -> np.ndarray:
    """
    Superpone sobre el frame el estado del detector y la telemetría visual.

    Muestra el estado de la FSM, confianza TFLite, postura, métricas geométricas
    y, cuando está disponible, la orientación y distancia estimadas del objetivo.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Panel superior translúcido (72px)
    cv2.rectangle(overlay, (0, 0), (w, 72), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    if result.state == FallState.CAIDA_CONFIRMADA:
        status_color = (0, 0, 255)
        status_txt = "ESTADO: CAIDA CONFIRMADA"

    elif emergencia_voz_activa:
        status_color = (0, 0, 255)
        status_txt = "ESTADO: EMERGENCIA POR VOZ"

    elif emergencia_caida_activa:
        status_color = (0, 0, 255)
        status_txt = "ESTADO: ALERTA DE CAIDA ACTIVA"

    elif result.state == FallState.CONFIRMANDO:
        status_color = (0, 165, 255)
        status_txt = f"ESTADO: CONFIRMANDO SUELO ({result.time_in_fall:.1f}s / {confirm_sec:.1f}s)"

    else:
        status_color = (50, 220, 100)
        status_txt = "ESTADO: NORMAL"

    cv2.putText(frame, status_txt, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 110, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    postura_txt = _POSTURE_LABELS.get(result.posture, "DESCONOCIDO")
    postura_color = _POSTURE_COLORS.get(result.posture, (200, 200, 200))

    info_txt = f"TFLite: {result.fall_confidence * 100:4.1f}% | Torso: {result.torso_angle:4.1f} deg | Aspect: {result.aspect_ratio:3.2f} | "
    cv2.putText(frame, info_txt, (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    (t_w, _), _ = cv2.getTextSize(info_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(frame, f"Postura: {postura_txt}", (15 + t_w, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, postura_color, 1, cv2.LINE_AA)

    # --- Retícula de Navegación y Telemetría Robótica ---
    nav = result.telemetry
    if nav.is_target_valid:
        cx, cy = nav.target_center_px
        center_x = w // 2

        # Marcador central discreto (pequeña cruz en vez de línea completa)
        cv2.drawMarker(frame, (center_x, cy), (140, 140, 140), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)

        # Vector de orientación hacia el objetivo (Cian)
        cv2.line(frame, (center_x, cy), (cx, cy), (255, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 12, (0, 255, 255), 2, cv2.LINE_AA)

        # Barra inferior
        cv2.rectangle(frame, (0, h - 35), (w, h), (15, 18, 22), -1)
        direction = "HORARIO (D)" if nav.bearing_deg > 0 else "ANTIHORARIO (I)"
        if abs(nav.bearing_deg) < 3.0:
            direction = "CENTRADO"

        cmd_txt = (
            f"BASE MOVIL -> Azimut: {nav.bearing_deg:+4.1f} deg [{direction}] | "
            f"Dist. est.: {nav.estimated_distance_m:4.2f} m"
        )
        cv2.putText(frame, cmd_txt, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1, cv2.LINE_AA)

    if (
        result.state == FallState.CAIDA_CONFIRMADA
        or emergencia_voz_activa or emergencia_caida_activa
    ):
        banner_h = 40
        banner_y = h - 85

        cv2.rectangle(frame, (10, banner_y), (w - 10, banner_y + banner_h), (0, 0, 220), -1)
        cv2.rectangle(frame, (10, banner_y), (w - 10, banner_y + banner_h), (255, 255, 255), 2)

        banner_txt = (
            "ALERTA ACTIVA: ESPERANDO RECUPERACION"
            if recuperacion_solicitada
            else "ALERTA ACTIVA: ESPERANDO CANCELACION"
        )

        cv2.putText(
            frame, banner_txt, (25, banner_y + 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60,
            (255, 255, 255), 2, cv2.LINE_AA
        )

    return frame


def _aplicar_orden(motor, orden: str, velocidad_giro: int,
                   velocidad_avance: int, giro_una_rueda: bool) -> None:
    """Mismas intensidades y sentidos que la prueba fisica validada."""
    if orden == "IZQUIERDA":
        motor.ruedas(0 if giro_una_rueda else -velocidad_giro, velocidad_giro)
    elif orden == "DERECHA":
        motor.ruedas(velocidad_giro, 0 if giro_una_rueda else -velocidad_giro)
    elif orden == "ADELANTE":
        motor.adelante(velocidad_avance)
    elif orden == "ATRAS":
        motor.atras(velocidad_avance)
    else:
        motor.detener()


def _cerrar_sensores_en_dos_fases(frontal, trasero) -> None:
    """Detener AMBOS hilos antes de liberar CUALQUIER fabrica GPIO.

    La interfaz LGPIO de un sensor puede afectar pines utilizados por el
    otro. Este orden evita que un _read en vuelo acceda a un TRIG liberado.
    """
    sensores = (("frontal", frontal), ("trasero", trasero))
    # Fase 1: stop + join de ambos hilos de distancia.
    for nombre, sensor in sensores:
        if sensor is not None:
            try:
                sensor.detener_lecturas()
            except Exception as exc:
                print(f"[CIERRE] No se pudo parar lectura {nombre}: {exc}")
    # Fase 2: despues, liberar TRIG/ECHO y fabricas LGPIO.
    for nombre, sensor in reversed(sensores):
        if sensor is not None:
            try:
                sensor.cerrar()
            except Exception as exc:
                print(f"[CIERRE] Error liberando sensor {nombre}: {exc}")


def run_pipeline(
    source,
    vision_only=False,
    no_telegram=False,
    width=640,
    height=480,
    navegacion=False,
    real=False,
    velocidad=1,
    velocidad_avance=2,
    giro_una_rueda=False,
):
    """Pipeline original de vision/voz/alertas + navegacion opcional.

    - Sin --navegacion: conserva el funcionamiento original de main.py.
    - Con --navegacion: usa sensores HC-SR04 fisicos, motor simulado por defecto.
    - Con --navegacion --real: activa ruedas reales, solo tras tecla A.
    - No usa distancias ficticias de ultrasonido para autorizar movimiento.
    """
    is_webcam = str(source).isdigit()
    if real and not navegacion:
        raise ValueError("--real requiere --navegacion")
    if navegacion and not is_webcam:
        raise ValueError("La navegacion requiere webcam en vivo (--source 0)")

    # Recursos declarados antes del try: evita fugas si falla algun inicio.
    cap = None
    detector = None
    alert_mgr = None
    voice_mgr = None
    motor = None
    sensor_frontal = None
    sensor_trasero = None
    registro = None
    ruta_csv = None
    control = SeguimientoFrontal() if navegacion else None
    armado = False
    emergencia_voz_activa = False
    emergencia_caida_activa = False
    rearmar_tras_emergencia = False
    recuperacion_solicitada = False
    alerta_encolada = False
    pausa_por_voz = False
    esperando_postura_para_rearme = False
    orden_actual = "DETENER"
    ultimo_envio = 0.0
    velocidad_giro_cmd = NIVEL_A_COMANDO[velocidad]
    velocidad_avance_cmd = NIVEL_A_COMANDO[velocidad_avance]
    prev_time = time.monotonic()
    inicio_programa = prev_time
    result = None

    try:
        if is_webcam:
            cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir fuente de video: {source}")

        config_kwargs = dict(
            tflite_conf_threshold=0.85,
            confirmation_time_sec=1.2,
            torso_angle_threshold=40.0,
            aspect_ratio_threshold=0.85,
        )
        if navegacion:
            # EXACTAMENTE los valores del ensayo fisico enviado por el usuario.
            config_kwargs.update(
                camera_hfov_deg=54.19,
                assumed_torso_height_m=0.60,
            )
        config = DetectorConfig(**config_kwargs)
        detector = FallDetector(
            model_path="models/fall_detection_transformer.tflite",
            config=config,
        )

        # Se conserva la misma politica original de vision-only y Telegram.
        if not vision_only and not no_telegram:
            alert_mgr = AlertManager(
                bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
                chat_id=os.getenv("TELEGRAM_CHAT_ID"),
                cooldown_sec=20.0,
                evidence_dir="evidences/fotos_alertas",
            )
        if not vision_only:
            voice_mgr = VoiceManager(model_path="models/vosk-model-es")
            voice_mgr.start()

        if navegacion:
            motor = MotorController(
                simulado=not real,
                config=MotorConfig(
                    cruce_us=1600, offset_min_us=100, offset_max_us=700,
                ),
            )
            motor.detener()
            sensor_frontal = UltrasonicoFrontal(
                trig=23, echo=24,
                umbral_parada_cm=30.0, umbral_rearme_cm=40.0,
            )
            sensor_trasero = UltrasonicoFrontal(
                trig=20, echo=21,
                umbral_parada_cm=30.0, umbral_rearme_cm=40.0,
            )

            carpeta = Path("evidences") / "seguimiento_integrado"
            carpeta.mkdir(parents=True, exist_ok=True)
            ruta_csv = carpeta / f"integrado_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            registro = ruta_csv.open("w", newline="", encoding="utf-8")
            writer = csv.writer(registro)
            writer.writerow((
                "tiempo_s", "armado", "emergencia_voz", "estado_caida",
                "persona_valida", "torso_actual_valido", "angulo_deg",
                "angulo_filtrado_deg", "distancia_detector_m",
                "distancia_filtrada_m", "frontal_cm", "frontal_bloqueado",
                "trasero_cm", "trasero_bloqueado", "orden", "motivo",
            ))

        print("\n" + "=" * 65)
        print("PIPELINE ROBOTICO: vision + voz + Telegram + navegacion opcional")
        print(f"Fuente: {source} | Video: {width}x{height}")
        print(f"Vosk: {'OFF' if voice_mgr is None else 'ON'} | "
              f"Telegram: {'OFF' if alert_mgr is None else 'ON'}")
        if navegacion:
            print(f"Navegacion: {'MOTORES REALES' if real else 'MOTORES SIMULADOS'} | "
                  f"giro={velocidad}/4, avance={velocidad_avance}/4")
            print("HC-SR04: frontal GPIO23/24 y trasero GPIO20/21, ambos 30/40 cm")
            print("Seguimiento inicia en PAUSA: A activar, P pausar, R reset, Q salir")
        else:
            print("Navegacion OFF. R reset, Q salir")
        print("=" * 65)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[VIDEO] Imagen no disponible. Finalizando.")
                break
            now = time.monotonic()
            fps = 1.0 / max(now - prev_time, 1e-4)
            prev_time = now

            # 1. Voz (se mantiene en hilo secundario).
            evento = voice_mgr.get_next_event() if voice_mgr is not None else None
            voice_cmd, voice_text = evento if evento is not None else (None, "")

            if voice_cmd == VoiceCommand.CANCELAR:
                frase = " ".join(
                    VoiceManager._normalize_text(voice_text).split()
                )

                # Aceptar comandos completos, incluso si se repiten.
                comando_cancelacion = None

                for kw in VoiceManager.KEYWORDS_CANCELACION:
                    comando = VoiceManager._normalize_text(kw)

                    if comando == "detente":
                        continue

                    patron = rf"{re.escape(comando)}(?: {re.escape(comando)})*"

                    if re.fullmatch(patron, frase):
                        comando_cancelacion = comando
                        break

                # 1. Pausar mediante comando de voz.
                if "detente" in frase:
                    pausa_por_voz = (
                        pausa_por_voz
                        or armado
                        or rearmar_tras_emergencia
                    )

                    armado = False
                    rearmar_tras_emergencia = False
                    recuperacion_solicitada = False

                    if control is not None:
                        control.reiniciar()

                    if motor is not None:
                        motor.detener()
                        orden_actual = "DETENER"

                    print("[VOZ] Detente: navegacion en PAUSA.")

                # 2. Rechazar cancelaciones no explicitas.
                elif comando_cancelacion is None:
                    print(
                        f"[VOZ] Cancelacion no explicita ignorada: "
                        f"{voice_text!r}"
                    )

                # 3. Descartar inmediatamente una falsa alarma visual.
                elif comando_cancelacion == "falsa alarma" and (
                    emergencia_caida_activa
                    or (
                        result is not None
                        and result.state in (
                            FallState.CONFIRMANDO,
                            FallState.CAIDA_CONFIRMADA,
                        )
                    )
                ):
                    reactivar = (
                        armado
                        or rearmar_tras_emergencia
                        or pausa_por_voz
                    )

                    if motor is not None:
                        motor.detener()
                        orden_actual = "DETENER"

                    detector.reset()

                    emergencia_voz_activa = False
                    emergencia_caida_activa = False
                    recuperacion_solicitada = False
                    rearmar_tras_emergencia = False
                    pausa_por_voz = False

                    armado = bool(navegacion and reactivar)
                    esperando_postura_para_rearme = True

                    if control is not None:
                        control.nueva_activacion()

                    if alert_mgr is not None and alerta_encolada:
                        msg_cancel = (
                            "✅ *FALSA ALARMA DECLARADA POR VOZ*\n"
                            "El usuario ha indicado que la deteccion "
                            "corresponde a una falsa alarma.\n"
                            "El detector ha sido reiniciado.\n"
                            "Se recomienda verificar su estado."
                        )

                        alert_mgr._executor.submit(
                            alert_mgr._send_telegram_worker,
                            msg_cancel,
                            None,
                        )

                    alerta_encolada = False

                    print(
                        "[VOZ] Falsa alarma: detector reiniciado "
                        "y emergencia cancelada."
                    )

                # 4. Cancelacion normal de una emergencia.
                elif emergencia_voz_activa or emergencia_caida_activa:
                    rearmar_tras_emergencia = (
                        rearmar_tras_emergencia or pausa_por_voz
                    )

                    pausa_por_voz = False
                    recuperacion_solicitada = True

                    print(
                        "[VOZ] Cancelacion recibida; "
                        "esperando recuperacion visual."
                    )

                # 5. Reanudar una pausa realizada mediante voz.
                elif pausa_por_voz:
                    pausa_por_voz = False
                    armado = bool(navegacion)

                    if control is not None:
                        control.nueva_activacion()

                    if motor is not None:
                        motor.detener()
                        orden_actual = "DETENER"

                    print("[VOZ] Navegacion REACTIVADA por voz.")

            elif voice_cmd == VoiceCommand.EMERGENCIA:
                if not (emergencia_voz_activa or emergencia_caida_activa):
                    rearmar_tras_emergencia = armado

                emergencia_voz_activa = True
                recuperacion_solicitada = False
                armado = False

                print(f"[VOZ] EMERGENCIA: {voice_text!r}. Deteniendo navegacion.")

                if control is not None:
                    control.reiniciar()

                if motor is not None:
                    motor.detener()
                    orden_actual = "DETENER"

                if alert_mgr is not None:
                    alerta_encolada = alert_mgr.trigger_fall_alert(
                        frame_bgr=frame,
                        fall_confidence=1.0,
                        torso_angle=0.0,
                        time_in_fall=0.0,
                        emergency_by_voice=True,
                        voice_text=voice_text,
                    ) or alerta_encolada

                else:
                    print("[PRUEBA] Telegram desactivado: alerta de voz no enviada.")

            # 2. Una unica inferencia por frame compartida con navegacion.
            estado_anterior = result.state if result is not None else None
            result = detector.process_frame(frame, current_timestamp=now)

            # 3. Enclavar la emergencia visual hasta cancelacion y recuperacion.
            if result.state == FallState.CAIDA_CONFIRMADA:
                if not (emergencia_voz_activa or emergencia_caida_activa):
                    rearmar_tras_emergencia = armado

                if estado_anterior != FallState.CAIDA_CONFIRMADA:
                    recuperacion_solicitada = False
                    print("[VISION] Caida confirmada: desarmando locomocion.")

                emergencia_caida_activa = True
                armado = False

                if motor is not None:
                    motor.detener()
                    orden_actual = "DETENER"

            # Recuperacion de una emergencia mediante cancelacion por voz.
            if recuperacion_solicitada and (
                result.state == FallState.NORMAL
                and result.person_detected
                and result.posture in (Posture.STANDING, Posture.SEATED_STABLE)
                and not result.raw_fall_detected
                and result.telemetry.is_target_valid
                and torso_actual_valido(result, frame.shape[0])
            ):
                emergencia_voz_activa = False
                emergencia_caida_activa = False
                recuperacion_solicitada = False

                armado = navegacion and rearmar_tras_emergencia
                rearmar_tras_emergencia = False

                if control is not None:
                    control.nueva_activacion()

                if alert_mgr is not None and alerta_encolada:
                    msg_cancel = (
                        "✅ *ALERTA CANCELADA POR VOZ*\n"
                        "El usuario emitio un comando de cancelacion y "
                        "el detector regreso a condiciones normales.\n"
                        "Se recomienda verificar su estado."
                    )

                    alert_mgr._executor.submit(
                        alert_mgr._send_telegram_worker, msg_cancel, None,
                    )

                alerta_encolada = False

                print(f"[VOZ] Emergencia cancelada. Navegacion: {'ACTIVA' if armado else 'PAUSA'}.")

            # Autorizar movimiento tras un reinicio forzado solo
            # cuando exista nuevamente informacion visual suficiente.
            if esperando_postura_para_rearme and (
                result.state == FallState.NORMAL
                and result.person_detected
                and result.posture in (
                    Posture.STANDING,
                    Posture.SEATED_STABLE,
                )
                and not result.raw_fall_detected
                and result.telemetry.is_target_valid
                and torso_actual_valido(result, frame.shape[0])
                and len(detector.feature_sequence)
                    >= detector.cfg.feature_window_size
            ):
                esperando_postura_para_rearme = False

            # Dibujar HUD con el estado general de emergencia.
            annotated = draw_punpayut_landmarks(
                frame.copy(), result.pose_landmarks
            )

            display_frame = draw_hud_and_telemetry(
                annotated, result, fps, detector.cfg.confirmation_time_sec,
                emergencia_voz_activa=emergencia_voz_activa,
                emergencia_caida_activa=emergencia_caida_activa,
                recuperacion_solicitada=recuperacion_solicitada,
            )

            # Conservar el despacho visual y su cooldown original.
            if result.state == FallState.CAIDA_CONFIRMADA and alert_mgr is not None:
                alerta_encolada = alert_mgr.trigger_fall_alert(
                    frame_bgr=display_frame,
                    fall_confidence=result.fall_confidence,
                    torso_angle=result.torso_angle,
                    time_in_fall=result.time_in_fall,
                ) or alerta_encolada

            # 4. Seguimiento visual y HC-SR04, solo si esta habilitado.
            if navegacion:
                nav = result.telemetry
                angulo = nav.bearing_deg
                distancia = nav.estimated_distance_m
                angulo = (
                    float(angulo)
                    if angulo is not None and math.isfinite(angulo) else None
                )
                distancia = (
                    float(distancia)
                    if distancia is not None and math.isfinite(distancia) else None
                )
                torso_valido = torso_actual_valido(result, frame.shape[0])
                orden, motivo = control.decidir(
                    ahora=now,
                    armado=armado and not (
                        emergencia_voz_activa
                        or emergencia_caida_activa
                        or esperando_postura_para_rearme
                    ),
                    persona_valida=nav.is_target_valid,
                    angulo=angulo,
                    distancia=distancia,
                    distancia_actual_valida=torso_valido,
                    estado_normal=(result.state == FallState.NORMAL),
                )

                estado_frontal = sensor_frontal.leer()
                estado_trasero = sensor_trasero.leer()
                if orden == "ADELANTE" and estado_frontal.bloqueado:
                    orden = "DETENER"
                    motivo = f"Avance bloqueado: {estado_frontal.motivo}"
                elif orden == "ATRAS" and estado_trasero.bloqueado:
                    orden = "DETENER"
                    motivo = f"Retroceso bloqueado: {estado_trasero.motivo}"
                # Los giros se conservan aunque exista bloqueo frontal/trasero.

                refrescar = (
                    orden != orden_actual
                    or (orden != "DETENER" and now - ultimo_envio >= 0.12)
                )
                if refrescar:
                    _aplicar_orden(
                        motor, orden, velocidad_giro_cmd,
                        velocidad_avance_cmd, giro_una_rueda,
                    )
                    if orden != orden_actual:
                        print(
                            f"Ang={fmt(angulo, '°')} | "
                            f"Dist={fmt(distancia, 'm')} | "
                            f"DistFilt={fmt(control.distancia_filtrada, 'm')} | "
                            f"{orden} | {motivo}"
                        )
                    orden_actual = orden
                    ultimo_envio = now

                # HUD de navegacion independiente del HUD del detector.
                estado_nav_hud = (
                    "PAUSA SEGURIDAD"
                    if armado and esperando_postura_para_rearme
                    else "ACTIVO" if armado else "PAUSA"
                )
                cv2.rectangle(display_frame, (0, 76),
                              (min(display_frame.shape[1] - 1, 1240), 151),
                              (20, 22, 25), -1)
                cv2.putText(
                    display_frame,
                    f"{estado_nav_hud} | {orden} | {motivo}"[:110],
                    (12, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (220, 255, 230), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    display_frame,
                    f"HC delante: {fmt(estado_frontal.distancia_cm, 'cm')} "
                    f"({'B' if estado_frontal.bloqueado else 'OK'}) | "
                    f"detras: {fmt(estado_trasero.distancia_cm, 'cm')} "
                    f"({'B' if estado_trasero.bloqueado else 'OK'})",
                    (12, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                    (200, 200, 200), 1, cv2.LINE_AA,
                )
                writer.writerow((
                    round(now - inicio_programa, 3), int(armado),
                    int(emergencia_voz_activa), result.state.name,
                    int(nav.is_target_valid), int(torso_valido), angulo,
                    control.angulo_filtrado, distancia, control.distancia_filtrada,
                    estado_frontal.distancia_cm, int(estado_frontal.bloqueado),
                    estado_trasero.distancia_cm, int(estado_trasero.bloqueado),
                    orden, motivo,
                ))

            cv2.imshow("Robot Asistencial - Pipeline Integrado", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("r"):
                detector.reset()

                emergencia_voz_activa = False
                emergencia_caida_activa = False
                recuperacion_solicitada = False
                rearmar_tras_emergencia = False
                alerta_encolada = False
                pausa_por_voz = False
                esperando_postura_para_rearme = False
                armado = False

                if control is not None:
                    control.reiniciar()

                if motor is not None:
                    motor.detener()
                    orden_actual = "DETENER"

                print("[TECLADO] FSM reseteada; navegacion en PAUSA.")
            elif key == ord("p") and navegacion:
                armado = False
                rearmar_tras_emergencia = False
                recuperacion_solicitada = False
                pausa_por_voz = False

                control.reiniciar()
                motor.detener()
                orden_actual = "DETENER"

                print("[TECLADO] Navegacion en PAUSA.")
            elif key == ord("a") and navegacion:
                if (
                    result.state != FallState.NORMAL
                    or emergencia_voz_activa or emergencia_caida_activa
                ):
                    print("[TECLADO] No se puede activar durante caida/emergencia.")

                else:
                    armado = True
                    pausa_por_voz = False

                    control.nueva_activacion()
                    motor.detener()
                    orden_actual = "DETENER"

                    print("[TECLADO] Navegacion ACTIVADA.")
    finally:
        # El fallo en cualquiera de los subsistemas NO debe dejar el motor activo.
        print("\n[CIERRE] Apagando sistema...")
        if motor is not None:
            try:
                motor.detener()
            except Exception as exc:
                print(f"[CIERRE] No se pudo detener motor: {exc}")
        _cerrar_sensores_en_dos_fases(sensor_frontal, sensor_trasero)
        if motor is not None:
            try:
                motor.cerrar()
            except Exception as exc:
                print(f"[CIERRE] Error en MotorController.cerrar(): {exc}")
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if registro is not None:
            registro.close()
            print(f"[CSV] {ruta_csv}")
        if voice_mgr is not None:
            try:
                voice_mgr.stop()
            except Exception as exc:
                print(f"[CIERRE] Error al detener Vosk: {exc}")
        if alert_mgr is not None:
            try:
                alert_mgr.shutdown()
            except Exception as exc:
                print(f"[CIERRE] Error cerrando alertas: {exc}")
        if detector is not None:
            cerrar_detector = getattr(detector, "close", None)
            if callable(cerrar_detector):
                try:
                    cerrar_detector()
                except Exception as exc:
                    print(f"[CIERRE] Error cerrando detector: {exc}")
        print("[CIERRE] Finalizado.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline integrado del robot asistencial")
    parser.add_argument("--source", type=str, default="0", help="Webcam 0 o ruta de video")
    parser.add_argument("--vision-only", action="store_true", help="Sin Vosk ni Telegram")
    parser.add_argument("--no-telegram", action="store_true", help="Vosk activo sin Telegram")
    parser.add_argument("--navegacion", action="store_true", help="Integrar seguimiento y 2 HC-SR04")
    parser.add_argument("--real", action="store_true", help="Activar motores GPIO (requiere --navegacion)")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--velocidad", type=int, choices=(1, 2, 3, 4), default=1, help="Nivel de giro")
    parser.add_argument("--velocidad-avance", type=int, choices=(1, 2, 3, 4), default=2, help="Nivel frontal/trasero")
    parser.add_argument("--giro-una-rueda", action="store_true", help="Giro con una rueda parada")
    args = parser.parse_args()

    run_pipeline(
        source=args.source,
        vision_only=args.vision_only,
        no_telegram=args.no_telegram,
        width=args.width if args.width is not None else (1280 if args.navegacion else 640),
        height=args.height if args.height is not None else (720 if args.navegacion else 480),
        navegacion=args.navegacion,
        real=args.real,
        velocidad=args.velocidad,
        velocidad_avance=args.velocidad_avance,
        giro_una_rueda=args.giro_una_rueda,
    )