
"""
Etapa 4: prueba de giro físico guiado por webcam.

Utiliza FallDetector, NavigationController y MotorController.
Sin avance hacia adelante y sin HC-SR04.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detector_config import DetectorConfig
from src.fall_detector import FallDetector, FallState
from src.motor_controller import MotorConfig, MotorController
from src.navigation_controller import NavigationController


# Cuatro niveles basados en la calibracion de los servos.
# Son comandos internos para MotorController, no porcentajes
# medidos de velocidad real.
NIVEL_A_COMANDO = {
    1: 1,     # Lento
    2: 34,    # Medio
    3: 67,    # Rapido
    4: 100,   # Mas rapido
}

def main():
    parser = argparse.ArgumentParser(
        description="Prueba física de seguimiento visual mediante giros"
    )
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument(
        "--velocidad",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="Nivel de giro: 1=lento, 2=medio, 3=rapido, 4=mas rapido"
    )
    parser.add_argument("--duracion", type=float, default=30.0)
    args = parser.parse_args()

    velocidad_motor = NIVEL_A_COMANDO[args.velocidad]

    if args.duracion <= 0:
        parser.error("--duracion debe ser positiva")

    cap = cv2.VideoCapture(args.source, cv2.CAP_V4L2)

    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam")

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    motor = None
    orden_actual = "DETENER"
    armado = False
    inicio_armado = None
    ultimo_envio = 0.0

    # Estado del control de giros por pulsos.
    angulo_filtrado = None
    fotogramas_validos = 0
    pulso_hasta = 0.0
    pausa_hasta = 0.0

    try:
        detector = FallDetector(
            model_path=str(
                ROOT / "models/fall_detection_transformer.tflite"
            ),
            config=DetectorConfig(
                tflite_conf_threshold=0.85,
                confirmation_time_sec=1.2,
                torso_angle_threshold=40.0,
                aspect_ratio_threshold=0.85,
            ),
        )

        navegacion = NavigationController(
            velocidad_giro=velocidad_motor
        )

        motor = MotorController(
            simulado=False,
            config=MotorConfig(
                cruce_us=1600,
                offset_min_us=100,
                offset_max_us=700,
            )
        )
        motor.detener()

        print(
            f"Nivel de velocidad: {args.velocidad}/4 | "
            f"Comando interno: {velocidad_motor}"
        )

        print("\n=== SEGUIMIENTO VISUAL: GIROS REALES ===")
        print("A: activar movimiento")
        print("P: pausar y detener")
        print("Q / ESC: salir")
        print("El avance hacia adelante está deshabilitado.\n")

        while True:
            ok, frame = cap.read()

            if not ok or frame is None:
                print("Sin imagen: deteniendo motores.")
                break

            ahora = time.monotonic()

            result = detector.process_frame(
                frame,
                current_timestamp=ahora
            )

            nav = result.telemetry

            # Limitar duración de la prueba activa.
            if armado and ahora - inicio_armado >= args.duracion:
                armado = False
                print("Tiempo máximo alcanzado. Motores detenidos.")

            # Distancia ficticia SOLO para consultar las decisiones.
            # No se permite avanzar físicamente con este valor.
            decision = navegacion.decidir(
                objetivo_valido=nav.is_target_valid,
                angulo_deg=nav.bearing_deg,
                distancia_obstaculo_cm=100.0,
                emergencia_activa=(
                    result.state != FallState.NORMAL
                ),
            )

            # =========================================================
            # CONTROL DE GIROS SUAVIZADO MEDIANTE PULSOS CORTOS
            # =========================================================

            UMBRAL_CORRECCION = 9.0

            # Filtrado del angulo: reduce variaciones bruscas.
            ALFA_FILTRO = 0.30

            # Duracion de los movimientos y tiempo de observacion.
            PULSO_MIN_S = 0.12
            PULSO_MAX_S = 0.19
            PAUSA_OBSERVACION_S = 0.25

            # Utilizar el instante actual tras procesar el fotograma.
            ahora = time.monotonic()

            # Seguridad: detener inmediatamente si no hay objetivo,
            # el seguimiento esta pausado o existe una posible caida.
            if (
                not armado
                or not nav.is_target_valid
                or result.state != FallState.NORMAL
            ):
                orden = "DETENER"

                angulo_filtrado = None
                fotogramas_validos = 0
                pulso_hasta = 0.0
                pausa_hasta = 0.0

            else:
                angulo_actual = float(nav.bearing_deg)

                # Promedio exponencial para reducir oscilaciones.
                if angulo_filtrado is None:
                    angulo_filtrado = angulo_actual
                else:
                    angulo_filtrado = (
                        ALFA_FILTRO * angulo_actual
                        + (1.0 - ALFA_FILTRO) * angulo_filtrado
                    )

                fotogramas_validos += 1

                # Evitar movimientos apenas reaparece una persona.
                if fotogramas_validos < 3:
                    orden = "DETENER"

                # Mantener el giro solamente durante el pulso corto.
                elif ahora < pulso_hasta:
                    orden = orden_actual

                # Despues del pulso, detenerse y observar el resultado.
                elif ahora < pausa_hasta:
                    orden = "DETENER"

                # Corregir solamente si el angulo filtrado
                # se encuentra fuera de la zona de tolerancia.
                elif abs(angulo_filtrado) >= UMBRAL_CORRECCION:

                    orden = (
                        "DERECHA"
                        if angulo_filtrado > 0
                        else "IZQUIERDA"
                    )

                    # Pulsos breves; un error mayor permite un
                    # pulso ligeramente mas largo.
                    exceso = abs(angulo_filtrado) - UMBRAL_CORRECCION

                    duracion_pulso = min(
                        PULSO_MAX_S,
                        PULSO_MIN_S + exceso * 0.003
                    )

                    pulso_hasta = ahora + duracion_pulso
                    pausa_hasta = (
                        pulso_hasta + PAUSA_OBSERVACION_S
                    )

                else:
                    # Dentro de la tolerancia: no corregir.
                    orden = "DETENER"

            requiere_envio = (
                orden != orden_actual
                or (
                    orden != "DETENER"
                    and ahora - ultimo_envio >= 0.15
                )
            )

            if requiere_envio:
                if orden == "IZQUIERDA":
                    motor.izquierda(velocidad_motor)

                elif orden == "DERECHA":
                    motor.derecha(velocidad_motor)

                else:
                    motor.detener()

                if orden != orden_actual:
                    texto_filtrado = (
                        f"{angulo_filtrado:+.1f}°"
                        if angulo_filtrado is not None
                        else "N/D"
                    )

                    print(
                        f"Bruto={nav.bearing_deg:+.1f}° | "
                        f"Filtrado={texto_filtrado} -> {orden} | "
                        f"Objetivo={nav.is_target_valid} | "
                        f"Estado={result.state}"
                    )

                orden_actual = orden
                ultimo_envio = ahora

            # Información visual de la prueba.
            estado = "ACTIVO" if armado else "PAUSA"

            info = (
                f"{estado} | {orden} | "
                f"angulo {nav.bearing_deg:+.1f} deg"
            )

            cv2.rectangle(
                frame,
                (0, 0),
                (min(900, frame.shape[1]), 90),
                (20, 20, 20),
                -1,
            )

            cv2.putText(
                frame,
                info,
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                frame,
                "A: activar | P: pausar | Q: salir | SOLO GIROS",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(
                "Prueba seguimiento visual: giros",
                frame
            )

            tecla = cv2.waitKey(1) & 0xFF

            if tecla in (ord("q"), 27):
                break

            elif tecla == ord("p"):
                armado = False
                motor.detener()
                orden_actual = "DETENER"
                print("PAUSA: motores detenidos.")

            elif tecla == ord("a"):
                armado = True
                inicio_armado = time.monotonic()
                print(
                    f"ACTIVADO: máximo {args.duracion:g} s"
                )

    finally:
        if motor is not None:
            motor.detener()
            motor.cerrar()

        cap.release()
        cv2.destroyAllWindows()

        print("Prueba finalizada. Motores detenidos.")


if __name__ == "__main__":
    main()
