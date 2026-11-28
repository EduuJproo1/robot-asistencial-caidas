"""Etapa 4: seguimiento visual con giro por pulsos y avance continuo.

- Reutiliza FallDetector y MotorController sin modificarlos.
- Mantiene el giro por pulsos de la version estable.
- Avance continuo, sin pausas periodicas ni limite de tiempo acumulado.
- Umbrales experimentales sobre DISTANCIA ESTIMADA del torso, NO real.
- Integra dos HC-SR04 reales: frontal GPIO23/24 y trasero GPIO20/21.
- Por defecto los motores estan en SIMULACION. --real activa GPIO12/13.
- Registra telemetria CSV como evidencia preliminar.

IMPORTANTE: ensayo supervisado; P o Q detienen los motores. Los sensores
no cubren espacios laterales y los giros por pulsos permanecen habilitados.
El watchdog de MotorController permanece activo y no se debe deshabilitar.
"""

import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detector_config import DetectorConfig
from src.fall_detector import FallDetector, FallState
from src.motor_controller import MotorConfig, MotorController
from src.obstacle_sensor import UltrasonicoFrontal

# Niveles de intensidad logicos calibrados: 1=lento ... 4=mas rapido.
NIVEL_A_COMANDO = {1: 1, 2: 34, 3: 67, 4: 100}

# Umbrales sobre la estimacion mostrada por FallDetector, NO distancia real.
DISTANCIA_INICIO_M = 3.90
DISTANCIA_PARADA_M = 3.70

# Histéresis independiente del retroceso.
DISTANCIA_INICIO_RETROCESO_M = 3.60
DISTANCIA_FIN_RETROCESO_M = 3.70

# Conservar los giros por pulsos que resultaron estables.
#ANGULO_GIRO_DEG = 9.0
#ANGULO_AVANCE_DEG = 6.0

ANGULO_CENTRADO_DEG = 9.0

ALFA_ANGULO = 0.30
PULSO_GIRO_MIN_S = 0.12
PULSO_GIRO_MAX_S = 0.19
PAUSA_GIRO_S = 0.25

# El avance es continuo mientras se cumplan los criterios de validez,
# centrado y distancia. Se conservan el filtro y la histeresis.
ALFA_DISTANCIA = 0.30
MIN_MUESTRAS_VALIDAS = 3


def torso_actual_valido(result, alto_px):
    """Rechaza distancia EMA retenida si HOY no se ven hombros y caderas.

    Usa solo los cuatro landmarks del torso de MediaPipe Pose:
    hombros 11/12, caderas 23/24. Esto NO recalcula la distancia.
    """
    pose = getattr(result, "pose_landmarks", None)
    if pose is None or len(pose.landmark) < 25:
        return False

    indices = (11, 12, 23, 24)
    puntos = [pose.landmark[i] for i in indices]
    if not all(
        math.isfinite(p.x) and math.isfinite(p.y)
        and 0.0 <= p.y <= 1.0 and p.visibility >= 0.35
        for p in puntos
    ):
        return False

    y_hombros = (puntos[0].y + puntos[1].y) / 2.0
    y_caderas = (puntos[2].y + puntos[3].y) / 2.0
    return abs(y_caderas - y_hombros) * alto_px > 10.0


class SeguimientoFrontal:
    """Lógica local del ensayo sin falsas lecturas de obstáculos."""

    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.angulo_filtrado = None
        self.distancia_filtrada = None
        self.muestras_angulares = 0
        self.muestras_distancia = 0
        self.giro_hasta = 0.0
        self.pausa_giro_hasta = 0.0
        self.sentido_giro = "DETENER"
        self.avance_habilitado = False
        self.retroceso_habilitado = False

    def nueva_activacion(self):
        self.reiniciar()

    def decidir(self, *, ahora, armado, persona_valida, angulo,
                distancia, distancia_actual_valida, estado_normal):
        if not armado:
            self.reiniciar()
            return "DETENER", "En pausa"
        if not estado_normal:
            self.reiniciar()
            return "DETENER", "Estado de caida distinto de NORMAL"
        if not persona_valida or angulo is None or not math.isfinite(angulo):
            self.reiniciar()
            return "DETENER", "Persona u orientacion no valida"

        # El filtro del angulo conserva la logica de la version estable.
        if self.angulo_filtrado is None:
            self.angulo_filtrado = float(angulo)
        else:
            self.angulo_filtrado = (
                ALFA_ANGULO * float(angulo)
                + (1.0 - ALFA_ANGULO) * self.angulo_filtrado
            )
        self.muestras_angulares += 1

        # La telemetria puede retener una distancia antigua: la validez
        # del torso se comprueba en el fotograma actual.
        d_valida = (
            distancia_actual_valida and distancia is not None
            and math.isfinite(distancia) and 0.5 < distancia < 8.0
        )
        if d_valida:
            if self.distancia_filtrada is None:
                self.distancia_filtrada = float(distancia)
            else:
                self.distancia_filtrada = (
                    ALFA_DISTANCIA * float(distancia)
                    + (1.0 - ALFA_DISTANCIA) * self.distancia_filtrada
                )
            self.muestras_distancia += 1
        else:
            self.distancia_filtrada = None
            self.muestras_distancia = 0
            self.avance_habilitado = False
            self.retroceso_habilitado = False

        if self.muestras_angulares < MIN_MUESTRAS_VALIDAS:
            return "DETENER", "Esperando orientacion estable"

        # Prioridad: mantener giro breve ya iniciado. Nunca avanzar y
        # girar simultaneamente durante esta prueba.
        if ahora < self.giro_hasta:
            return self.sentido_giro, "Pulso de giro"
        if ahora < self.pausa_giro_hasta:
            return "DETENER", "Observando tras giro"

        error = self.angulo_filtrado
        if abs(error) >= ANGULO_CENTRADO_DEG:
            self.sentido_giro = "DERECHA" if error > 0 else "IZQUIERDA"
            exceso = abs(error) - ANGULO_CENTRADO_DEG
            pulso = min(PULSO_GIRO_MAX_S, PULSO_GIRO_MIN_S + exceso * 0.003)
            self.giro_hasta = ahora + pulso
            self.pausa_giro_hasta = self.giro_hasta + PAUSA_GIRO_S
            return self.sentido_giro, "Nueva correccion angular"

        # Entre 6 y 9 grados, no avanzar ni iniciar otro giro.
        # El angulo bruto tambien debe estar centrado: evita avanzar
        # cuando el filtro EMA todavia no refleja un cambio rapido.
        #if abs(error) > ANGULO_AVANCE_DEG or abs(angulo) > ANGULO_AVANCE_DEG:
        #    return "DETENER", "Esperando centrado"

        if self.muestras_distancia < MIN_MUESTRAS_VALIDAS:
            return "DETENER", "Distancia no disponible/estable"

        d = self.distancia_filtrada

        # =====================================================
        # 1. SI YA ESTABA RETROCEDIENDO, MANTENER EL RETROCESO
        # =====================================================

        if self.retroceso_habilitado:

            # Detener solamente al alcanzar el limite superior.
            if d >= DISTANCIA_FIN_RETROCESO_M:
                self.retroceso_habilitado = False

                return (
                    "DETENER",
                    "Distancia objetivo alcanzada tras retroceso"
                )

            return (
                "ATRAS",
                "Retroceso continuo: persona demasiado cerca"
            )

        # =====================================================
        # 2. SI YA ESTABA AVANZANDO, MANTENER EL AVANCE
        # =====================================================

        if self.avance_habilitado:

            if d <= DISTANCIA_PARADA_M:
                self.avance_habilitado = False

                return (
                    "DETENER",
                    "Distancia objetivo alcanzada tras avance"
                )

            return (
                "ADELANTE",
                "Avance continuo: centrado y lejos"
            )

        # =====================================================
        # 3. SI ESTA DETENIDO, DECIDIR SI COMENZAR A MOVERSE
        # =====================================================

        # Persona demasiado cerca: iniciar retroceso.
        if d <= DISTANCIA_INICIO_RETROCESO_M:

            self.retroceso_habilitado = True
            self.avance_habilitado = False

            return (
                "ATRAS",
                "Iniciando retroceso: persona demasiado cerca"
            )

        # Persona demasiado lejos: iniciar avance.
        if d > DISTANCIA_INICIO_M:

            self.avance_habilitado = True
            self.retroceso_habilitado = False

            return (
                "ADELANTE",
                "Iniciando avance: persona demasiado lejos"
            )

        # Dentro del intervalo de tolerancia.
        return (
            "DETENER",
            "Distancia dentro del intervalo de seguimiento"
        )


def fmt(numero, sufijo=""):
    return f"{numero:.2f}{sufijo}" if numero is not None and math.isfinite(numero) else "N/D"


def main():
    parser = argparse.ArgumentParser(description="Seguimiento frontal experimental con dos HC-SR04")
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument("--velocidad", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--velocidad-avance", type=int, choices=(1, 2, 3, 4), default=2,
                        help="Nivel de avance: 1=lento, 2=medio, 3=rapido, 4=mas rapido")
    parser.add_argument("--giro-una-rueda", action="store_true",
                        help="Girar con una sola rueda sin modificar MotorController")
    parser.add_argument("--real", action="store_true", help="Habilita los GPIO y motores reales")
    args = parser.parse_args()
    velocidad_giro = NIVEL_A_COMANDO[args.velocidad]
    velocidad_avance = NIVEL_A_COMANDO[args.velocidad_avance]
    cap = cv2.VideoCapture(args.source, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    motor = None
    registro = None
    sensor_frontal = None
    sensor_trasero = None
    armado = False
    orden_actual = "DETENER"
    ultimo_envio = 0.0
    control = SeguimientoFrontal()

    try:
        detector = FallDetector(
            model_path=str(ROOT / "models/fall_detection_transformer.tflite"),
            config=DetectorConfig(
                tflite_conf_threshold=0.85,
                confirmation_time_sec=1.2,
                torso_angle_threshold=40.0,
                aspect_ratio_threshold=0.85,
                camera_hfov_deg=54.19,
                assumed_torso_height_m=0.60,
            ),
        )
        motor = MotorController(
            simulado=not args.real,
            config=MotorConfig(cruce_us=1600, offset_min_us=100, offset_max_us=700),
        )
        motor.detener()

        sensor_frontal = UltrasonicoFrontal(
            trig=23,
            echo=24,
            umbral_parada_cm=30.0,
            umbral_rearme_cm=40.0,
        )

        sensor_trasero = UltrasonicoFrontal(
            trig=20,
            echo=21,
            umbral_parada_cm=30.0,
            umbral_rearme_cm=40.0,
        )

        carpeta = ROOT / "evidences" / "seguimiento_frontal"
        carpeta.mkdir(parents=True, exist_ok=True)
        ruta_csv = carpeta / f"seguimiento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        registro = ruta_csv.open("w", newline="", encoding="utf-8")
        writer = csv.writer(registro)
        writer.writerow(("tiempo_s", "armado", "estado_caida", "persona_valida",
                         "torso_actual_valido", "angulo_bruto_deg", "angulo_filtrado_deg",
                         "distancia_detector_m", "distancia_filtrada_m", "orden", "motivo"))

        print("\n=== SEGUIMIENTO FRONTAL EXPERIMENTAL ===")
        print(f"Motores: {'REALES' if args.real else 'SIMULADOS'} | "
              f"giro={args.velocidad}/4, avance={args.velocidad_avance}/4")
        print(f"Distancia estimada: comenzar > {DISTANCIA_INICIO_M:.2f} m; "
              f"detener <= {DISTANCIA_PARADA_M:.2f} m")
        print("Avance y retroceso continuo según distancia estimada.")
        print(f"Giro: {'una rueda' if args.giro_una_rueda else 'sobre el propio eje'}")
        print("HC-SR04 frontal: GPIO23/24, umbral 30 cm.")
        print("HC-SR04 trasero: GPIO20/21, umbral 30 cm.")
        print("Avance y retroceso protegidos por proximidad.")     
        print("Teclas: A=activar, P=pausar, Q/Esc=salir.\n")

        inicio_programa = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Imagen no disponible: deteniendo motores.")
                break

            resultado = detector.process_frame(frame, current_timestamp=time.monotonic())
            ahora = time.monotonic()
            nav = resultado.telemetry

            angulo = nav.bearing_deg
            d = nav.estimated_distance_m
            angulo = float(angulo) if angulo is not None and math.isfinite(angulo) else None
            d = float(d) if d is not None and math.isfinite(d) else None
            torso_valido = torso_actual_valido(resultado, frame.shape[0])

            orden, motivo = control.decidir(
                ahora=ahora, armado=armado, persona_valida=nav.is_target_valid,
                angulo=angulo, distancia=d, distancia_actual_valida=torso_valido,
                estado_normal=(resultado.state == FallState.NORMAL),
            )

            # ======================================================
            # PROTECCION DE OBSTACULOS SEGUN DIRECCION
            # ======================================================

            estado_frontal = sensor_frontal.leer()
            estado_trasero = sensor_trasero.leer()

            # Impedir avance si el sensor frontal esta bloqueado.
            if orden == "ADELANTE" and estado_frontal.bloqueado:
                orden = "DETENER"
                motivo = f"Avance bloqueado: {estado_frontal.motivo}"

            # Impedir retroceso si el sensor trasero esta bloqueado.
            elif orden == "ATRAS" and estado_trasero.bloqueado:
                orden = "DETENER"
                motivo = f"Retroceso bloqueado: {estado_trasero.motivo}"

            # Los giros IZQUIERDA y DERECHA se conservan.
            # No requieren que ambos sensores esten despejados.

            refrescar = orden != orden_actual or (orden != "DETENER" and ahora - ultimo_envio >= 0.12)
            if refrescar:
                if orden == "IZQUIERDA":
                    motor.ruedas(0 if args.giro_una_rueda else -velocidad_giro, velocidad_giro)
                elif orden == "DERECHA":
                    motor.ruedas(velocidad_giro, 0 if args.giro_una_rueda else -velocidad_giro)
                elif orden == "ADELANTE":
                    motor.adelante(velocidad_avance)

                elif orden == "ATRAS":
                    motor.atras(velocidad_avance)

                else:
                    motor.detener()
                if orden != orden_actual:
                    print(
                        f"Ang={fmt(angulo,'°')} | Dist={fmt(d,'m')} | "
                        f"DistFilt={fmt(control.distancia_filtrada,'m')} | "
                        f"{orden} | {motivo}"
                    )
                orden_actual = orden
                ultimo_envio = ahora

            cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 1150), 115), (20, 20, 20), -1)
            cv2.putText(frame, f"{'ACTIVO' if armado else 'PAUSA'} | {orden} | {motivo}",
                        (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2)
            cv2.putText(frame, f"Ang: {fmt(angulo,' deg')} | Dist detector: {fmt(d,' m')} | "
                        f"Dist filt: {fmt(control.distancia_filtrada,' m')}",
                        (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
            cv2.putText(frame, "A: activar  P: pausar  Q: salir | 2 HC-SR04",
                        (12, 97), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
            cv2.imshow("Seguimiento frontal experimental", frame)

            writer.writerow((round(ahora - inicio_programa, 3), int(armado),
                             resultado.state.name, int(nav.is_target_valid), int(torso_valido),
                             angulo, control.angulo_filtrado, d, control.distancia_filtrada,
                             orden, motivo))

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == ord("p"):
                armado = False
                control.reiniciar()
                motor.detener()
                orden_actual = "DETENER"
                print("PAUSA: motores detenidos.")
            elif tecla == ord("a"):
                armado = True
                control.nueva_activacion()
                motor.detener()
                orden_actual = "DETENER"
                print("ACTIVADO: prueba supervisada.")

    finally:
        # Prioridad: parar motores inmediatamente antes de liberar nada.
        if motor is not None:
            try:
                motor.detener()
            except Exception as exc:
                print(f"Aviso al detener motores: {exc}")

        # FASE 1: detener las lecturas de LOS DOS sensores antes de cerrar
        # cualquiera de las fabricas LGPIO (evita PinSetInput de GPIO23).
        for nombre, sensor in (("frontal", sensor_frontal), ("trasero", sensor_trasero)):
            if sensor is not None:
                try:
                    sensor.detener_lecturas()
                except Exception as exc:
                    print(f"Aviso al detener lecturas {nombre}: {exc}")

        # FASE 2: liberar los GPIO una vez que ambos hilos terminaron.
        for nombre, sensor in (("trasero", sensor_trasero), ("frontal", sensor_frontal)):
            if sensor is not None:
                try:
                    sensor.cerrar()
                except Exception as exc:
                    print(f"Aviso al cerrar sensor {nombre}: {exc}")

        if motor is not None:
            try:
                motor.cerrar()
            except Exception as exc:
                print(f"Aviso al cerrar motores: {exc}")
        cap.release()
        cv2.destroyAllWindows()
        if registro is not None:
            registro.close()
            print(f"CSV: {ruta_csv}")
        print("Prueba finalizada. Motores detenidos.")

if __name__ == "__main__":
    main()