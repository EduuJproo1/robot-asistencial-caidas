"""Reglas de seguimiento visual validadas en Etapa 4.

Extraidas sin alterar los umbrales, filtros ni histeresis de
tests/prueba_seguimiento_frontal_continuo.py (version enviada 28-11-2026).
No controla GPIO ni sensores: solo devuelve ordenes de movimiento.
"""
from __future__ import annotations
import math

NIVEL_A_COMANDO = {1: 1, 2: 34, 3: 67, 4: 100}


DISTANCIA_INICIO_M = 3.90


DISTANCIA_PARADA_M = 3.70


DISTANCIA_INICIO_RETROCESO_M = 3.60


DISTANCIA_FIN_RETROCESO_M = 3.70


ANGULO_CENTRADO_DEG = 9.0


ALFA_ANGULO = 0.30


PULSO_GIRO_MIN_S = 0.12


PULSO_GIRO_MAX_S = 0.19


PAUSA_GIRO_S = 0.25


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
