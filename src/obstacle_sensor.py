"""Control frontal de proximidad para HC-SR04 y Raspberry Pi 5.

TRIG=BCM23, ECHO=BCM24 (con adaptación previa a 3,3 V).
El HC-SR04 mide obstáculos; NO estima la distancia a la persona.

Diseno: fallo de lectura, eco antiguo o distancia demasiado proxima
=> bloquear movimiento durante el ensayo. Cada instancia puede apuntar al frente o a la parte trasera.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import monotonic


@dataclass(frozen=True)
class EstadoObstaculo:
    distancia_cm: float | None
    bloqueado: bool
    motivo: str


class BarreraFrontal:
    """Filtro de seguridad con histéresis y desbloqueo confirmado.

    Una lectura <= umbral_parada_cm bloquea inmediatamente.
    Para volver a habilitar movimientos requiere `lecturas_liberacion`
    lecturas consecutivas >= umbral_rearme_cm.
    `None` o una lectura no válida bloquea por defecto.
    """

    def __init__(
        self,
        umbral_parada_cm: float = 50.0,
        umbral_rearme_cm: float = 65.0,
        lecturas_liberacion: int = 3,
    ):
        if not 0 < umbral_parada_cm < umbral_rearme_cm:
            raise ValueError("Se requiere 0 < umbral_parada_cm < umbral_rearme_cm")
        if lecturas_liberacion < 1:
            raise ValueError("lecturas_liberacion debe ser >= 1")
        self.parada_cm = umbral_parada_cm
        self.rearme_cm = umbral_rearme_cm
        self.lecturas_liberacion = lecturas_liberacion
        self._bloqueado = True
        self._seguras_consecutivas = 0

    def actualizar(self, distancia_cm: float | None) -> EstadoObstaculo:
        if (
            distancia_cm is None
            or not math.isfinite(distancia_cm)
            or distancia_cm <= 0
        ):
            self._bloqueado = True
            self._seguras_consecutivas = 0
            return EstadoObstaculo(None, True, "HC-SR04 sin lectura valida o reciente")

        distancia_cm = float(distancia_cm)
        if distancia_cm <= self.parada_cm:
            self._bloqueado = True
            self._seguras_consecutivas = 0
            return EstadoObstaculo(
                distancia_cm, True,
                f"Obstaculo a {distancia_cm:.1f} cm"
            )

        if self._bloqueado:
            if distancia_cm >= self.rearme_cm:
                self._seguras_consecutivas += 1
                if self._seguras_consecutivas >= self.lecturas_liberacion:
                    self._bloqueado = False
            else:
                self._seguras_consecutivas = 0

        if self._bloqueado:
            return EstadoObstaculo(
                distancia_cm, True,
                "Esperando distancia despejada y estable"
            )
        return EstadoObstaculo(distancia_cm, False, "Zona despejada")


class UltrasonicoFrontal:
    """Lee el HC-SR04 con gpiozero/LGPIOFactory sin bloquear el bucle visual.

    Usa una subclase pequena para fechar la ultima medicion con eco valido;
    el valor suavizado de gpiozero puede permanecer igual si deja de haber eco.
    La deteccion de la frescura utiliza el metodo interno _read de gpiozero 2.0.x.
    """

    def __init__(
        self,
        trig: int = 23,
        echo: int = 24,
        umbral_parada_cm: float = 50.0,
        umbral_rearme_cm: float = 65.0,
        antiguedad_max_s: float = 0.50,
    ):
        from gpiozero import DistanceSensor
        from gpiozero.pins.lgpio import LGPIOFactory

        class _DistanceSensorConFrescura(DistanceSensor):
            def __init__(self, *args, **kwargs):
                self.ultimo_eco_valido = 0.0
                self.ultimo_intento = 0.0
                self.ultima_lectura_normalizada = None
                self.lecturas_validas = 0
                self.lecturas_sin_eco = 0
                super().__init__(*args, **kwargs)

            def _read(self):
                valor = super()._read()
                instante = monotonic()
                self.ultimo_intento = instante
                if valor is not None and math.isfinite(valor):
                    # El valor 1.0 SI es valido: eco al maximo o mas lejos.
                    self.ultimo_eco_valido = instante
                    self.ultima_lectura_normalizada = float(valor)
                    self.lecturas_validas += 1
                else:
                    # No se recibió un eco util en este intento.
                    self.lecturas_sin_eco += 1
                return valor

            def close(self):
                # Detener y esperar el hilo de lecturas ANTES
                # de liberar el pin TRIG.
                cola = getattr(self, "_queue", None)

                if cola is not None:
                    try:
                        cola.stop()
                    except RuntimeError:
                        # El hilo podria no haberse iniciado.
                        pass

                super().close()

        if antiguedad_max_s <= 0:
            raise ValueError("antiguedad_max_s debe ser positiva")

        self.antiguedad_max_s = antiguedad_max_s
        self._barrera = BarreraFrontal(
            umbral_parada_cm=umbral_parada_cm,
            umbral_rearme_cm=umbral_rearme_cm,
        )
        self._fabrica = LGPIOFactory()
        try:
            # max_distance=4 m para no saturar con personas a 2.5-3 m.
            # queue_len=1 evita retrasar la deteccion de obstáculos cercanos.
            self._sensor = _DistanceSensorConFrescura(
                trigger=trig,
                echo=echo,
                max_distance=4.0,
                threshold_distance=umbral_parada_cm / 100.0,
                queue_len=1,
                partial=True,
                pin_factory=self._fabrica,
            )
        except Exception:
            self._fabrica.close()
            raise

    def leer(self) -> EstadoObstaculo:
        try:
            ahora = monotonic()
            ultima = self._sensor.ultimo_eco_valido
            if ultima <= 0 or ahora - ultima > self.antiguedad_max_s:
                return self._barrera.actualizar(None)
            distancia_m = self._sensor.distance
            # No rechazar el extremo de max_distance: en GPIO Zero,
            # un eco valido mas lejano se representa con valor == 1.0.
            if (
                distancia_m is None
                or not math.isfinite(distancia_m)
                or distancia_m < 0
            ):
                return self._barrera.actualizar(None)
            return self._barrera.actualizar(distancia_m * 100.0)
        except (RuntimeError, TypeError, ValueError, AttributeError, OSError):
            return self._barrera.actualizar(None)

    def diagnostico(self) -> dict:
        """Datos de diagnostico; no autorizan movimientos por si mismos."""
        ahora = monotonic()
        ultimo = self._sensor.ultimo_eco_valido
        intento = self._sensor.ultimo_intento
        try:
            distancia_cm = self._sensor.distance * 100.0
        except (RuntimeError, TypeError, ValueError, AttributeError, OSError):
            distancia_cm = None
        return {
            "cm_ultimo_valor": distancia_cm,
            "edad_eco_s": None if ultimo <= 0 else ahora - ultimo,
            "edad_intento_s": None if intento <= 0 else ahora - intento,
            "valor_normalizado": self._sensor.ultima_lectura_normalizada,
            "lecturas_validas": self._sensor.lecturas_validas,
            "sin_eco": self._sensor.lecturas_sin_eco,
        }

    def detener_lecturas(self):
        """Detiene y espera el hilo de este sensor SIN liberar aun GPIO.

        Antes de cerrar dos sensores que comparten la Raspberry, llamar
        detener_lecturas() en AMBOS. Luego llamar cerrar() en ambos.
        """
        if getattr(self, "_lecturas_detenidas", False):
            return
        cola = getattr(self._sensor, "_queue", None)
        if cola is not None:
            try:
                cola.stop()  # GPIOThread.stop espera con join() al hilo.
            except RuntimeError:
                # Un hilo no iniciado puede producir RuntimeError.
                pass
        self._lecturas_detenidas = True

    def cerrar(self):
        """Libera los GPIO despues de detener el hilo de medicion."""
        if getattr(self, "_cerrado", False):
            return
        self.detener_lecturas()
        try:
            self._sensor.close()
        finally:
            try:
                self._fabrica.close()
            finally:
                self._cerrado = True
