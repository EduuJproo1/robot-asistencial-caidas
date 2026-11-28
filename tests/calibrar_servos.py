
"""
Calibración manual de servos de rotación continua.

Permite probar un motor a la vez, introduciendo
la duración del pulso PWM en microsegundos.

GPIO12: servo izquierdo
GPIO13: servo derecho

Frecuencia PWM: 50 Hz
"""

import argparse
import time

from gpiozero import PWMOutputDevice
from gpiozero.pins.lgpio import LGPIOFactory


PIN_IZQUIERDO = 12
PIN_DERECHO = 13

FRECUENCIA = 50
PERIODO_US = 1_000_000 / FRECUENCIA


def aplicar_pulso(servo, pulso_us, duracion):
    duty_cycle = pulso_us / PERIODO_US

    print(
        f"PWM: {pulso_us} us | "
        f"Duty cycle: {duty_cycle * 100:.2f}% | "
        f"Duracion: {duracion:.1f} s"
    )

    try:
        servo.value = duty_cycle
        time.sleep(duracion)
    finally:
        servo.off()

    print("PWM desactivado.\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--duracion",
        type=float,
        default=1.5,
        help="Segundos de cada prueba"
    )

    args = parser.parse_args()

    if not 0 < args.duracion <= 5:
        parser.error(
            "La duración debe estar entre 0 y 5 segundos"
        )

    factory = LGPIOFactory()
    servos = {}

    try:
        servos["i"] = PWMOutputDevice(
            PIN_IZQUIERDO,
            frequency=FRECUENCIA,
            initial_value=0,
            pin_factory=factory,
        )

        servos["d"] = PWMOutputDevice(
            PIN_DERECHO,
            frequency=FRECUENCIA,
            initial_value=0,
            pin_factory=factory,
        )

        print("\n=== CALIBRACION DE SERVOMOTORES ===")
        print("i = motor izquierdo, GPIO12")
        print("d = motor derecho, GPIO13")
        print("q = salir")
        print("Rango permitido: 1400 a 1800 us")
        print("Cada prueba detiene el PWM al finalizar.\n")

        while True:
            lado = input(
                "Selecciona motor [i/d/q]: "
            ).strip().lower()

            if lado == "q":
                break

            if lado not in servos:
                print("Motor no valido.\n")
                continue

            entrada = input(
                "Pulso en microsegundos [900-2300]: "
            ).strip()

            try:
                pulso_us = int(entrada)
            except ValueError:
                print("Introduce un numero entero.\n")
                continue

            if not 900 <= pulso_us <= 2300:
                print("Pulso fuera del rango permitido.\n")
                continue

            print(
                f"\nProbando motor "
                f"{'izquierdo' if lado == 'i' else 'derecho'}"
            )

            aplicar_pulso(
                servos[lado],
                pulso_us,
                args.duracion,
            )

    except KeyboardInterrupt:
        print("\nInterrupcion solicitada.")

    finally:
        for servo in servos.values():
            servo.off()
            servo.close()

        factory.close()
        print("Calibracion finalizada.")


if __name__ == "__main__":
    main()