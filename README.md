# Robot móvil asistencial para detección de caídas

Prototipo que combina detección de caídas por cámara, solicitudes de ayuda por voz y alertas remotas. Incluye seguimiento visual de una persona y navegación opcional con sensores ultrasónicos y motores.

## Requisitos

- Python 3 y una webcam.
- Modelos en `models/`: `fall_detection_transformer.tflite`, `pose_landmarker_full.task` y `vosk-model-es/`.
- Para alertas remotas: credenciales de un bot de Telegram.
- Para navegación física: Raspberry Pi con sensores HC-SR04 y plataforma de motores compatible.

Instala las dependencias en un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

Modo normal con webcam (voz activa; Telegram cuando está configurado):

```bash
python main.py
```

Solo visión, sin reconocimiento de voz ni Telegram:

```bash
python main.py --vision-only
```

Visión y voz; para activar también Telegram, crea `.env` en la raíz:

```env
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

Para analizar un video se puede indicar su ruta:

```bash
python main.py --source ruta/al/video.mp4 --vision-only
```

## Navegación

En Raspberry Pi, inicia con los motores simulados:

```bash
python main.py --navegacion
```

La navegación requiere webcam en vivo y se inicia en pausa. `A` activa el seguimiento, `P` lo pausa, `R` reinicia el detector y `Q` o `Esc` cierra el programa. Los motores reales requieren `--real` y no se mueven hasta activar con `A`:

```bash
python main.py --navegacion --real
```

**Precaución:** antes de habilitar los motores reales, verifica el montaje, el cableado y el área de movimiento. La navegación usa sensores HC-SR04 frontales y traseros.

Sin navegación, `R` reinicia el detector y `Q` o `Esc` cierra el programa. Los comandos de voz incluyen “ayuda” o “emergencia” para pedir asistencia y “cancelar” o “estoy bien” para cancelarla.
