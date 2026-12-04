
# Calibración de la webcam LINKON

Calibración de la cámara utilizada en el robot móvil
asistencial mediante OpenCV y un patrón de ajedrez
de 9 × 6 esquinas internas.

## Archivos

- `captura_calib.py`: captura de imágenes del patrón.
- `calcular_fov.py`: calibración y cálculo del FOV.
- `visualizar.py`: visualización de las esquinas detectadas.
- `calib_images/`: conjunto definitivo de imágenes.
- `chessboard-to-print.pdf`: patrón utilizado.
- `resultados_calibracion.txt`: resultados de ejecución.

## Resultados

| Parámetro | Valor |
|---|---:|
| Resolución | 1280 × 720 px |
| Imágenes válidas | 48/48 |
| Distancia focal fx | 1250,95 px |
| Distancia focal fy | 1253,70 px |
| Error RMS | 0,2906 px |
| HFOV | 54,19° |
| VFOV | 32,04° |
| DFOV | 60,77° |

La comprobación manual, realizada con un ancho visible
y una distancia a la pared de aproximadamente 39 cm,
proporcionó un HFOV de 53,13°.

El valor utilizado en el controlador de seguimiento
es de 54,19°.
