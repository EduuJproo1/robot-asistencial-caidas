# Evaluación de Vosk en notebook — 12 de octubre de 2026

Los archivos `resultados_vosk.csv` y `resumen_vosk.csv` se recuperaron de los contenidos completos pegados por el autor en la conversación histórica del 12 de octubre de 2026 a las 23:38:20. Se conserva el contenido de las 40 filas y del resumen original; no se afirma identidad binaria con los archivos históricos. `metadata.json` procede del mismo mensaje, con la ruta personal del modelo sustituida por un marcador para publicación. No se recuperaron los WAV.

El script `reanalisar_vosk_recuperado.py`, creado el 4 de diciembre de 2026 a partir de esa evidencia, reproduce el recálculo documentado del fallo de normalización de «me equivoqué». No es el script histórico y no ejecuta reconocimiento acústico. Los CSV derivados mantienen los valores originales y agregan los resultados corregidos. La corrección afecta tres registros (0,5, 1 y 3 m).

- Reconocimiento exacto: 34/40 (85 %).
- Clasificación funcional original: 32/40 (80 %).
- Clasificación funcional corregida: 35/40 (87,5 %).
- Emergencia: 19/20; cancelación: 16/20 (clasificación corregida).

Si se recuperan los archivos originales del notebook, se recomienda contrastarlos y conservarlos como fuente primaria. Los archivos de audio referidos por el CSV no están incluidos en este paquete.
