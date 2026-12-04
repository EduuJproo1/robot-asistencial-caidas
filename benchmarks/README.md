# Benchmark Experimental de Algoritmos para Detección de Caídas

Repositorio de pruebas cuantitativas y benchmark experimental de repositorios abiertos para la detección de caídas en tiempo real a partir de video. Este trabajo constituye la evidencia experimental para la selección del modelo de visión en el marco del **Trabajo de Título (INFO-1197)**: *Robot Móvil Asistente Autónomo para Detección de Caídas*.

---

## Objetivo

Evaluar y comparar el desempeño computacional y métrico (Recall, Precision, F1-Score, FPS, Falsos Positivos y Falsos Negativos) de distintas arquitecturas y enfoques de visión computacional existentes sobre un dataset pareado común, con el fin de seleccionar la solución técnica más apta para operar en hardware embebido.

---

## Estructura del Repositorio

```text
benchmark-caidas/
├── README.md
├── awais-shah75/
│   ├── benchmark_awais.py
│   └── metricas_awais_dataset.csv
├── barkhaaroraa/
│   ├── benchmark_barkhaaroraa.py
│   └── metricas_barkhaaroraa_corregido.csv
├── dataset/
│   └── metricas_punpayut_dataset.csv
├── medtrix-ai/
│   ├── benchmark_medtrix.py
│   └── metricas_medtrix_dataset.csv
├── mmprojectsuniv/
│   ├── benchmark_lstm.py
│   └── metricas_lstm_dataset.csv
├── punpayut/
│   ├── benchmark_punpayut.py
│   └── metricas_punpayut_dataset.csv
└── ramandeep-ai/
    ├── benchmark_ramandeep.py
    ├── metricas_ramandeep_dataset.csv
    ├── metricas_ramandeep_frame_dataset.csv
    └── metricas_ramandeep_motion_dataset.csv
