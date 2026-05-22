# qwen-vlm-benchmark

Repositorio headless para probar inferencia de un modelo VLM Qwen sobre imágenes y medir tiempos.
Está pensado para ejecutarse por terminal en una computadora de laboratorio o en la supercomputadora de la BUAP.

## Objetivo

1. Crear un ambiente limpio con Anaconda.
2. Validar dependencias, PyTorch y CUDA.
3. Probar carga del modelo Qwen.
4. Ejecutar inferencia sobre una imagen o carpeta de imágenes.
5. Guardar resultados por imagen en JSON.
6. Guardar tiempos de inferencia en JSONL.
7. Opcionalmente guardar visualizaciones con cajas.
8. Dejar evaluación COCO como módulo opcional.

## Estructura

```txt
qwen-vlm-benchmark/
├── requirements.txt
├── environment.yml
├── scripts/
│   ├── 00_test_environment.py
│   ├── 01_test_model_load.py
│   ├── 02_run_inference.py
│   └── 03_evaluate_coco.py
├── src/qwen_benchmark/
│   ├── model_loader.py
│   ├── inference.py
│   ├── parsing.py
│   ├── visualization.py
│   └── evaluation.py
├── data/
│   ├── images/
│   └── annotations/
└── outputs/
    ├── predictions/
    ├── visualizations/
    ├── timings/
    └── evaluation/
```

## Instalación rápida

```bash
conda env create -f environment.yml
conda activate qwen-vlm-benchmark
python -m pip check
```

Si `python=3.13.11` no está disponible en Conda, cambia `environment.yml` a `python=3.13`.

## Pruebas iniciales

```bash
python scripts/00_test_environment.py
python scripts/01_test_model_load.py
```

## Inferencia en una imagen

```bash
python scripts/02_run_inference.py \
  --image data/images/test.jpg \
  --runs 5 \
  --warmup-runs 1 \
  --max-new-tokens 128 \
  --save-visualizations
```

## Inferencia en una carpeta

```bash
python scripts/02_run_inference.py \
  --images-dir data/images \
  --runs 5 \
  --warmup-runs 1 \
  --max-new-tokens 128 \
  --save-visualizations
```

## Evaluación COCO opcional

```bash
python scripts/03_evaluate_coco.py \
  --predictions-dir outputs/predictions \
  --annotations data/annotations/_annotations.coco.json \
  --output outputs/evaluation/evaluation_summary.json
```
