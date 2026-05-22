# Setup con Anaconda

## Crear ambiente

```bash
conda env create -f environment.yml
conda activate qwen-vlm-benchmark
```

Si falla por no encontrar Python 3.13.11:

```bash
conda create -n qwen-vlm-benchmark python=3.13 -y
conda activate qwen-vlm-benchmark
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Validar instalación

```bash
python -m pip check
python scripts/00_test_environment.py
```

## Probar carga del modelo

```bash
python scripts/01_test_model_load.py
```

La primera carga puede tardar porque Hugging Face descargará el modelo.
