# Uso general en la supercomputadora BUAP

## Conexión

```bash
ssh -J udlap@148.228.10.204 udlap@192.168.1.248
```

## Clonar repo

```bash
git clone <URL_DEL_REPO>
cd qwen-vlm-benchmark
```

## Crear ambiente

```bash
conda env create -f environment.yml
conda activate qwen-vlm-benchmark
```

## Pruebas

```bash
python scripts/00_test_environment.py
python scripts/01_test_model_load.py
```

## Ejecutar inferencia

Colocar imágenes en:

```txt
data/images/
```

Después:

```bash
python scripts/02_run_inference.py \
  --images-dir data/images \
  --runs 5 \
  --warmup-runs 1 \
  --max-new-tokens 128 \
  --save-visualizations
```

## Recuperar resultados

Desde tu computadora local:

```bash
scp -r -J udlap@148.228.10.204 \
  udlap@192.168.1.248:~/qwen-vlm-benchmark/outputs ./outputs_buap
```

O con rsync:

```bash
rsync -avz -e "ssh -J udlap@148.228.10.204" \
  udlap@192.168.1.248:~/qwen-vlm-benchmark/outputs/ ./outputs_buap/
```
