# Formato de resultados

Cada imagen genera un JSON en:

```txt
outputs/predictions/<image_stem>.json
```

Campos principales:

- `image_name`: nombre de la imagen.
- `image_path`: ruta usada.
- `model_id`: modelo usado.
- `prompt`: prompt enviado al modelo.
- `runs`: número de corridas medidas.
- `warmup_runs`: corridas previas no consideradas en el promedio.
- `max_new_tokens`: límite de tokens de salida.
- `raw_outputs`: salidas textuales del modelo por corrida.
- `boxes`: cajas parseadas de la última corrida.
- `timings`: lista de tiempos por corrida.
- `summary`: promedios, mínimos y máximos.
- `device`: información de PyTorch/CUDA.
- `visualization_path`: ruta de imagen con cajas si se generó.

Tiempos:

- `preprocess_sec`: preparación de prompt, imagen y tensores.
- `generation_sec`: tiempo de `model.generate()`.
- `decode_sec`: conversión de tokens a texto.
- `parse_sec`: extracción de JSON/bbox.
- `total_sec`: tiempo total medido por corrida.
