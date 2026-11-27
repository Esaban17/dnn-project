# Proyecto Final — Introducción a Deep Learning (DS405)

**Estudiante:** Estuardo Saban

Tres arquitecturas de redes neuronales profundas en PyTorch, cada una sobre un problema real:

| Notebook | Arquitectura | Problema | Dataset |
|---|---|---|---|
| `01_MLP.ipynb` | MLP | Clasificar el género musical de una canción | Spotify Tracks (Hugging Face) |
| `02_CNN.ipynb` | CNN | Detectar enfermedades en hojas de café | Coffee Leaf Diseases (Hugging Face) |
| `03_RNN.ipynb` | LSTM/GRU | Predecir si lloverá mañana en Ciudad de Guatemala | Propio, armado con la API de Open-Meteo |

> En construcción. Resultados, descripción de modelos y conclusiones se agregan al terminar cada notebook.

## Instalación

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
uv run jupyter lab
```

Las decisiones de diseño y su porqué están en [`docs/decisions/`](docs/decisions/).
