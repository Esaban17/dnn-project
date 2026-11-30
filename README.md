# Proyecto Final — Introducción a Deep Learning (DS405)

**Estudiante:** Estuardo Saban

Tres arquitecturas de redes neuronales profundas implementadas en PyTorch, cada una sobre un problema real y un dataset distinto. Cada notebook sigue el mismo recorrido: exploración de los datos, preprocesamiento, modelo, entrenamiento, evaluación y análisis de errores, y está versionado con sus salidas para poder leerse directamente en GitHub.

| Notebook | Arquitectura | Problema | Dataset |
|---|---|---|---|
| [`01_MLP.ipynb`](01_MLP.ipynb) | MLP | Clasificar el género musical de una canción | Spotify Tracks |
| [`02_CNN.ipynb`](02_CNN.ipynb) | CNN | Detectar enfermedades en hojas de café | Coffee Leaf Diseases |
| [`03_RNN.ipynb`](03_RNN.ipynb) | RNN, LSTM y GRU | Predecir si lloverá mañana en Ciudad de Guatemala | Propio, armado con la API de Open-Meteo |

## Datasets

### 1. Spotify Tracks (datos tabulares)
- **Fuente:** [`maharshipandya/spotify-tracks-dataset`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) en Hugging Face (licencia BSD). 114,000 canciones de 114 géneros, con features de audio como energía, tempo, valencia y acústica.
- **Lo que se usa:** 10 géneros (salsa, reggaetón, tango, clásica, heavy metal, hip-hop, jazz, techno, country y k-pop). Se eligió un subconjunto porque entre los 114 géneros hay etiquetas que se solapan (por ejemplo `latin` y `latino`) y solo se dispone de features de audio.
- **Problemas encontrados:** la misma canción aparece etiquetada en varios géneros y repetida con otro identificador. Tras una limpieza estricta quedan **7,757 canciones**, entre 464 (jazz) y 984 (heavy metal) por género, sin canciones repetidas entre entrenamiento, validación y test según las tres claves de la limpieza (identificador, título + artista y features idénticas). Quedan 7 pares de casi-duplicados que solo difieren en mayúsculas, declarados en el notebook.

### 2. Coffee Leaf Diseases (imágenes)
- **Fuente:** [`brainer-fp66/coffee-leaf-diseases`](https://huggingface.co/datasets/brainer-fp66/coffee-leaf-diseases) en Hugging Face. 2,164 fotos de hojas de café en 5 clases: sana, minador, phoma, araña roja y roya. La ficha indica uso académico y educativo, sin licencia formal; las fotos se descargan al ejecutar el notebook y no se redistribuyen en este repositorio.
- **Por qué este dataset:** el café es un cultivo clave en Guatemala y hay pocas fotos, lo que obliga a trabajar el sobreajuste.
- **Problemas encontrados:** 24 fotos repetidas, 7 de ellas con dos etiquetas distintas; una clase minoritaria (araña roja); y, sobre todo, que **el fondo de la foto delata la clase**: phoma y minador se fotografiaron casi siempre sobre fondo blanco y araña roja siempre en campo. El notebook mide ese atajo en lugar de ocultarlo.

### 3. Clima diario de Ciudad de Guatemala (serie de tiempo, dataset propio)
- **Fuente:** armado con la [API de archivo histórico de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) (datos bajo licencia [CC BY 4.0](https://open-meteo.com/en/licence)), pidiendo el reanálisis **ERA5** del ECMWF. 9,497 días, de 2000 a 2025, con 6 variables diarias: temperatura máxima y mínima, precipitación, viento, humedad y presión.
- **Tarea:** con los días anteriores, predecir si mañana lloverá 1 mm o más. Llueve aproximadamente uno de cada cuatro días.
- **Problemas encontrados:** la fuente por defecto de la API mezcla dos modelos climáticos y produce un salto artificial en 2017 (los días con lluvia pasan de 17% a 53% de un año a otro). El notebook lo muestra comparando ambas fuentes y usa solo ERA5, que es coherente en todo el período. Son datos de reanálisis (modelados), no de una estación física.

## Modelos

### 1. MLP — género musical
- **Arquitectura:** 28 entradas → 128 → 64 → 10 salidas, con ReLU y dropout de 0.3 (12,618 parámetros).
- **Entrenamiento:** SGD con momentum, cross-entropy, early stopping con el mejor checkpoint según validación.
- **Experimentos:** rejilla de 3 tamaños de red × 3 learning rates; la red elegida se repite con 3 semillas; contraste con y sin dropout; prueba de una transformación de variables sesgadas y de pesos por clase, que no se adoptaron porque no mejoraron la validación.

### 2. CNN — enfermedades en hojas de café
- **Modelo principal (implementación propia):** 4 bloques de convolución 3×3 + batch normalization + ReLU + max pooling, de 16 a 128 filtros, con global average pooling, dropout de 0.3 y una capa final de 5 salidas (98,325 parámetros). Entrenada desde cero con SGD y momentum, sin y con *data augmentation* (volteos, rotación, zoom, brillo y contraste).
- **Comparación con transfer learning:** ResNet18 pre-entrenada en ImageNet. **Lo pre-entrenado** son todas sus capas convolucionales, que quedan congeladas; **lo entrenado aquí** es únicamente una capa final nueva de 5 salidas (2,565 parámetros).
- **Demostración del atajo del fondo:** un baseline que solo ve un marco de 16 píxeles alrededor de la foto, otro que solo conoce el tamaño original de la imagen, mapas de calor Grad-CAM escritos a mano y el acierto separado por tipo de fondo.

### 3. Redes recurrentes — ¿llueve mañana?
- **Arquitecturas comparadas:** RNN simple, LSTM y GRU, con una capa recurrente de 32 unidades, dropout de 0.3 y una salida. Cada día entra con 8 valores: las 6 variables del clima y la época del año codificada con seno y coseno.
- **Entrenamiento:** Adam, recorte de gradiente, early stopping. División **temporal**: entrenamiento hasta 2019, validación 2020–2022 y test 2023–2025.
- **Experimentos:** rejilla de 3 tipos de red × 3 ventanas (7, 14 y 30 días); margen de selección medido con el ruido entre semillas; comparación contra tres baselines: persistencia ("mañana igual que hoy"), climatología por mes y regresión logística.

## Resultados principales

Todas las cifras son sobre el conjunto de test, que cada notebook usa una sola vez al final.

### MLP

| Modelo | Accuracy | Macro-F1 |
|---|---|---|
| **MLP (128→64)** | **0.704** | **0.680** |
| Regresión logística | 0.631 | 0.591 |
| Clase mayoritaria | 0.127 | 0.023 |

Con tres semillas el macro-F1 es 0.668 ± 0.011. Los géneros mejor reconocidos son heavy metal, tango, clásica, salsa y techno (F1 sobre 0.80); el peor es jazz (0.455). Las confusiones más frecuentes son hip-hop con k-pop y reggaetón con hip-hop.

### CNN

| Modelo | Accuracy | Macro-F1 |
|---|---|---|
| **CNN propia con augmentation** | **0.820** | **0.780** |
| ResNet18 con capa final nueva | 0.863 | 0.827 |
| Baseline: solo el borde de la foto | 0.631 | 0.558 |
| Baseline: solo el tamaño original | 0.473 | 0.326 |
| Clase mayoritaria | 0.241 | 0.078 |

- La ResNet18 queda por encima de la CNN propia, pero el intervalo de confianza de la diferencia incluye el cero: no se declara ganador.
- Un modelo que no ve la hoja, solo el borde de la foto, acierta 63%. La CNN lo supera con claridad, pero su error es de 9% en fotos de estudio y de 36% en fotos de campo: su desempeño depende del fondo.
- La GPU de Apple (MPS) no es determinista: al reejecutar, las cifras de la CNN cambian (entre 81% y 86% de accuracy en siete ejecuciones). El notebook indica qué conclusiones se mantuvieron entre ejecuciones y cuáles no.

### Redes recurrentes

| Modelo | Accuracy | Macro-F1 | F1 de lluvia |
|---|---|---|---|
| **RNN simple, ventana de 7 días** | **0.833** | **0.773** | **0.657** |
| Persistencia | 0.814 | 0.754 | 0.633 |
| Regresión logística | 0.824 | 0.750 | 0.613 |
| Climatología por mes | 0.761 | 0.638 | 0.428 |

- **No se demuestra que la red supere a la persistencia** en la métrica principal: el intervalo de la diferencia en macro-F1 incluye el cero. En accuracy hay una señal débil a favor de la red que depende de la semilla.
- La RNN simple y la GRU quedan dentro del margen de ruido con ventanas de 14 y 30 días (con 7 días la RNN simple queda algo por encima), y la LSTM quedó por debajo en las tres ventanas. Cada combinación se entrenó con una sola semilla. Las ventanas de 14 y 30 días no aportaron sobre la de 7: la memoria útil de la lluvia se agota en pocos días.
- En las estimaciones puntuales, la red va mejor que la persistencia en la época lluviosa y peor en la seca, donde casi nunca anuncia lluvia.

## Instalación y ejecución

Requiere Python 3.12. Con [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Esaban17/dnn-project.git
cd dnn-project
uv venv --python 3.12
uv pip install -r requirements.txt
uv run jupyter lab
```

Con `pip`, o en Google Colab:

```bash
pip install -r requirements.txt
```

Para ejecutar un notebook completo desde la terminal:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace 01_MLP.ipynb
```

- Cada notebook descarga sus datos a `data/` la primera vez (no requiere credenciales) y guarda los pesos en `checkpoints/`. Ninguna de las dos carpetas se versiona.
- El código usa GPU si existe, en este orden: `cuda`, `mps`, `cpu`.
- Versiones con las que se ejecutó: Python 3.12, PyTorch 2.15, torchvision 0.29, pandas 3.1 y scikit-learn 1.9. `requirements.txt` no fija versiones.
- Tiempos aproximados en un Mac con Apple Silicon: 2 minutos el MLP, 10 minutos la CNN (más la descarga de 1.6 GB la primera vez) y 1 minuto las redes recurrentes.

## Estructura del repositorio

```
01_MLP.ipynb        MLP: género musical
02_CNN.ipynb        CNN: enfermedades en hojas de café
03_RNN.ipynb        RNN, LSTM y GRU: lluvia en Ciudad de Guatemala
requirements.txt    Dependencias
docs/decisions/     Una nota por cada decisión de diseño, con su porqué y sus alternativas
docs/specs/         Requerimientos y criterios de aceptación de cada notebook
REVIEW.md           Reglas con las que se revisó cada cambio
```

## Conclusiones y aprendizajes

- **Un baseline simple es la vara de medir.** El MLP supera a la regresión logística por unos 7 puntos de accuracy, pero la mejor red recurrente no logra demostrar ventaja sobre "mañana igual que hoy". Sin baselines, un 83% de accuracy habría parecido un buen resultado.
- **Los datos esconden más problemas que el modelo.** En los tres datasets apareció algo que habría inflado o invalidado los resultados: canciones duplicadas entre particiones, un fondo que delata la clase y una fuente de datos que cambia de modelo en 2017. Encontrarlos fue una parte central del trabajo.
- **Un número alto no prueba que el modelo aprendió lo correcto.** La CNN acierta 82%, pero un clasificador que solo mira el borde de la foto acierta 63%. Medir el atajo fue más informativo que el accuracy.
- **Una sola ejecución engaña.** El resultado cambia con la semilla (±0.01 de macro-F1 en el MLP) y, en GPU, incluso con la misma semilla. Repetir con varias semillas y reportar intervalos evitó conclusiones que eran ruido, como declarar ganadora a la red más grande.
- **El modelo más complejo no siempre gana.** La red mediana empató con una 14 veces más grande, y ni la GRU ni la LSTM mejoraron a la RNN simple, que tiene entre 3 y 4 veces menos parámetros. Cuando la diferencia cabe dentro del ruido, conviene quedarse con el modelo más simple.
- **El optimizador condiciona el trabajo.** Con SGD hubo que buscar el learning rate: en el MLP, con 0.001 ninguna red terminó de converger en 200 épocas. En las redes recurrentes se usó Adam con su valor por defecto, sin búsqueda. No es una comparación directa, porque son tareas distintas.
- **El conjunto de test se gasta.** Mirarlo antes de tiempo, aunque sea para motivar un experimento, contamina la evaluación. Donde ocurrió, quedó declarado en el notebook correspondiente.

**Limitaciones generales:** datasets pequeños, lo que hace ruidosas las métricas por clase; etiquetas de género musical discutibles; fotos de café tomadas en condiciones que dependen de la clase; datos de clima modelados y no medidos en una estación.

**Mejoras posibles:** normalizar títulos y artistas para eliminar casi-duplicados; fotos de café con fondo controlado o segmentación de la hoja; más variables climáticas (nubosidad, punto de rocío) y un umbral de decisión ajustado en validación; un Transformer sobre las mismas ventanas de clima.
