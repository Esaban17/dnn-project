# Proyecto Final — Introducción a Deep Learning (DS405)

**Estudiante:** Estuardo Saban

Tres arquitecturas de redes neuronales profundas implementadas en PyTorch, cada una sobre un problema real y un dataset distinto, más un cuarto notebook con el punto extra del enunciado: un Transformer (mini-GPT) con la atención escrita a mano. Cada notebook sigue el mismo recorrido: exploración de los datos, preprocesamiento, modelo, entrenamiento, evaluación y análisis de errores, y está versionado con sus salidas para poder leerse directamente en GitHub.

| Notebook | Arquitectura | Problema | Dataset |
|---|---|---|---|
| [`01_MLP.ipynb`](01_MLP.ipynb) | MLP | Clasificar el género musical de una canción | Spotify Tracks |
| [`02_CNN.ipynb`](02_CNN.ipynb) | CNN | Detectar enfermedades en hojas de café | Coffee Leaf Diseases |
| [`03_RNN.ipynb`](03_RNN.ipynb) | RNN, LSTM y GRU | Predecir si lloverá mañana en Ciudad de Guatemala | Propio, armado con la API de Open-Meteo |
| [`04_Transformer.ipynb`](04_Transformer.ipynb) | Transformer (mini-GPT), punto extra | Generar títulos de canciones según el género | Spotify Tracks (títulos) |

## Datasets

### 1. Spotify Tracks (datos tabulares)
- **Fuente:** [`maharshipandya/spotify-tracks-dataset`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) en Hugging Face (licencia BSD). 114,000 filas de 114 géneros (una misma canción puede aparecer en varias filas), con features de audio como energía, tempo, valencia y acústica.
- **Lo que se usa:** 10 géneros (salsa, reggaetón, tango, clásica, heavy metal, hip-hop, jazz, techno, country y k-pop). Se eligió un subconjunto porque entre los 114 géneros hay etiquetas que se solapan (por ejemplo `latin` y `latino`) y solo se dispone de features de audio.
- **Problemas encontrados:** la misma canción aparece etiquetada en varios géneros y repetida con otro identificador. Tras una limpieza estricta quedan **7,757 canciones**, entre 464 (jazz) y 984 (heavy metal) por género, sin canciones repetidas entre entrenamiento, validación y test según las tres claves de la limpieza (identificador, título + artista y features idénticas). Una comprobación hecha fuera del notebook, ignorando mayúsculas en título y artista, encontró 7 pares de casi-duplicados que cruzan particiones; el notebook lo declara como limitación.

### 2. Coffee Leaf Diseases (imágenes)
- **Fuente:** [`brainer-fp66/coffee-leaf-diseases`](https://huggingface.co/datasets/brainer-fp66/coffee-leaf-diseases) en Hugging Face. 2,164 fotos de hojas de café en 5 clases: sana, minador, phoma, araña roja y roya. La ficha indica uso académico y educativo, sin licencia formal; las fotos se descargan al ejecutar el notebook y no se redistribuyen en este repositorio.
- **Por qué este dataset:** el café es un cultivo clave en Guatemala y hay pocas fotos, lo que obliga a trabajar el sobreajuste.
- **Problemas encontrados:** 24 contenidos repetidos (24 fotos sobrantes), 7 de ellos con dos etiquetas distintas; una clase minoritaria (araña roja); y, sobre todo, que **el fondo de la foto delata la clase**: phoma y minador se fotografiaron casi siempre sobre fondo claro y araña roja casi siempre en campo (115 de sus 116 fotos de entrenamiento). El notebook mide ese atajo en lugar de ocultarlo.

### 3. Clima diario de Ciudad de Guatemala (serie de tiempo, dataset propio)
- **Fuente:** armado con la [API de archivo histórico de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) (Open-Meteo publica sus datos bajo [CC BY 4.0](https://open-meteo.com/en/licence) según su página de licencia, consultada el 30 de noviembre de 2026), pidiendo el reanálisis **ERA5** del ECMWF. 9,497 días, de 2000 a 2025, con 6 variables diarias: temperatura máxima y mínima, precipitación, viento, humedad y presión.
- **Tarea:** con los días anteriores, predecir si mañana lloverá 1 mm o más. Llueve aproximadamente uno de cada cuatro días.
- **Problemas encontrados:** la fuente por defecto de la API combina modelos climáticos distintos según el año y produce un salto artificial en 2017 (los días con lluvia pasan de 17% a 53% de un año a otro). El notebook lo muestra comparando ambas fuentes y usa solo ERA5, que es coherente en todo el período. Son datos de reanálisis (modelados), no de una estación física.

### Punto extra: títulos de Spotify (texto)
- **Fuente:** el mismo archivo del dataset 1. En lugar de las features de audio se usan dos columnas: el título de la canción y su género, con los 114 géneros.
- **Lo que se usa:** pares género + título únicos con títulos de 2 a 60 caracteres, tal como vienen (mayúsculas, acentos y sufijos como "- Remastered"). El alfabeto es el menor conjunto de caracteres que cubre el 99% del texto de entrenamiento: 193 caracteres. Los títulos con algún otro carácter se excluyen (5,593 de 97,115 pares, el 5.8%) y quedan **91,522 pares**.
- **Problemas encontrados:** un mismo título aparece con variantes ("- Live", "(feat. …)", otra capitalización) y en varios géneros. Para que ninguna variante de un título de test esté en entrenamiento, la división 80/10/10 reparte grupos de "título base" y no pares sueltos. La exclusión por alfabeto es muy desigual: cantopop conserva 67 de sus 926 pares, y esos géneros no se interpretan.

## Modelos

### 1. MLP — género musical
- **Arquitectura:** 28 entradas → 128 → 64 → 10 salidas, con ReLU y dropout de 0.3 (12,618 parámetros).
- **Entrenamiento:** SGD con momentum, cross-entropy, early stopping con el mejor checkpoint según validación.
- **Experimentos:** rejilla de 3 tamaños de red × 3 learning rates; la red elegida se repite con 3 semillas; contraste con y sin dropout; prueba de una transformación de variables sesgadas y de pesos por clase, que no se adoptaron porque no mejoraron la validación.

### 2. CNN — enfermedades en hojas de café
- **Modelo principal (implementación propia):** 4 bloques de convolución 3×3 + batch normalization + ReLU + max pooling, de 16 a 128 filtros, con global average pooling, dropout de 0.3 y una capa final de 5 salidas (98,325 parámetros). Entrenada desde cero con SGD y momentum, sin y con *data augmentation* (volteos, rotación, zoom, brillo y contraste).
- **Comparación con transfer learning:** ResNet18 pre-entrenada en ImageNet. **Lo pre-entrenado** es todo el backbone (convoluciones y batch normalization), que queda congelado; **lo entrenado aquí** es únicamente una capa final nueva de 5 salidas (2,565 parámetros).
- **Demostración del atajo del fondo:** un baseline que solo ve un marco de 16 píxeles alrededor de la foto, otro que solo conoce el tamaño original de la imagen, mapas de calor Grad-CAM escritos a mano y el acierto separado por tipo de fondo.

### 3. Redes recurrentes — ¿llueve mañana?
- **Arquitecturas comparadas:** RNN simple, LSTM y GRU, con una capa recurrente de 32 unidades, dropout de 0.3 y una salida. Cada día entra con 8 valores: las 6 variables del clima y la época del año codificada con seno y coseno.
- **Entrenamiento:** Adam, recorte de gradiente, early stopping. División **temporal**: entrenamiento hasta 2019, validación 2020–2022 y test 2023–2025.
- **Experimentos:** rejilla de 3 tipos de red × 3 ventanas (7, 14 y 30 días); margen de selección medido con el ruido entre semillas; comparación contra tres baselines: persistencia ("mañana igual que hoy"), climatología por mes y regresión logística.

### 4. Transformer — títulos de canciones por género (punto extra)
- **Arquitectura (implementación propia, nada pre-entrenado):** mini-GPT a nivel de carácter con 4 capas, 4 cabezas de atención, dimensión 128 y contexto de 64 posiciones (866,114 parámetros). La atención causal multi-cabeza está escrita a mano con capas básicas de PyTorch, sin `nn.Transformer` ni `nn.MultiheadAttention`, y el notebook comprueba que coincide con la de PyTorch y que la máscara causal impide mirar el futuro. El positional encoding es aprendido.
- **Condicionamiento:** cada secuencia empieza con una marca de género (por ejemplo `<salsa>`) y sigue con el título carácter por carácter; para generar se le da solo la marca.
- **Entrenamiento:** AdamW con calentamiento y decaimiento coseno del learning rate, hasta 6,000 pasos, con el mejor checkpoint según validación; 3 semillas con positional encoding y 1 sin él.
- **Experimentos:** comparación contra modelos de n-gramas de caracteres (unigramas, bigramas, trigramas y su interpolación); el mismo modelo sin positional encoding; la loss con el género correcto frente a un género equivocado a propósito; y cuántos títulos generados son nuevos o casi copias de los de entrenamiento.

## Resultados principales

Las tablas son de test: cada notebook lo evalúa una sola vez, en su sección de evaluación. Las comparaciones entre arquitecturas y entre ventanas son de validación. Los usos previos de test durante el desarrollo están declarados en cada notebook. La negrita marca el modelo principal de cada notebook, no necesariamente el mejor.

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

- La ResNet18 queda por encima de la CNN propia, también en el promedio de tres semillas, pero el intervalo de confianza de la diferencia incluye el cero: no se declara ganador. La comparación no es pareja: la ResNet18 se entrenó sin augmentation.
- Un modelo que no ve la hoja, solo el borde de la foto, acierta 63%. La CNN lo supera con claridad, pero su error es de 9% en fotos de estudio y de 36% en fotos de campo: su desempeño depende del fondo.
- La GPU de Apple (MPS) no es determinista: al reejecutar, las cifras de la CNN cambian en unos pocos puntos de accuracy, y el recall de araña roja en test varió entre 0.33 y 0.83 en siete ejecuciones. El notebook indica qué conclusiones se mantuvieron entre ejecuciones y cuáles no.

### Redes recurrentes

| Modelo | Accuracy | Macro-F1 | F1 de lluvia |
|---|---|---|---|
| **RNN simple, ventana de 7 días** | **0.833** | **0.773** | **0.657** |
| Persistencia | 0.814 | 0.754 | 0.633 |
| Regresión logística | 0.824 | 0.750 | 0.613 |
| Climatología por mes | 0.761 | 0.638 | 0.428 |

- **No se demuestra que la red supere a la persistencia** en la métrica principal: el intervalo de la diferencia en macro-F1 incluye el cero. En accuracy hay una señal débil a favor de la red que depende de la semilla.
- En validación, la RNN simple y la GRU quedan dentro del margen de ruido con ventanas de 14 y 30 días (con 7 días la RNN simple queda algo por encima), y la LSTM quedó por debajo en las tres ventanas. Cada combinación se entrenó con una sola semilla. El largo de la ventana no mostró tendencia (macro-F1 promedio de 0.742, 0.739 y 0.744 con 7, 14 y 30 días); la mejor corrida fue la de 7 días, por menos que el margen de ruido. Las redes casi no usan los días lejanos y la memoria de la lluvia sin estacionalidad se apaga en una o dos semanas: es una hipótesis compatible con esos datos, no una medición.
- En las estimaciones puntuales, la red va mejor que la persistencia en la época lluviosa y peor en recall y F1 de lluvia en la seca, donde casi nunca anuncia lluvia.

### Transformer (punto extra)

Es una tarea de generación, así que no hay accuracy ni matriz de confusión: se compara la loss por carácter (más baja es mejor) contra modelos de n-gramas.

| Modelo | Loss (nats) | Bits por carácter | Perplejidad |
|---|---|---|---|
| **Mini-GPT (semilla 42)** | **1.8007** | **2.5978** | **6.054** |
| Interpolación de n-gramas | 2.3467 | 3.3856 | 10.451 |
| Trigramas | 2.3670 | 3.4149 | 10.666 |
| Bigramas | 2.6904 | 3.8814 | 14.737 |
| Unigramas | 3.5318 | 5.0952 | 34.184 |
| Uniforme | 5.2679 | 7.5999 | 194.000 |

- **El modelo supera a los n-gramas más allá del ruido.** En validación, con tres semillas, la loss es 1.8167 ± 0.0007 nats frente a 2.3549 del mejor baseline (diferencia de 0.5382; el ruido entre semillas es 0.0015). En test, con la semilla 42, la diferencia es de 0.5460. En test acierta el siguiente carácter el 46.3% de las veces con su primera opción.
- **El modelo usa el género.** Con el género barajado, la loss de validación sube +0.1573 ± 0.0036 nats (diferencia pareada, tres semillas; ruido 0.0072). En test, con la semilla 42, sube +0.1541.
- **Quitar el positional encoding empeora la loss de validación:** 1.9110 frente a 1.8174 con la semilla 42 (+0.0936 nats; ruido 0.0015). Es una sola corrida sin positional encoding: no es una diferencia pareada y el ruido de esa variante no se midió.
- **Lo generado es en su mayoría nuevo, pero con palabras inventadas.** De 1,000 títulos generados con temperatura 1.0, el 97.4% no está en entrenamiento ni por título base, y el 7.4% es copia casi literal de un título de entrenamiento, con una medida aproximada que puede subestimar las copias, frente al 16.5% de 1,000 títulos reales de validación con la misma medida. A cambio, 815 de los 1,000 tienen al menos una palabra que no aparece en entrenamiento. Nadie evaluó si los títulos tienen sentido. Algunos ejemplos, tal como salen (el primero generado de cada género): 'Que Te Tantame De Ti' (salsa), 'Un Ragma En Te La - Remasterizado' (tango), 'Vibral Feeling' (techno), "I'll Getter's Not Thing" (jazz).
- **Salvedades.** Los cuatro entrenamientos corrieron los 6,000 pasos sin que actuara la parada temprana. Algunas cifras varían entre el segundo y el cuarto decimal de una ejecución a otra (por ejemplo, la perplejidad media de validación, 6.151 o 6.152); las de la tabla de test y las val loss de los cuatro entrenamientos coincidieron en todas las ejecuciones comparadas de esta versión. Durante la construcción el notebook completo se ejecutó diez veces y cada ejecución evaluó test una vez; el umbral del alfabeto se subió de 98% a 99% después de una primera versión que ya había evaluado test. El notebook lo declara.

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
- Versiones con las que se ejecutó: Python 3.12, PyTorch 2.15, torchvision 0.29, pandas 3.1 y scikit-learn 1.9, según el entorno local. `requirements.txt` no fija versiones.
- Tiempos aproximados en un Mac con Apple Silicon: 2 minutos el MLP; unos 10 minutos la CNN la primera vez (incluida la descarga de 1.6 GB) y unos 8 las siguientes; 1 minuto las redes recurrentes; unos 10 minutos el Transformer.

## Estructura del repositorio

```
01_MLP.ipynb          MLP: género musical
02_CNN.ipynb          CNN: enfermedades en hojas de café
03_RNN.ipynb          RNN, LSTM y GRU: lluvia en Ciudad de Guatemala
04_Transformer.ipynb  Transformer (mini-GPT): títulos de canciones por género (punto extra)
requirements.txt      Dependencias
docs/decisions/       Una nota por cada decisión de diseño, con su porqué y sus alternativas
docs/specs/           Requerimientos y criterios de aceptación de cada notebook
REVIEW.md             Reglas con las que se revisó cada cambio
```

## Conclusiones y aprendizajes

- **Un baseline simple es la vara de medir.** El MLP supera a la regresión logística por unos 7 puntos de accuracy, pero la mejor red recurrente no logra demostrar ventaja sobre "mañana igual que hoy". Sin baselines, un 83% de accuracy habría parecido un buen resultado.
- **Los datos esconden más problemas que el modelo.** En los tres datasets apareció algo que infla o distorsiona los resultados: canciones duplicadas entre particiones y una fuente de datos que cambia de modelo en 2017, que se corrigieron, y un fondo que delata la clase, que se midió pero no se neutralizó y probablemente explica parte del 82% de la CNN. Encontrarlos fue una parte central del trabajo.
- **Un número alto no prueba que el modelo aprendió lo correcto.** La CNN acierta 82%, pero un clasificador que solo mira el borde de la foto acierta 63%. Medir el atajo fue más informativo que el accuracy.
- **Una sola ejecución engaña.** El resultado cambia con la semilla (±0.01 de macro-F1 en el MLP) y, en GPU, incluso con la misma semilla. Medir la variación entre semillas y los intervalos evitó tomar como resultado diferencias que no se distinguen del ruido: en el MLP, la red grande superaba a la mediana por 0.002 de macro-F1 en validación, y en la CNN no se declaró ganador frente a la ResNet18.
- **El modelo más complejo no siempre gana.** La red mediana empató con una 14 veces más grande, y ni la GRU ni la LSTM mejoraron a la RNN simple más allá del ruido (en validación, con una semilla por combinación), y tienen entre 3 y 4 veces más parámetros. Cuando la diferencia cabe dentro del ruido, conviene quedarse con el modelo más simple.
- **El optimizador condiciona el trabajo.** Con SGD hubo que buscar el learning rate: en el MLP, con 0.001 ninguna red terminó de converger en 200 épocas. En las redes recurrentes se usó Adam con su valor por defecto, sin búsqueda. No es una comparación directa, porque son tareas distintas.
- **Conviene medir si el modelo usa lo que se le da.** En el Transformer no se supuso que la marca de género servía: se le dio un género equivocado a propósito y la loss de validación subió más allá del ruido en las tres semillas.
- **El conjunto de test se gasta.** Mirarlo antes de tiempo, aunque sea para motivar un experimento, contamina la evaluación. Donde ocurrió, quedó declarado en el notebook correspondiente.

**Limitaciones generales:** datasets pequeños, lo que hace ruidosas las métricas por clase; etiquetas de género musical discutibles; fotos de café tomadas en condiciones que dependen de la clase; datos de clima modelados y no medidos en una estación; un mini-GPT que no se entrenó hasta que actuara la parada temprana y cuyos títulos nadie evaluó.

**Mejoras posibles:** normalizar títulos y artistas para eliminar casi-duplicados; fotos de café con fondo controlado o segmentación de la hoja; más variables climáticas (nubosidad, punto de rocío) y un umbral de decisión ajustado en validación; un Transformer sobre las mismas ventanas de clima; entrenar el mini-GPT más pasos y repetir su ablación con tres semillas.
