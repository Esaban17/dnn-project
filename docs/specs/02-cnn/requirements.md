# 02-CNN: enfermedades en hojas de café con una CNN propia y una ResNet18 de comparación

> Clasificación: cambio **grande en volumen pero de un solo módulo** (un notebook, sin contratos de API, sin auth, sin migraciones). Un solo grupo (G1), complejidad media-alta (8 entrenamientos de CNN, Grad-CAM a mano, transfer learning, medición del atajo del fondo), sin `⚠ parada`. El riesgo principal es el tiempo de ejecución (ver Riesgos y PD-9).

## Contexto
El enunciado de DS405 exige una CNN de visión con las 6 visualizaciones obligatorias y las 7 secciones. Se resuelve con `brainer-fp66/coffee-leaf-diseases` (decisión de usuario, `docs/decisions/2026-11-27-cnn-hojas-cafe.md`): 5 clases (Healthy, Miner, Phoma, Red Spider Mite, Rust), particiones ya hechas (train 1,511 / val 323 / test 330). Modelo principal: CNN propia desde cero; comparación: ResNet18 pre-entrenada con solo la capa final entrenable. **Hallazgo medido antes de escribir este spec**: el fondo de la foto (estudio claro vs. campo) y la resolución de origen se correlacionan con la clase; la CNN puede acertar mirando el fondo. El usuario decidió medirlo y demostrarlo, sin neutralizarlo, e interpretar el accuracy con cautela. El usuario toma las decisiones de diseño y quiere aprender: cada una se explica en el notebook (R08) y lo que aún tiene alternativas reales queda en "Puntos de decisión abiertos". Lecciones aplicadas del MLP (`docs/decisions/2026-11-28-mlp-ajustes-tras-primera-ejecucion.md`): ninguna cifra de test motiva decisiones, las conclusiones se escriben tras ejecutar, no se afirma más de lo que muestran los datos y se declara lo que no se midió.

## Alcance / Fuera de alcance
**Entra**
- Un único archivo `02_CNN.ipynb` en la raíz, ejecutable de arriba abajo desde kernel limpio y versionado con salidas.
- Descarga de los 4 parquet a `data/`, caché de imágenes redimensionadas, EDA, duplicados por hash, normalización, augmentation, CNN propia (sin y con augmentation), ResNet18 con capa final entrenable, baselines (mayoritaria y borde), Grad-CAM, evaluación en test, incertidumbre, análisis de errores y conclusiones.
- Asserts dentro del notebook para los invariantes de la sección siguiente.

**No entra**
- `03_RNN`, el extra (+15), actualizar `README.md` (Q-1), CI, deploy, suite de pruebas aparte.
- Dependencias nuevas en `requirements.txt` (todo con torch, torchvision, numpy, pandas, pyarrow, scikit-learn, matplotlib, seaborn y pillow).
- Neutralizar el atajo del fondo (recortar la hoja, aumentar el fondo, enmascarar): solo se mide.
- Más arquitecturas de CNN, búsqueda de augmentation, fine-tuning de la ResNet, pesos por clase o muestreo.
- Reabrir decisiones ya tomadas (siguiente sección).

## Decisiones ya tomadas (no se reabren; deben quedar explicadas en el notebook)
**Del usuario**: dataset y tarea; PyTorch; un notebook por modelo; CNN propia desde cero como modelo principal y ResNet18 pre-entrenada (ImageNet) reentrenando solo la capa final; atajo del fondo medido y demostrado con un baseline que solo ve el borde y mapas de calor; una arquitectura de 4 bloques convolucionales (16 a 128 filtros) entrenada sin y con augmentation; SGD con momentum.

**Del orquestador (ya explicadas al usuario)**: entrada 224×224 redimensionando la foto completa (se deforma un poco); descarga única a `data/` y caché compacto de imágenes ya redimensionadas; duplicados por hash del contenido (se quitan de train y se reporta cuántos); desbalance sin corregir (macro-F1 y recall de Red Spider Mite); batch normalization en la CNN propia; cross-entropy; macro-F1 junto con accuracy; early stopping y mejor checkpoint por val loss; lr en {0.001, 0.01, 0.1} probado con la CNN propia con augmentation y elegido por validación, la corrida sin augmentation usa el mismo lr; configuración final repetida con semillas 42, 43 y 44 (promedio ± desviación), modelo reportado el de semilla 42 fijado antes de tocar test; ResNet con features precalculadas una sola vez (sin augmentation) y normalización ImageNet, CNN propia con estadísticas de train; Grad-CAM a mano sobre el último bloque convolucional; baselines clase mayoritaria y regresión logística sobre color del borde; test una sola vez al final; presupuesto de ~15 min en un Mac M5 Pro con MPS (si no cabe, decide el usuario).

**Del proyecto** (`CLAUDE.md`/`REVIEW.md`): dispositivo `cuda → mps → cpu`; semillas fijas de `random`, `numpy` y `torch`; guardar el mejor checkpoint según validación; `data/` y `checkpoints/` ignorados por git; las imágenes se descargan, no se redistribuyen (licencia no especificada).

## Requisitos funcionales
- **RF-1** Descargar los 4 parquet públicos (`train/0000`, `train/0001`, `validation/0000`, `test/0000`) a `data/` sin credenciales y sin repetir la descarga si ya existen o si ya existe el caché.
- **RF-2** Decodificar, redimensionar a 224×224 RGB y guardar un caché compacto (imágenes `uint8`, etiquetas, partición, hash del contenido original y tamaño original). Las ejecuciones siguientes leen solo el caché.
- **RF-3** EDA: conteo por clase y partición, ejemplos como rejilla de fotos, resoluciones por clase, luminancia del borde por clase, duplicados.
- **RF-4** Quitar de train las imágenes cuyo hash aparece en val o test y reportarlo; verificar que no queda fuga por contenido idéntico.
- **RF-5** Normalizar (estadísticas de train para la CNN propia; constantes de ImageNet para la ResNet) y definir el augmentation solo para train.
- **RF-6** Definir y resumir la CNN propia y la ResNet18 (con backbone congelado), con salida de 5 logits.
- **RF-7** Entrenar con loop manual, cross-entropy, SGD con momentum, early stopping y mejor checkpoint por val loss; elegir lr entre 3 valores con la CNN con augmentation; entrenar la CNN sin augmentation con el mismo lr; repetir la configuración final con 3 semillas.
- **RF-8** Precalcular features de la ResNet una vez y entrenar la capa final sobre ellas.
- **RF-9** Baselines: clase mayoritaria y regresión logística sobre features de color del borde (solo train para ajustar).
- **RF-10** Evaluar una vez en test los modelos ya fijados; cuantificar la incertidumbre de cada cifra.
- **RF-11** Demostrar el atajo del fondo: baseline de borde (val y test), Grad-CAM implementado a mano, lectura honesta.
- **RF-12** Análisis de errores y conclusiones (interpretación, limitaciones, mejoras).

## Requisitos no funcionales relevantes
- Reproducibilidad: semillas fijas, dispositivo `cuda → mps → cpu`, ejecución completa con `nbconvert` sin intervención.
- Tiempo: ~15 min con el caché ya creado en un Mac M5 Pro con MPS; la primera ejecución añade descarga (1.7 GB) y decodificado. Se imprime el tiempo de cada entrenamiento y el total. **No medido todavía**: lo mide la primera ejecución (PD-9 si no cabe).
- Memoria: no cargar los 1.7 GB de parquet completos; procesar por lotes de filas y redimensionar sobre la marcha. Caché estimado ~330 MB (2,164 × 224×224×3 bytes).
- Legibilidad en GitHub: salidas compactas (sin una línea por época; resumen por corrida), figuras con título y ejes. **Límite de tamaño del `.ipynb`: objetivo ≤ 4 MB, tope 6 MB** (el del MLP pesa 1.8 MB). Imágenes en rejillas de miniaturas (≤ 224 px por foto, figuras PNG a ≤ 100 dpi), una sola figura por rejilla, nunca fotos sueltas en bucle.
- Idioma: markdown y comentarios en español; identificadores en inglés.
- Compatibilidad con Colab: solo librerías ya presentes en `requirements.txt`.

## Reglas de negocio y casos borde
Invariantes que el notebook comprueba con `assert` (cumplen el rol de pruebas de propiedades; INV-14 se comprueba por lectura).

| ID | Invariante | Se comprueba en |
|---|---|---|
| INV-1 | Mapeo fijo de 5 clases (0 Healthy, 1 Miner, 2 Phoma, 3 Red Spider Mite, 4 Rust); las 3 particiones contienen las 5 clases | G1-AC15 |
| INV-2 | Caché: forma `(N,224,224,3)` `uint8`, N por partición = filas del parquet (1,511 / 323 / 330; si el snapshot cambia, se explica sin forzar); releer el caché da arreglos idénticos | G1-AC3 |
| INV-3 | Tras la limpieza ningún hash de train aparece en val ni en test; ningún hash tiene dos etiquetas distintas; el reporte de duplicados suma lo que se quitó | G1-AC13 |
| INV-4 | La proporción de cada clase en cada partición difiere de la global en ≤ 1 punto porcentual | G1-AC14 |
| INV-5 | Media y desviación de la CNN propia = calculadas solo con train; train normalizado tiene media ≈ 0 y std ≈ 1 por canal; las constantes de la ResNet son exactamente las de ImageNet y no se recalculan; no hay NaN/inf | G1-AC16 |
| INV-6 | Augmentation: conserva forma, dtype y rango, no cambia la etiqueta, con parámetros aleatorios distintos por imagen (no uno por lote), y no se aplica nunca a val/test; el pipeline de val/test es determinista (misma entrada, misma salida) | G1-AC17 |
| INV-7 | CNN propia: 4 bloques, filtros 16/32/64/128, salida `(B,5)` de logits sin softmax; `sum(p.numel())` coincide con el conteo impreso | G1-AC18 |
| INV-8 | ResNet: todos los parámetros del backbone con `requires_grad=False`; entrenables = solo la capa final (`512×5+5 = 2,565`); backbone en `eval()` y sus pesos y estadísticas de BN idénticos antes y después de entrenar la capa final | G1-AC20, AC27 |
| INV-9 | Features precalculadas de la ResNet = salida del backbone calculada en línea sobre un lote (tolerancia documentada) | G1-AC27 |
| INV-10 | La evaluación va con `model.eval()` y sin gradientes (`assert not model.training`) | G1-AC22 |
| INV-11 | Por corrida: `best_epoch <= epochs_run <= max_epochs`; si hubo parada temprana, `epochs_run == best_epoch + patience`; la métrica del checkpoint recargado coincide con la registrada (tolerancia por MPS) | G1-AC22 |
| INV-12 | Las features del borde no dependen del interior: reemplazar el centro de las imágenes por ruido no cambia las features (propiedad); el baseline de borde se ajusta solo con train | G1-AC24 |
| INV-13 | Matriz de confusión suma el tamaño de test y cada fila el soporte de la clase; softmax suma 1; Grad-CAM tiene la forma del mapa de activación enganchado (14×14 con la cabeza recomendada en PD-3; el notebook la calcula y no la fija a mano), valores en [0,1], y el hook no cambia los logits | G1-AC31, AC33, AC34 |
| INV-14 | (por lectura) Test no se usa antes de la sección 6 ni para decidir nada; ver R04 | G1-AC23 |

**Excepción acotada sobre test antes de la sección 6** (se declara en el notebook y es la única): se pueden leer sus etiquetas, conteos por clase, hashes y tamaños originales, solo para duplicados, estratificación e INV-1/INV-4. Ningún estadístico de píxeles (luminancia, color, medias), ninguna evaluación de modelo ni baseline.

Casos borde:
- **Imágenes duplicadas**: 1 repetida byte a byte en test (dentro de la misma partición). Regla por defecto en PD-11.
- **Atajo del fondo**: Red Spider Mite tiene 0% de fondo claro (todas en campo), Phoma y Miner casi 100% claro (medido en test por el orquestador antes de este spec; **esa cifra de test motivó** el baseline de borde, el Grad-CAM, PD-8 y PD-10, y el notebook lo declara; la medición propia del notebook se hace con train, ver G1-AC11). Si el baseline de borde ya rinde mucho, el accuracy de la CNN no demuestra reconocimiento de la enfermedad; si rinde poco, tampoco prueba lo contrario. El texto debe decirlo así.
- **Resolución correlacionada con la clase** (p. ej. las 74 Phoma de test son 2048×1024): el redimensionado a 224×224 quita el tamaño pero no necesariamente la relación de aspecto original (deformación distinta), ni la nitidez, ni el recompresión JPEG. No se mide más allá de la tabla de resoluciones por clase (PD-10 propone un baseline extra); se declara.
- **Soportes pequeños**: 26 imágenes de Red Spider Mite en test; una imagen cambia su recall en ≈ 3.8 puntos. Las diferencias pequeñas son ruido y el notebook lo cuantifica (G1-AC32).
- **Posible fuga no medible**: el dataset no trae identificador de planta, hoja ni sesión; fotos casi idénticas (ráfagas, recortes, re-codificaciones) o de la misma hoja pueden cruzar particiones sin tener el mismo hash. Se declara como no medido.
- **Divergencia (loss NaN) con lr 0.1** o **no convergencia con lr 0.001** dentro de `max_epochs`: se marca en la tabla y se discute, no se oculta.
- **Hash repetido con etiquetas distintas**: debe contarse y resolverse (se quita de todas las particiones) o confirmar que son 0.
- **Snapshot del dataset**: la URL apunta a `refs/convert/parquet`; si los conteos difieren, se explica en lugar de forzar.
- **Pesos de ImageNet**: se descargan de la fuente pública de torchvision (sin credenciales; no se versionan). Sin red, error claro.

## Flujos del mapa de features que toca
No existe `docs/feature-map.md`; no aplica. La verificación equivalente al E2E es `uv run jupyter nbconvert --to notebook --execute --inplace 02_CNN.ipynb` (ADR `2026-11-27-flujo-adaptado-notebooks.md`); `[E2E]` = se comprueba tras esa ejecución, leyendo el notebook guardado.

## Archivos afectados
- Crea: `02_CNN.ipynb` (raíz).
- Genera en ejecución, ignorados por git: `data/*.parquet`, `data/<caché de imágenes>`, `checkpoints/*.pt`.
- No cambia: `requirements.txt`, `.gitignore`, `README.md`, `CLAUDE.md`, `REVIEW.md`, `01_MLP.ipynb`.
- Docs: este spec; ver Q-2 (ADR con las decisiones de diseño).

## Precondiciones del grupo
Antes de implementar G1 el usuario resuelve los puntos "requieren decisión del usuario" (PD-1 a PD-10) y se registran en `docs/decisions/`. G1 no escribe valores por defecto para ellos (G1-AC42). Si no se resuelve PD-9 y el notebook no cabe en el tiempo, el implementador se detiene y avisa.

## Grupos de tareas

### G1 — Notebook `02_CNN.ipynb` completo
Un solo grupo: un archivo, un flujo de datos, secciones dependientes. Complejidad: media-alta. Puede haber varios commits internos; el revisor lee el rango completo.

- Tareas: construir el notebook en las 7 secciones; escribir los asserts; ejecutarlo desde kernel limpio con `nbconvert --inplace` y dejar las salidas guardadas.
- Archivos: `02_CNN.ipynb`.

**Reproducibilidad y entrega**
- G1-AC1 [E2E] La ejecución completa desde kernel limpio termina con código 0, sin editar celdas. Se prueba dos veces: con `data/` sin caché (descarga + caché) y con caché presente.
- G1-AC2 [E2E] (R01) 0 celdas con salida `error`, `execution_count` consecutivos 1..N y toda celda que imprime o grafica tiene su salida guardada.
- G1-AC3 [E2E] (R07) Descarga de las URLs públicas sin credenciales, crea `data/`, no repite descarga si el archivo existe; con el caché presente no abre los parquet ni descarga datos (se imprime "caché reutilizado"; los pesos de ResNet18 se descargan una vez y quedan en la caché de torch); INV-2; el caché se invalida si cambia la resolución. `git ls-files` no lista nada de `data/`, `checkpoints/` ni `.pt`.
- G1-AC4 El diff del grupo solo agrega `02_CNN.ipynb`; `requirements.txt` no cambia y todo `import` es stdlib o está en `requirements.txt`.
- G1-AC5 [E2E] (R05) Una celda temprana fija semillas de `random`, `numpy` y `torch` (y los generadores del barajado y del augmentation), imprime el dispositivo `cuda → mps → cpu` y explica que MPS/CUDA no son deterministas bit a bit.
- G1-AC6 [E2E] Se imprime el tiempo de cada entrenamiento y el total. Con el caché presente el total es ≈ 15 min; si lo supera, el notebook lo declara con el número y se escala al usuario (PD-9), no se recorta en silencio.
- G1-AC7 [E2E] Tamaño del `.ipynb` guardado ≤ 6 MB (objetivo ≤ 4 MB), con todas las visualizaciones obligatorias presentes.
- G1-AC8 Comentarios del código en español; identificadores en inglés.

**Estructura y secciones 1 y 2**
- G1-AC9 Hay 7 encabezados de nivel 2 en orden: 1. Introducción, 2. EDA, 3. Preprocesamiento, 4. Modelo, 5. Entrenamiento, 6. Evaluación, 7. Análisis y conclusiones; cada sección abre con una celda markdown que dice qué se hace y por qué.
- G1-AC10 Introducción: problema, por qué este dataset (relevancia regional, pocos datos), origen (Hugging Face), 5 clases, licencia no especificada y que las imágenes no se redistribuyen, y la advertencia explícita del atajo del fondo con su plan de medición.
- G1-AC11 [E2E] EDA, conteos y problemas: tabla de conteos por clase y partición, ratio de desbalance, tabla de resoluciones originales por clase (en train), luminancia media del borde por clase en train (violín o boxplot) que muestra el atajo, y qué implica cada hallazgo. De test solo se usan etiquetas, conteos, hashes y tamaños (excepción acotada); ninguna estadística de píxeles.
- G1-AC12 [E2E] (visualización "ejemplos del dataset") Una rejilla de fotos con al menos 4 por clase, elegidas con semilla fija, con la clase en el título.

**Sección 3 — Preprocesamiento**
- G1-AC13 [E2E] Duplicados: hash del contenido original; cuántos hay entre particiones y dentro de cada una, cuántas imágenes se quitan de train, tamaños antes y después, INV-3 y la regla de PD-11. Declara que no se midieron casi-duplicados ni identidad de planta.
- G1-AC14 [E2E] (R03) Las particiones vienen dadas (no se re-dividen); tabla de conteos por clase; INV-4; el notebook dice que la estratificación se verificó pero no se hizo aquí.
- G1-AC15 [E2E] Mapeo de clases fijo e impreso; INV-1.
- G1-AC16 [E2E] (R02) Normalización de la CNN propia con media/std por canal solo de train (INV-5); la ResNet con constantes ImageNet, y la celda dice por qué son distintas.
- G1-AC17 [E2E] Augmentation según PD-1, solo en train (INV-6); una figura con una misma foto y varias versiones aumentadas, para verificar a ojo que no destruye la lesión.

**Sección 4 — Modelo**
- G1-AC18 [E2E] CNN propia con 4 bloques (16/32/64/128), batch norm, ReLU, kernel, pooling y cabeza según PD-3 y dropout según PD-2; INV-7.
- G1-AC19 [E2E] (visualización "resumen de la arquitectura") `print(model)`, tabla por capa con forma de salida y parámetros, y total que coincide con `sum(p.numel())`; sin librerías nuevas. Lo mismo, en resumen, para la ResNet18 con el conteo de parámetros congelados vs. entrenables.
- G1-AC20 [E2E] (R09) Una celda markdown dice explícitamente: pre-entrenado = pesos de ResNet18 de ImageNet (torchvision, entrenados por terceros, no por el autor) y todo el backbone congelado; implementado por el autor = la capa final, su entrenamiento, la extracción de features, el loop y la evaluación. La CNN propia se declara 100% desde cero (sin pesos pre-entrenados). INV-8.

**Sección 5 — Entrenamiento**
- G1-AC21 [E2E] Loop escrito a mano (`zero_grad`, forward, loss, `backward`, `step`); `model.train()` solo en train; val sin augmentation; `CrossEntropyLoss`, `SGD` con momentum y `weight_decay=0` explícito; batch size, momentum, épocas máximas y paciencia declarados.
- G1-AC22 [E2E] (R05) Early stopping por val loss, mejor checkpoint por corrida en `checkpoints/` (nombre con modelo, lr, semilla y augmentation), recargado al terminar; INV-10 e INV-11.
- G1-AC23 [E2E] (R04) Antes de la sección 6 los tensores de test solo se cargan/transforman y se leen etiquetas, conteos, hashes y tamaños (la excepción de la sección anterior); ninguna celda anterior los evalúa ni los usa para early stopping, selección o ajuste. Se comprueba buscando los nombres de test en las celdas previas. La celda de selección declara que la hipótesis del atajo nació de una medición en test hecha por el orquestador antes de escribir el notebook (no de una cifra del propio notebook), que ninguna elección de modelo, lr ni augmentation usó test y que el atajo se remide con train.
- G1-AC24 [E2E] Baselines (R06): clase mayoritaria (`DummyClassifier`) y regresión logística sobre features de color del borde (definición según PD-4), ajustadas solo con train y con el scaler de train; INV-12; accuracy y macro-F1 en validación en la misma tabla que los modelos.
- G1-AC25 [E2E] Búsqueda de lr: CNN con augmentation, lr 0.001/0.01/0.1, semilla 42. Tabla con lr, épocas corridas, mejor época, mejor val loss, val accuracy, val macro-F1, tiempo y marca de divergencia/no convergencia; lr elegido por val macro-F1 (desempate por val loss) e impreso con justificación numérica.
- G1-AC26 [E2E] (visualización "curvas de loss") Curvas train/val por época de las 3 corridas de lr y del modelo elegido con la mejor época marcada; ejes y título.
- G1-AC27 [E2E] Transfer learning: features de la ResNet calculadas una sola vez (sin augmentation), INV-9; capa final entrenada con la misma receta (SGD+momentum, val loss, checkpoint) con lr según PD-6; INV-8; curvas y fila en la tabla de validación. Declara que no usa augmentation y que esto la hace no equivalente a la CNN con augmentation.
- G1-AC28 [E2E] Experimento sin/con augmentation: misma arquitectura, mismo lr, mismas semillas (según PD-7). Tabla de val loss, val accuracy y val macro-F1 (promedio ± desviación) y brecha train/val de ambas variantes; la lectura dice "diferencia" solo si supera la desviación entre semillas y si no, "indistinguible", con los números.
- G1-AC29 [E2E] Estabilidad: la configuración final repetida con semillas 42/43/44, promedio ± desviación en validación; el modelo reportado es, a priori y sea cual sea el resultado en validación, la CNN **con augmentation** de semilla 42 (es el modelo principal del ADR; la variante sin augmentation y la ResNet se reportan como comparación, no lo reemplazan), fijado y declarado antes de cualquier evaluación en test; ninguna elección entre semillas usa test.

**Sección 6 — Evaluación**
- G1-AC30 [E2E] Una sola evaluación en test de los modelos ya fijados (CNN con augmentation s42, CNN sin augmentation s42, ResNet18, mayoritaria, borde): accuracy, precision, recall y F1 macro, tabla por clase (precision, recall, F1, soporte) y curva de aprendizaje del modelo elegido junto a las métricas finales. Las semillas 43/44 se evalúan en test solo para la desviación, nunca para elegir.
- G1-AC31 [E2E] (visualización "matriz de confusión") Matriz de test del modelo reportado y de la ResNet, en conteos y normalizada por fila, con nombres de clase; INV-13.
- G1-AC32 [E2E] Incertidumbre (PD-12): intervalo para accuracy y macro-F1 de cada modelo, intervalo para el recall de Red Spider Mite (26 imágenes) y de la diferencia CNN − ResNet sobre las mismas imágenes; la tabla comparativa los muestra y la lectura no declara ganador si el intervalo de la diferencia incluye 0. Aclara qué cubre (ruido de muestreo de test) y qué no (varianza de entrenamiento, correlación entre fotos de la misma hoja).
- G1-AC33 [E2E] (visualización "predicciones correctas e incorrectas") Dos rejillas de fotos de test del modelo reportado (≥ 10 aciertos, ≥ 10 fallos), título con real / predicho / confianza; una es toda acertada y la otra toda errónea (assert); criterio de selección explicado (PD-22, no se escogen a mano); INV-13.
- G1-AC34 [E2E] Demostración del atajo (RF-11): (a) accuracy y macro-F1 del baseline de borde en val y test frente a la mayoritaria y a la CNN; (b) Grad-CAM según PD-5 sobre el último bloque, con imágenes de varias clases y la cuantificación elegida; (c) una celda de lectura que dice qué prueba y qué no: un borde que predice bien muestra que el fondo basta para clasificar, no que la CNN lo use; un Grad-CAM en la hoja no descarta el atajo; un Grad-CAM en el fondo apoya la sospecha sin probarla. No se afirma que la CNN "reconoce enfermedades" sin esta cautela.
- G1-AC35 [E2E] Si PD-8 = sí: accuracy de la CNN en test separada por fondo claro / campo dentro de Healthy y Rust, con el umbral fijado en train y los soportes impresos; lectura prudente por los soportes pequeños.
- G1-AC36 [E2E] Análisis de errores: pares de clases más confundidos desde la matriz, recall de Red Spider Mite, errores de mayor confianza, y cada hipótesis apoyada en el EDA o en las rejillas.

**Sección 7 — Análisis y conclusiones**
- G1-AC37 Escrita tras ejecutar; cada cifra citada en markdown coincide con las salidas (el revisor coteja todas) y ninguna se cita antes de calcularse sin remitir a su sección. Cubre: CNN propia vs. ResNet con intervalos; sin vs. con augmentation con desviación entre semillas; baselines (incluido el de borde) con lectura honesta del atajo; sobreajuste (brecha train/val).
- G1-AC38 Limitaciones, al menos: el atajo del fondo y de la resolución (medido, no neutralizado), un solo experimento de arquitectura, lr elegido con la corrida con augmentation y reutilizado sin augmentation, ResNet sin augmentation, soportes pequeños en test, fotos correlacionadas e identidad de planta/casi-duplicados no medidos, no determinismo de MPS, licencia no especificada. Al menos 3 mejoras posibles sin implementarlas (p. ej. fotos con fondo controlado, fine-tuning, evaluar por sesión/planta).

**Transversales**
- G1-AC39 (R08) Cada decisión D-1…D-20 tiene su celda markdown en español con **Decisión**, **Por qué** y **Alternativa**: D-1 dataset y tarea; D-2 resolución 224 y redimensionado completo; D-3 caché; D-4 duplicados por hash; D-5 particiones dadas; D-6 desbalance; D-7 normalización (propia vs. ImageNet); D-8 arquitectura (bloques, kernel, pooling, cabeza); D-9 batch norm; D-10 dropout; D-11 augmentation; D-12 loss y métricas; D-13 SGD+momentum y grid de lr; D-14 batch, épocas, paciencia, early stopping y checkpoint; D-15 semillas y diseño sin/con augmentation; D-16 transfer learning (R09); D-17 baselines; D-18 atajo (borde, Grad-CAM, subgrupos); D-19 incertidumbre; D-20 dispositivo, semillas y presupuesto de tiempo.
- G1-AC40 Cada concepto tiene 1–2 frases en lenguaje llano donde se usa: convolución y filtro, pooling, batch norm, global average pooling (si aplica), data augmentation, transfer learning y congelar capas, features, Grad-CAM, hash, early stopping y checkpoint, sobreajuste, macro-F1 y recall, matriz de confusión, intervalo de confianza/bootstrap, atajo del fondo (shortcut).
- G1-AC41 Todas las figuras tienen título y ejes rotulados (las rejillas de fotos, título por foto); las tablas son legibles en GitHub.
- G1-AC42 Cada punto de "requieren decisión del usuario" aparece con el valor que eligió el usuario, no uno del implementador.
- G1-AC43 Transparencia: el notebook declara explícitamente que la existencia del baseline de borde y del Grad-CAM se debe a una medición de test previa (orquestador), y que cualquier otra decisión o experimento nacido de cifras de test se declara; si no hay otra, lo dice.

- Riesgo: — (no toca auth, permisos, secretos, IAM ni migraciones; las descargas son GET públicos). Riesgos técnicos más abajo.

## Puntos de decisión resueltos (2026-11-30)
Estos valores sustituyen a las recomendaciones de la sección A de abajo. Detalle y porqué en `docs/decisions/2026-11-30-cnn-diseno.md`. Los valores de la sección B se implementan tal como están, cada uno explicado en el notebook.

| Punto | Resolución | Decidió |
|---|---|---|
| PD-1 Augmentation | (a) Volteo horizontal y vertical, rotación ±15°, zoom/recorte aleatorio con escala 0.8–1.0, brillo y contraste ±0.2; sin cambio de tono ni saturación | usuario |
| PD-2 Dropout | (b) p = 0.3 antes de la capa final, igual en las variantes sin y con augmentation | usuario |
| PD-3 Forma de la CNN | Kernel 3×3 con padding 1, una convolución + BN + ReLU por bloque, max pooling 2×2, global average pooling → `Linear(128, 5)` | orquestador |
| PD-4 Borde | (a) Marco de 16 px sobre 224×224; features = media y desviación de R, G y B (6 números) | orquestador |
| PD-5 Grad-CAM | (c) Imágenes de test al azar con semilla, 2–3 por clase, con el modelo ya fijado; clase predicha; (ii) fracción de la masa del mapa en el anillo exterior comparada con su área | orquestador |
| PD-6 ResNet18 | Grilla de lr 0.001 / 0.01 / 0.1 por val macro-F1 y semillas 42, 43, 44 | orquestador |
| PD-7 Semillas | (a) 3 semillas (42, 43, 44) en ambas variantes de la CNN propia: 8 entrenamientos de CNN | usuario |
| PD-8 Fondo dentro de Healthy y Rust | (a) Sí: umbral de luminancia del borde fijado con train; accuracy por subgrupo en test, con lectura prudente | orquestador |
| PD-9 Si no cabe en ~15 min | Orden de sacrificio: (a) bajar `max_epochs` y paciencia → (b) una sola semilla en la variante sin augmentation → (e) aceptar más de 15 min. La resolución no se cambia. Lo que se recorte se declara en el notebook y se reporta al orquestador | orquestador |
| PD-10 Baseline de tamaño | (a) Sí: regresión logística con ancho, alto y relación de aspecto originales | orquestador |

Preguntas abiertas resueltas: Q-1 el README se actualiza al final con los tres notebooks; Q-2 ADR registrado; Q-3 se aceptan miniaturas reducidas (≤ 224 px) citando la fuente y declarando que la ficha indica uso académico/educativo sin licencia formal; Q-4 la regla de duplicados de PD-11 es aceptable.

## Puntos de decisión abiertos

### A. Requieren decisión del usuario

**PD-1 Data augmentation: qué transformaciones y con qué intensidad**
- Concepto: se muestran a la red versiones ligeramente alteradas de cada foto de train (volteada, girada, acercada, con otro brillo) para que vea "más" datos distintos y se aprenda menos las fotos de memoria. Solo se aplica a train.
- Alternativas: (a) volteo horizontal y vertical + rotación ±15° + zoom/recorte aleatorio (escala 0.8–1.0) + brillo y contraste ±0.2; (b) solo volteos y rotación (geométrico); (c) (a) más cambios de color fuertes (saturación, matiz); (d) más intensidad en general (rotación ±30°, zoom 0.6–1.0).
- Recomendación: (a), sin cambio de matiz (el color de la lesión es parte de la señal: Rust es anaranjado). Aviso: el color y el recorte también afectan al atajo del fondo (brillo del fondo, qué parte de la foto queda); el notebook lo dice, pero el atajo no se neutraliza.

**PD-2 Dropout en la CNN propia**
- Concepto: durante el entrenamiento se "apagan" al azar neuronas de una capa con probabilidad p; en una CNN pequeña con pocos datos se usa casi siempre justo antes de la capa final.
- Alternativas: (a) sin dropout (la regularización la ponen batch norm y augmentation); (b) p = 0.3 antes de la capa final, igual en ambas variantes (sin/con augmentation); (c) p = 0.5; (d) dropout espacial en los bloques convolucionales.
- Recomendación: (b), igual en las dos variantes para que la comparación sin/con augmentation aísle el efecto del augmentation (p = 0.3 como en el MLP). Con (a) se ve mejor el efecto del augmentation, pero es más probable que sobreajuste.

**PD-3 Kernel, pooling y cabeza de la CNN propia**
- Concepto: el kernel es la "ventanita" que recorre la imagen buscando patrones; el pooling reduce la imagen a la mitad conservando lo más fuerte; la cabeza convierte el último mapa de características en 5 puntajes, y puede promediar cada mapa (global average pooling) o aplanarlo todo y usar una capa densa.
- Alternativas: kernel 3×3 con 1 o 2 convoluciones por bloque (o 5×5); max pooling 2×2 tras cada bloque (o average pooling o stride 2); cabeza (a) global average pooling → `Linear(128, 5)` o (b) aplanar `14×14×128` → densa (≈ 25 mil entradas, muchos parámetros).
- Recomendación: kernel 3×3 con padding 1, **una** convolución por bloque + BN + ReLU, max pooling 2×2 y cabeza (a). Pocos parámetros (~100 mil), menos sobreajuste con 1.5 mil fotos y encaja directo con Grad-CAM en un mapa de 14×14. Con (b) hay ~25 mil entradas × 5 = 125 mil pesos solo en la salida.

**PD-4 Cómo se define "el borde" para el baseline, y qué features usa**
- Concepto: el baseline debe ver solo el marco de la foto, sin la hoja, para medir cuánto del acierto se explica por el fondo. Pero una hoja que ocupa toda la foto también toca el borde, así que el borde no es "fondo puro".
- Alternativas: (a) marco de 16 px (7% del lado) sobre la imagen de 224×224, features = media y desviación de R, G y B (6 números); (b) lo mismo, por cada uno de los 4 lados (24 números); (c) solo 4 parches de esquina de 32×32; (d) marco más ancho (32 px).
- Recomendación: (a), con la comprobación INV-12 y el área del marco impresa (un marco de 16 px sobre 224×224 cubre ≈ 26.5% de la imagen, no 7%: el notebook lo calcula y lo dice). Es simple, tiene pocas features y la regresión logística no sobreajusta.

**PD-5 Grad-CAM: sobre qué imágenes, con qué clase y cómo cuantificar**
- Concepto: Grad-CAM pinta qué zonas del último mapa de características empujaron la decisión hacia una clase; es una pista, no una prueba de qué usa la red. Mapa de 14×14, estirado sobre la foto.
- Alternativas: imágenes (a) de test, las mismas rejillas de aciertos y fallos del modelo ya fijado; (b) de validación; (c) al azar con semilla, 2–3 por clase. Clase objetivo: la predicha o la verdadera. Cuantificación: (i) solo mirar; (ii) calcular, por imagen, la fracción de la masa del mapa que cae en el anillo exterior de celdas (con 14×14 son 52 de 196 celdas = 26.5% de área; el notebook calcula el área del anillo) y compararla entre clases y con 26.5%.
- Recomendación: (c) con semilla sobre test del modelo ya fijado (no cuenta como ajuste: no se usa para decidir nada; INV-14), clase predicha, y (ii) además de mirar: evita escoger a ojo las imágenes que "se ven bien". Aviso: el anillo exterior es una aproximación del fondo, no una segmentación de la hoja.

**PD-6 ResNet18: learning rate, semillas y entrenamiento de la capa final**
- Concepto: al estar congelada, solo se entrena una capa lineal sobre 512 números por foto; es muy rápido y el único azar es el arranque de esa capa.
- Alternativas: lr (a) misma grilla 0.001/0.01/0.1 elegida por val macro-F1, (b) un solo lr fijo; semillas (a) 3 semillas (42/43/44) con promedio ± desviación, (b) solo 42.
- Recomendación: grilla (a) y 3 semillas (a): cuesta segundos y hace comparable la ResNet con la CNN (que también reporta 3 semillas). Modelo reportado = semilla 42.

**PD-7 Semillas del experimento sin augmentation**
- Concepto: comparar sin/con augmentation con 3 semillas de un lado y 1 del otro mezcla el efecto con el ruido del arranque.
- Alternativas: (a) 3 semillas en ambas variantes (8 entrenamientos de CNN en total: 3 de lr, 1 sin aug, 2+2 de semillas); (b) 3 con augmentation y 1 sin (6 entrenamientos), con la comparación declarada como limitada.
- Recomendación: (a) si el tiempo cabe (G1-AC6); si no, (b) antes que recortar épocas, explicando la limitación.

**PD-8 Análisis por tipo de fondo dentro de Healthy y Rust**
- Concepto: Healthy tiene ≈ 35% de fotos con fondo claro y Rust ≈ 55%; ahí fondo y clase no coinciden del todo. Si la CNN acierta igual sobre ambos fondos, es indicio (no prueba) de que mira la hoja.
- Alternativas: (a) sí: clasificar cada foto como "fondo claro" o "campo" con la luminancia del borde y un umbral fijado en train, y reportar accuracy por subgrupo en test; (b) no.
- Recomendación: (a), es la prueba más informativa del atajo y no entrena nada nuevo. Aviso: subgrupos de decenas de fotos; la lectura es prudente.

**PD-9 Qué recortar si no cabe en ~15 min**
- Concepto: el tiempo lo fijan épocas × entrenamientos × tamaño de imagen; hay que decidir de antemano qué ceder primero.
- Alternativas (en orden de sacrificio): (a) bajar `max_epochs` y paciencia; (b) pasar a PD-7 (b); (c) bajar la grilla de lr a 2 valores; (d) bajar la resolución (p. ej. 160 px: cambia el caché y el Grad-CAM); (e) aceptar más de 15 min.
- Recomendación: (a) → (b) → (e); la resolución es lo último porque ya está decidida en 224 y cambia todo el caché.

**PD-10 Baseline extra con solo el tamaño original de la imagen**
- Concepto: como la resolución de origen también se correlaciona con la clase, una regresión logística con solo (ancho, alto) mide cuánto se puede acertar sin ver la hoja ni el fondo.
- Alternativas: (a) sí, una celda con ancho, alto y relación de aspecto; (b) solo la tabla de resoluciones por clase del EDA.
- Recomendación: (a). Cuesta una celda y muestra el segundo atajo con un número.

### B. Valores por defecto que basta con explicar
Se implementan así salvo que el usuario diga otra cosa; cada uno lleva su celda **Decisión / Por qué / Alternativa** y su explicación llana.

| ID | Valor por defecto | Alternativas | Concepto en lenguaje llano |
|---|---|---|---|
| PD-11 | Hash SHA-256 de los bytes originales. Se quitan de train las imágenes cuyo hash está en val o test; las repetidas entre val y test se quitan de val; las repetidas dentro de una partición se dejan y se reportan (1 en test); hash con dos etiquetas se quita de todas | hash de los píxeles redimensionados; quitar también repeticiones internas; quitar de test | Mismo contenido en train y test es hacer trampa sin querer; repeticiones internas no filtran información entre particiones. Extiende mínimamente la regla del orquestador |
| PD-12 | Bootstrap de test con 1,000 remuestreos (semilla fija), intervalo de percentiles 95% para accuracy, macro-F1, recall de Red Spider Mite y diferencia CNN − ResNet (remuestreo pareado); solo numpy | Wilson para recall; más remuestreos; solo desviación entre semillas | Se "reescribe" el test muchas veces con reemplazo para ver cuánto cambia la métrica solo por qué fotos tocaron |
| PD-13 | Batch size 32 | 16, 64 | Cuántas fotos se miran antes de corregir los pesos |
| PD-14 | Momentum 0.9 sin Nesterov | 0, 0.99 | Inercia: sigue en la dirección que llevaba |
| PD-15 | `max_epochs` 40, paciencia 7 (mejora mínima 0) | 20/5, 100/15 | Tope de pasadas y cuántas se espera sin mejorar antes de volver al mejor checkpoint; sujeto a PD-9 |
| PD-16 | Inicialización por defecto de PyTorch, sin scheduler, `weight_decay=0` | Kaiming explícito, cosine | Con qué números arranca la red; lr constante evita otro hiperparámetro |
| PD-17 | Redimensionado con `PIL` bilineal (con antialias de reducción), sin recorte; caché `.npz` en `data/` con la resolución en el nombre | bicúbico/Lanczos; formato `.npy` | Cómo se interpolan los píxeles al achicar; solo cambia detalles finos |
| PD-18 | Lr elegido por val macro-F1 (desempate por val loss); el early stopping de cada corrida usa val loss | solo val loss | Mismo criterio que el MLP: el loss para parar, la métrica por clase para comparar |
| PD-19 | Test se evalúa para el modelo de semilla 42 de cada configuración y, solo como estabilidad, semillas 43 y 44; nunca se elige con test | solo semilla 42 | Las otras dos semillas dicen cuánto varía el resultado, no cuál modelo es mejor |
| PD-20 | Features de la ResNet: salida del `avgpool` (512 números), backbone en `eval()` (BN con estadísticas de ImageNet), pesos `IMAGENET1K_V1`, capa final `Linear(512, 5)` | otras capas; reentrenar BN | La ResNet convierte cada foto en 512 números fijos; la capa final aprende a leerlos |
| PD-21 | Grad-CAM sobre la salida del bloque 4 completo (la que entra a la cabeza, después de su pooling: 14×14 con 4 poolings sobre 224×224), ReLU sobre el mapa, escala a [0,1], superposición con alfa 0.4 | otra capa; sin ReLU | El mapa resalta zonas que apoyan la clase; la ReLU descarta las que la contradicen |
| PD-22 | Rejillas de aciertos: 10 al azar (semilla); de fallos: 10 de mayor confianza | al azar en ambas; los de menor confianza | Los fallos "muy seguros" dicen más de qué confunde el modelo |
| PD-23 | Matriz de confusión en conteos y normalizada por fila | solo una | Conteos muestran volumen; la normalizada, el recall por clase |
| PD-24 | No se reentrena con train+val; se evalúa el checkpoint elegido | reentrenar con train+val | Reentrenar usa más datos pero ya no habría checkpoint validado |
| PD-25 | Los datos se mantienen como `uint8` en memoria y se convierten a `float32` por lote; el augmentation corre por lote en el dispositivo con generador sembrado y parámetros por imagen (una transformación de torchvision sobre un tensor por lotes usaría los mismos parámetros para todo el lote); sin `DataLoader` | `DataLoader` con workers | Evita guardar 1.3 GB en `float32` y copias; el barajado sigue sembrado |
| PD-26 | EDA solo con train (y val si hace falta); de test antes de la sección 6 solo lo permitido por la excepción acotada (etiquetas, conteos, hashes, tamaños) | EDA con todo | Mirar descriptivos no entrena, pero respeta R04 |

## Riesgos
- **Tiempo de ejecución** (alto): 6 a 8 entrenamientos de CNN a 224×224 más extracción de features más bootstrap y Grad-CAM; no medido. El presupuesto de ~15 min puede no caber con 8 entrenamientos; se mide y se escala (PD-9, G1-AC6).
- **Memoria**: no cargar el parquet entero (1.7 GB de bytes); procesar por lotes de filas. Los datos en `uint8` (~330 MB) y por lote a `float32`.
- **No determinismo en MPS/CUDA**: pequeñas diferencias entre ejecuciones; los asserts de igualdad (INV-11) llevan tolerancia. Se declara.
- **Descarga de 1.7 GB** y de los pesos de ResNet18 (~45 MB): puede fallar o cambiar el snapshot de la URL; mensaje claro y se explica en vez de forzar conteos. El parquet queda en `data/` (ignorado); el usuario puede borrarlo después de crear el caché.
- **Tamaño del `.ipynb`**: las rejillas de fotos embebidas inflan el archivo (el MLP pesa 1.8 MB). Tope 6 MB (objetivo 4): miniaturas ≤ 224 px, ≤ 100 dpi, una figura por rejilla; si se excede, se reduce la cantidad o resolución de las miniaturas, no se quitan visualizaciones obligatorias.
- **El atajo del fondo hace engañoso el accuracy**: un accuracy alto de la CNN es compatible con no haber aprendido enfermedades. La lectura honesta es un criterio (G1-AC34), no un detalle.
- **Soportes pequeños** (26 en Red Spider Mite): métricas por clase ruidosas; los intervalos (PD-12) cuantifican solo el muestreo de test.
- **Fuga residual no medible**: casi-duplicados y fotos de la misma hoja entre particiones; solo se declara.
- **Comparación sesgada a favor de la CNN o de la ResNet**: la CNN usa augmentation y lr buscado; la ResNet no usa augmentation; la CNN sin augmentation usa un lr elegido con la corrida con augmentation. Cada diferencia se declara.
- **lr extremos con SGD**: 0.1 puede divergir y 0.001 no converger en `max_epochs`; se reporta, no se esconde.
- **Uso de test para escoger qué mostrar** (Grad-CAM, rejillas): las imágenes se eligen con test después de congelar el modelo; no cuenta como ajuste (INV-14), pero se dice.
- **Licencia no especificada**: las imágenes se muestran en rejillas de miniaturas dentro del notebook versionado; eso es redistribución parcial. Ver Q-3.

## Preguntas abiertas
- **Q-1** ¿Se actualiza `README.md` (descripción del CNN, resultados, licencia no especificada) en este PR? Recomendación: dejarlo para el final, con los tres notebooks.
- **Q-2** Registrar un ADR `docs/decisions/2026-11-29-cnn-diseno.md` con las decisiones del orquestador (resolución, caché, duplicados, BN, lr, semillas, Grad-CAM, baselines, presupuesto) y las que el usuario resuelva (PD-1 a PD-10) antes de implementar, como en el MLP.
- **Q-3** El notebook versionado incrusta miniaturas del dataset (ejemplos, aciertos/fallos, Grad-CAM). Con licencia no especificada y la decisión "las imágenes no se redistribuyen", ¿se acepta mostrarlas a tamaño reducido en el notebook (lo exige el enunciado: "ejemplos del dataset")? Recomendación: sí, miniaturas pequeñas con cita de la fuente, y no se versionan los archivos de imagen.
- **Q-4** Confirmar que la regla de duplicados de PD-11 (que amplía la del orquestador a val∩test e internos) es aceptable.
