# 01-MLP: clasificar el género musical de una canción con un MLP en PyTorch

> Clasificación: cambio **grande en volumen pero de un solo módulo** (un notebook, sin contratos de API, sin auth, sin migraciones). Un solo grupo (G1), complejidad media, sin `⚠ parada`.

## Contexto
El enunciado de DS405 exige un MLP sobre datos tabulares con las 6 visualizaciones obligatorias y la estructura de 7 secciones. Se resuelve con `maharshipandya/spotify-tracks-dataset` (decisión de usuario, `docs/decisions/2026-11-27-mlp-genero-spotify.md`): clasificar 10 géneros a partir de features de audio. El usuario toma las decisiones de diseño y quiere aprender los conceptos, por lo que el notebook debe explicar cada decisión (R08) y este documento deja sin resolver lo que aún tiene alternativas reales. Las demás decisiones previas de `docs/decisions/` (CNN, RNN, framework, entorno, flujo) no fijan convenciones que afecten a este notebook más allá de PyTorch, `uv` + `requirements.txt` y el flujo con `nbconvert`.

## Alcance / Fuera de alcance
**Entra**
- Un único archivo `01_MLP.ipynb` en la raíz, ejecutable de arriba abajo desde kernel limpio y versionado con salidas.
- Descarga del parquet a `data/`, EDA, limpieza de duplicados, features, división 70/15/15, normalización, 3 MLP, entrenamiento con SGD+momentum, dropout y early stopping, baselines, evaluación en test, análisis de errores y conclusiones.
- Asserts dentro del notebook para los invariantes de la sección "Reglas de negocio".

**No entra**
- Los notebooks `02_CNN` y `03_RNN`, y el extra (+15).
- Actualizar `README.md` (ver Pregunta abierta Q-1).
- Suite de pruebas aparte, CI, deploy.
- Nuevas dependencias en `requirements.txt` (p. ej. `torchinfo`, `tensorboard`, `wandb`).
- Weight decay, batch normalization, pesos pre-entrenados (R09 no aplica; el notebook lo declara).
- Reabrir decisiones ya tomadas (ver sección siguiente).

## Decisiones ya tomadas (no se reabren; deben quedar explicadas en el notebook)
Del usuario: dataset y URL; 10 géneros (salsa, reggaeton, tango, classical, heavy-metal, hip-hop, jazz, techno, country, k-pop); 3 tamaños de MLP con ReLU (32 / 128→64 / 512→256→128) y elegir el mejor en validación; dropout + early stopping con mejor checkpoint por validación; sin weight decay ni batch norm; SGD con momentum; PyTorch; entorno `uv` + `requirements.txt`.

Del orquestador (ya explicadas al usuario): eliminar canciones presentes en más de uno de los 10 géneros (por `track_id` y por `track_name`+`artists`) y dejar una fila por canción, esperado 7,813 canciones (467 jazz a 986 por género); features solo de audio (10 continuas + `key`/`time_signature` one-hot + `mode`/`explicit` binarias), excluidas `artists`, `album_name`, `track_name` (solo para ejemplos) y `popularity`; 70/15/15 estratificado con semilla fija, test usado una sola vez; normalización con estadísticas de train; cross-entropy; macro-F1 + accuracy; lr en {0.001, 0.01, 0.1} elegido por validación; baselines clase mayoritaria y regresión logística de sklearn; resumen con `print(model)` + conteo de parámetros, sin librerías nuevas; `data/` y `checkpoints/` ignorados por git; tablas de canciones reales para aciertos y fallos.

Del proyecto (`CLAUDE.md`/`REVIEW.md`): dispositivo `cuda → mps → cpu`; semillas fijas de `random`, `numpy` y `torch`; guardar el mejor checkpoint según validación.

Interpretación explícita de la regla de duplicados (confirmar solo si el total no da 7,813): una canción que aparece en 2 o más de los 10 géneros se elimina por completo (su etiqueta es ambigua); una canción repetida dentro del mismo género se conserva una vez.

## Requisitos funcionales
- **RF-1** Descargar el parquet público a `data/` sin credenciales, sin volver a descargarlo si ya existe, y validar forma (114,000 × 21).
- **RF-2** Filtrar a los 10 géneros y hacer EDA (estadísticas, visualizaciones y problemas: duplicados, nulos, desbalance, escalas).
- **RF-3** Limpiar duplicados según la regla de arriba y manejar los nulos de forma documentada.
- **RF-4** Construir la matriz de features indicada y las etiquetas (10 clases con mapeo fijo), conservando aparte `track_name`/`artists` para mostrar ejemplos.
- **RF-5** Dividir 70/15/15 estratificado con semilla, sin canciones compartidas entre particiones.
- **RF-6** Normalizar las columnas continuas y codificar categóricas usando solo estadísticas/categorías de train.
- **RF-7** Definir y resumir los 3 MLP (ReLU, dropout, salida de 10 logits).
- **RF-8** Entrenar con loop manual, cross-entropy, SGD+momentum, early stopping y guardado del mejor checkpoint por corrida en `checkpoints/`.
- **RF-9** Comparar los 3 tamaños con los 3 learning rates (diseño exacto sujeto a PD-3), elegir la mejor configuración solo con validación.
- **RF-10** Entrenar los baselines (clase mayoritaria y regresión logística) con los mismos datos y compararlos con el MLP.
- **RF-11** Evaluar el modelo elegido en test una sola vez: métricas, matriz de confusión, tablas de predicciones correctas e incorrectas.
- **RF-12** Analizar errores y concluir (interpretación, limitaciones, mejoras posibles).

## Requisitos no funcionales relevantes
- Reproducibilidad: semillas fijas, dispositivo `cuda → mps → cpu`, ejecución completa con `nbconvert` sin intervención.
- Legibilidad en GitHub: salidas compactas (sin una línea por época en las corridas de la rejilla; resumen por corrida), figuras con título y ejes. El `.ipynb` debería pesar menos de 5 MB (límite orientativo).
- Se imprime el tiempo de cada corrida y el total, para detectar si el notebook se vuelve incómodo de ejecutar.
- Idioma: markdown y comentarios en español; identificadores en inglés.
- Compatibilidad con Colab: solo librerías ya presentes en `requirements.txt`.

## Reglas de negocio y casos borde
Invariantes que el notebook comprueba con `assert` (se pidieron asserts en el notebook en lugar de una suite aparte; cumplen el rol de pruebas de propiedades). La excepción es INV-13, que se comprueba por lectura.

| ID | Invariante | Se comprueba en |
|---|---|---|
| INV-1 | Tras la limpieza, `track_id` es único y (`track_name`,`artists`) es único; cada canción tiene un solo género | G1-AC14 |
| INV-2 | Solo existen los 10 géneros pedidos y cada partición (train, val, test) contiene las 10 clases | G1-AC17 |
| INV-3 | Train, val y test son disjuntos por `track_id` y por (`track_name`,`artists`); los tamaños suman el total | G1-AC17 |
| INV-4 | La proporción de cada clase en cada partición difiere de la global en ≤ 1 punto porcentual (estratificación) y los tamaños son ≈ 70/15/15 | G1-AC17 |
| INV-5 | Media y desviación del scaler = las calculadas solo con las filas de train; train estandarizado tiene media ≈ 0 y std ≈ 1; no hay NaN ni inf en ninguna partición | G1-AC18 |
| INV-6 | Las categorías one-hot (`key`, `time_signature`) se definen sin mirar val/test (ver PD-25); las 3 particiones tienen el mismo número de columnas, igual a `input_dim` del modelo | G1-AC18, AC20 |
| INV-7 | Las columnas excluidas (`artists`, `album_name`, `track_name`, `popularity`, `track_id`, índice `Unnamed: 0`, `track_genre`) no están en la matriz de features | G1-AC16 |
| INV-8 | Cada modelo tiene las capas ocultas pedidas, salida de 10 logits, y `sum(p.numel())` coincide con el conteo impreso | G1-AC20, AC21 |
| INV-9 | La evaluación se hace con dropout apagado y sin gradientes: `assert not model.training` dentro de la función de evaluación | G1-AC22 |
| INV-10 | Por corrida: `best_epoch <= epochs_run <= max_epochs`; si hubo parada temprana, `epochs_run == best_epoch + patience`; la métrica del checkpoint recargado coincide con la registrada en `best_epoch` (tolerancia pequeña documentada, por MPS) | G1-AC24 |
| INV-11 | Las probabilidades softmax suman 1 y la confianza está en [0.1, 1] | G1-AC32 |
| INV-12 | La matriz de confusión suma el tamaño de test y la suma de cada fila es el soporte de esa clase | G1-AC31 |
| INV-13 | (por lectura) Test no se usa antes de la sección 6; ver R04 | G1-AC28 |

Casos borde:
- **Nulos**: el dataset trae 3 nulos; no se verificó en qué columnas ni si caen en los 10 géneros. El notebook debe mostrar dónde están (G1-AC10) y aplicar el tratamiento por defecto PD-23. La clave `track_name`+`artists` no debe fallar ni colisionar por NaN.
- **Categorías no vistas** en val/test para one-hot y **valores anómalos** (p. ej. `time_signature` 0, `tempo` 0): ver PD-24 y PD-25.
- **Desviación estándar 0** en una columna de train: evitar división por cero.
- **Desbalance** 467–986 por género: ver PD-1. Por eso la métrica principal es macro-F1.
- **Soportes pequeños en test** (jazz ≈ 70 canciones): las métricas por clase son ruidosas; se dice en el análisis.
- **Divergencia (loss NaN) con lr 0.1** o **no convergencia con lr 0.001** dentro de `max_epochs`: no se oculta; se marca en la tabla y se discute (el enunciado: "si no converge, documenta").
- **Snapshot del dataset**: la URL apunta a `refs/convert/parquet`; si el total ≠ 7,813, el notebook lo explica en lugar de forzar el valor.

## Flujos del mapa de features que toca
No existe `docs/feature-map.md` en el repo; no aplica. La verificación equivalente al E2E es `nbconvert --execute` (ADR `2026-11-27-flujo-adaptado-notebooks.md`); los criterios `[E2E]` se comprueban tras esa ejecución.

## Archivos afectados
- Crea: `01_MLP.ipynb` (raíz).
- Genera en ejecución, ignorados por git: `data/*.parquet`, `checkpoints/*.pt`.
- No cambia: `requirements.txt`, `.gitignore`, `README.md`, `CLAUDE.md`, `REVIEW.md`.
- Docs: este spec; pendiente registrar un ADR con las decisiones de diseño ya tomadas y las que se resuelvan de la lista de abajo (ver Q-2).

## Precondiciones del grupo
Antes de implementar G1, el usuario resuelve los puntos "requieren decisión del usuario" (PD-1 a PD-6) y los valores se registran en `docs/decisions/`. G1 no escribe valores por defecto para ellos.

## Grupos de tareas

### G1 — Notebook `01_MLP.ipynb` completo
Un solo grupo: es un único archivo y un solo flujo de datos, y las secciones dependen unas de otras. Dividirlo no aporta revisión independiente. Complejidad: media. El implementador puede hacer varios commits internos; el revisor lee el rango completo del grupo.

- Tareas: construir el notebook en las 7 secciones; escribir los asserts de los invariantes; ejecutarlo desde kernel limpio con `nbconvert --inplace` y dejar las salidas guardadas.
- Archivos: `01_MLP.ipynb`.
- Convención de etiquetas: `[E2E]` = se comprueba ejecutando `uv run jupyter nbconvert --to notebook --execute --inplace 01_MLP.ipynb` y leyendo el resultado; sin etiqueta = se comprueba leyendo el notebook o el diff.

**Reproducibilidad y entrega**
- G1-AC1 [E2E] La ejecución completa desde kernel limpio termina con código 0, sin editar celdas entre ejecuciones.
- G1-AC2 [E2E] (R01) El notebook guardado tiene 0 celdas con salida de tipo `error`, los `execution_count` de las celdas de código son consecutivos 1..N y toda celda que imprime o grafica tiene su salida guardada.
- G1-AC3 (R07) Descarga desde la URL pública del parquet, sin credenciales ni tokens; crea `data/` si no existe; no descarga de nuevo si el archivo ya está; si falla, da un mensaje claro; afirma forma (114000, 21). `git ls-files` no lista nada de `data/`, `checkpoints/` ni `.pt`.
- G1-AC4 El diff del grupo solo agrega `01_MLP.ipynb`; `requirements.txt` no cambia y todo `import` es stdlib o está en `requirements.txt`.
- G1-AC5 [E2E] (R05) Una celda temprana fija semillas de `random`, `numpy` y `torch` (y el generador del DataLoader), imprime el valor y el dispositivo elegido en orden `cuda → mps → cpu`; una celda markdown explica ambos y avisa que MPS/CUDA pueden no ser deterministas bit a bit.
- G1-AC6 El notebook declara que no usa pesos pre-entrenados (R09 no aplica).
- G1-AC7 Comentarios del código en español; identificadores en inglés.

**Sección 1 — Introducción**
- G1-AC8 La sección 1 existe y se abre con el problema, por qué este dataset (originalidad y relevancia), de dónde viene (114,000 filas, 114 géneros, Hugging Face), cuáles son los 10 géneros y por qué no los 114 (ver ADR `mlp-genero-spotify`).

**Estructura (las 7 secciones)**
- G1-AC9 Hay 7 encabezados de nivel 2, en este orden: 1. Introducción, 2. EDA, 3. Preprocesamiento, 4. Modelo, 5. Entrenamiento, 6. Evaluación, 7. Análisis y conclusiones. Cada sección abre con una celda markdown que explica qué se hace y por qué.

**Sección 2 — EDA**
- G1-AC10 [E2E] Muestra forma, tipos, nulos por columna (indicando en qué filas/columnas están los 3 nulos y si caen en los 10 géneros), `describe()` de las features, y el conteo por género tras filtrar a los 10.
- G1-AC11 [E2E] Incluye al menos: barras de distribución de clases, histogramas de las 10 features continuas, una comparación por género de las features (boxplots, violines o mapa de calor de medias) y una matriz de correlación.
- G1-AC12 [E2E] (visualización obligatoria "ejemplos del dataset") Tabla con canciones reales (`track_name`, `artists`, `track_genre` y features de audio), al menos 2 por género, con semilla fija.
- G1-AC13 [E2E] Mide y comenta los problemas: canciones en más de un género (por `track_id` y por nombre+artista), duplicados dentro de un género, nulos, ratio de desbalance máx/mín, escalas muy distintas entre features, y valores anómalos si existen (p. ej. `tempo` 0, `time_signature` 0). Cada uno dice qué implica para el modelado.

**Sección 3 — Preprocesamiento**
- G1-AC14 [E2E] Limpieza con conteo de filas tras cada paso (10 géneros → sin canciones multi-género → una fila por canción), asserts INV-1 y total impreso de 7,813 canciones con mínimo 467 (jazz) y máximo 986 por género; si difiere, hay una celda markdown que lo explica.
- G1-AC15 Los nulos se tratan con la regla de PD-23; se afirma que no quedan nulos en columnas de features ni NaN en las claves usadas para deduplicar.
- G1-AC16 La matriz X se arma exactamente con: 10 continuas, `key` y `time_signature` en one-hot, `mode` y `explicit` como 0/1; INV-7; `track_name`/`artists` quedan en una tabla aparte alineada por índice, solo para ejemplos.
- G1-AC17 [E2E] División 70/15/15 estratificada con semilla fija; asserts INV-2, INV-3 e INV-4; tabla impresa de conteos por clase en cada partición. El mapeo género → entero es fijo y está impreso.
- G1-AC18 [E2E] (R02) Media y desviación se calculan solo con train, se aplican a val y test, y se afirma INV-5 e INV-6; la normalización se aplica solo a las columnas continuas (PD-14); las categorías one-hot siguen PD-25.

**Sección 4 — Modelo**
- G1-AC19 Hay una celda markdown con arquitectura, capas, activaciones y parámetros de cada tamaño, con las formas de entrada/salida (p. ej. `input_dim → 32 → 10`).
- G1-AC20 [E2E] Los 3 modelos se construyen con capas ocultas exactamente (32), (128, 64) y (512, 256, 128), ReLU entre capas, dropout con valor y colocación según PD-2, sin batch norm, salida de 10 logits sin softmax; `input_dim` se calcula de X; INV-6 e INV-8.
- G1-AC21 [E2E] (visualización obligatoria "resumen de la arquitectura") `print(model)` de los 3 modelos y una tabla de parámetros totales/entrenables que coincide con `sum(p.numel())`, sin librerías nuevas.

**Sección 5 — Entrenamiento**
- G1-AC22 [E2E] Loop escrito a mano (`zero_grad`, forward, loss, `backward`, `step`); `model.train()` al entrenar y `model.eval()` con `torch.no_grad()` al validar (INV-9); solo train se baraja.
- G1-AC23 [E2E] Loss `CrossEntropyLoss`; `SGD` con momentum; `weight_decay` en 0 de forma explícita; batch size, momentum, `max_epochs` y paciencia declarados (valores según defaults/PD).
- G1-AC24 [E2E] (R05) Early stopping por paciencia sobre la métrica de validación definida en PD-4; en cada corrida se guarda el mejor checkpoint en `checkpoints/` (nombre con tamaño y lr), se recarga al terminar y se afirma INV-10.
- G1-AC25 [E2E] Comparación de los 3 tamaños con lr 0.001, 0.01 y 0.1 según el diseño elegido en PD-3 (9 corridas si es rejilla completa). Tabla con: tamaño, lr, parámetros, épocas corridas, mejor época, mejor val loss, val accuracy, val macro-F1, tiempo y marca si llegó a `max_epochs` sin parada temprana o si divergió (loss NaN). Incluye en la misma tabla las métricas de validación de los baselines (ver G1-AC29).
- G1-AC26 [E2E] (visualización obligatoria "curvas de loss") Curvas de loss de train y val por época de cada corrida (en una figura con una gráfica por corrida; 3×3 si PD-3 = rejilla completa) y de la configuración elegida con su mejor época marcada; ejes y título.
- G1-AC27 [E2E] La configuración elegida sale solo de validación, con el criterio de PD-4, impresa y justificada en markdown con números de la tabla, incluyendo la brecha train/val (sobreajuste) de cada tamaño.
- G1-AC28 (R04) Antes de la sección 6, `X_test`/`y_test`/test loader solo se crean y se transforman (split y scaler); ninguna celda anterior los evalúa, ni los usa para early stopping, selección o ajuste de hiperparámetros. Comprobable buscando los nombres de test en las celdas previas.

**Sección 6 — Evaluación**
- G1-AC29 [E2E] (R06) Baselines clase mayoritaria y regresión logística de sklearn: se ajustan en la sección 5 (después de la comparación de MLP, solo con train y las mismas features) y se reportan en validación en la tabla de esa sección; en test solo se evalúan en la sección 6. Los hiperparámetros de la regresión logística están declarados y no se ajustan con test.
- G1-AC30 [E2E] (visualización obligatoria "métricas") Con el checkpoint elegido, una sola evaluación en test: accuracy, precision, recall y F1 macro, más tabla por clase (precision, recall, F1, soporte), tabla comparativa MLP vs. baselines (accuracy y macro-F1) con una frase de lectura honesta, y la curva de aprendizaje (loss train/val) del modelo elegido junto a las métricas finales (el enunciado pide curvas de aprendizaje en la sección 6).
- G1-AC31 [E2E] (visualización obligatoria "matriz de confusión") Matriz de test en conteos y normalizada por fila, con nombres de género en los ejes; INV-12.
- G1-AC32 [E2E] (visualización obligatoria "predicciones correctas e incorrectas") Dos tablas con canciones reales de test (`track_name`, `artists`, género real, género predicho, confianza = máxima probabilidad softmax), al menos 10 aciertos y 10 fallos; se afirma que una tabla es toda acertada y la otra toda errónea; el criterio de selección de las filas está explicado (PD-18); INV-11.
- G1-AC33 [E2E] Análisis de errores: pares de géneros más confundidos calculados desde la matriz, géneros con mejor y peor F1, revisión de los errores con mayor confianza, y cada hipótesis apoyada con evidencia del EDA o de las tablas (sin afirmaciones sin sustento).

**Sección 7 — Análisis y conclusiones**
- G1-AC34 Cubre: qué modelo ganó y por qué; efecto del tamaño y del lr con números de la tabla de comparación; cómo se comportaron dropout y early stopping (sobreajuste, mejor época); comparación honesta con los baselines (incluso si el MLP no los supera); al menos 3 limitaciones (p. ej. sesgo optimista por quitar canciones multi-género, etiquetas de género posiblemente ruidosas, soportes pequeños en test, una sola semilla, no determinismo de MPS); al menos 3 mejoras posibles sin implementarlas.

**Transversales**
- G1-AC35 (R08) Cada decisión de la lista D-1…D-18 tiene su celda markdown en español con tres partes rotuladas **Decisión**, **Por qué** y **Alternativa**. D-1 dataset y 10 géneros; D-2 limpieza de duplicados; D-3 features, exclusiones, nulos y valores anómalos (PD-23, PD-24); D-4 codificación one-hot/binarias y categorías no vistas (PD-25); D-5 división 70/15/15 y uso único de test; D-6 normalización solo con train; D-7 arquitecturas y ReLU; D-8 dropout (incluye por qué no weight decay ni batch norm); D-9 early stopping y checkpoint; D-10 cross-entropy; D-11 SGD con momentum; D-12 grid de lr; D-13 macro-F1 + accuracy; D-14 baselines; D-15 batch size, momentum, épocas, paciencia, inicialización; D-16 manejo del desbalance (PD-1); D-17 dispositivo y semillas; D-18 diseño de experimentos y criterio de selección (PD-3, PD-4).
- G1-AC36 Cada concepto siguiente tiene una explicación de 1-2 frases en lenguaje llano, en el lugar donde se usa: one-hot, estandarización, logits y softmax, cross-entropy, SGD, momentum, learning rate, época y batch, dropout, early stopping y checkpoint, sobreajuste, precision/recall/F1 macro, matriz de confusión.
- G1-AC37 Todas las figuras tienen título y ejes rotulados; las tablas son legibles en la vista de GitHub.
- G1-AC38 Cada punto de la sección "requieren decisión del usuario" aparece en el notebook con el valor que el usuario eligió, no con uno por defecto del implementador.

- Riesgo: — (no toca auth, permisos, secretos, IAM ni migraciones; la descarga es un GET público de un archivo). Riesgos técnicos en la sección siguiente.

## Puntos de decisión resueltos (2026-11-27)
Estos valores sustituyen a las recomendaciones de la sección A de abajo. Detalle y porqué en `docs/decisions/2026-11-27-mlp-diseno.md`.

| Punto | Resolución | Decidió |
|---|---|---|
| PD-1 Desbalance | (a) No corregir; vigilar macro-F1 y recall por género | usuario |
| PD-2 Dropout | p = 0.3 tras cada ReLU oculta, igual en los 3 tamaños; **más una corrida de contraste con p = 0** de la configuración ganadora (misma semilla 42), comparada solo en validación | usuario |
| PD-3 Experimentos | (a) Rejilla completa: 3 tamaños × 3 lr = 9 corridas, semilla 42 | usuario |
| PD-4 Criterio | (c) Early stopping y checkpoint por val loss; comparación entre corridas por val macro-F1 | orquestador |
| PD-5 Semillas | (c) 1 semilla en la rejilla; la configuración ganadora se entrena también con semillas 43 y 44 y se reporta promedio ± desviación (validación en la sección 5, test en la sección 6). El modelo reportado (matriz de confusión, tablas) es el de semilla 42, fijado de antemano; nunca se elige una semilla con test | usuario |
| PD-6 Transformaciones | (a) Solo estandarizar; el EDA mide el sesgo (skewness) de cada feature continua y lo comenta como posible mejora | orquestador |

Los valores de la sección B se implementan tal como están, cada uno explicado en el notebook.

## Ajustes de la segunda iteración (2026-11-28)
Decididos tras la primera ejecución (commit `1a5fb21`, aprobado en ronda 1). Detalle y porqué en `docs/decisions/2026-11-28-mlp-ajustes-tras-primera-ejecucion.md`. **Donde contradigan a los criterios o resoluciones de arriba, mandan estos**; todo lo demás (G1-AC1 a G1-AC38 e invariantes) sigue vigente.

- **G1-AC39 Limpieza estricta.** Claves de "misma canción": `track_id`; (`track_name`, `artists`); y el vector completo de features que ve el modelo. Sobre el conjunto filtrado a los 10 géneros se elimina toda fila en la que alguna de las tres claves aparezca con más de un género (calculado sobre el conjunto original filtrado, no en pasadas sucesivas, y repetido hasta que no cambie nada); después queda una fila por cada clave. Asserts: las tres claves son únicas en el resultado, y ninguna clave de una canción conservada aparece con otro género en el conjunto original filtrado. Se imprime el conteo tras cada paso y el total final **sin forzar un número** (sustituye al "7,813" de G1-AC14 y a la regla en dos pasadas). Las celdas de "15 residuales" y de "gemelas de audio" se convierten en comprobaciones de que ya no existen (0 gemelas entre particiones, con assert).
- **G1-AC40 Selección con parsimonia.** Entre las 9 corridas de la rejilla, el conjunto candidato son las que tienen val macro-F1 ≥ (mejor − 0.01); gana la de menos parámetros y, a igualdad de parámetros, la de mayor val macro-F1. La celda imprime el mejor valor, el conjunto candidato y la elegida. Sustituye al "máximo sin desempate" de PD-4.
- **G1-AC41 Experimento 2×2 sobre la configuración elegida** (mismo tamaño, lr, dropout 0.3 y semilla 42; solo validación): (a) base, (b) Yeo-Johnson, (c) pesos por clase, (d) ambos. Tabla con val loss, val accuracy, val macro-F1 y recall de validación por género de las 4 variantes (al menos jazz y reggaeton destacados). Se adopta la variante de mayor val macro-F1 **solo si supera a la base en más de 0.01**; si no, queda la base. La decisión se imprime y se justifica en markdown con los números.
  - Yeo-Johnson: `sklearn.preprocessing.PowerTransformer(method="yeo-johnson")` ajustado **solo con train** (R02), sobre las columnas continuas con |skewness| > 1 medido en train; la lista de columnas se imprime. Después se estandariza como en el resto. Se muestra el skewness antes y después y un histograma comparativo de al menos una columna.
  - Pesos por clase: `n_train / (n_clases × n_c)` calculados con train, pasados a `CrossEntropyLoss(weight=...)`. El early stopping de cada corrida usa el val loss calculado con su misma función de pérdida; el notebook avisa que los val loss de corridas con y sin pesos no son comparables entre sí y que la comparación se hace por macro-F1.
- **G1-AC42 Configuración final.** Las semillas 43 y 44, el contraste sin dropout y la evaluación única en test se hacen con la configuración final (la elegida en G1-AC40 más la variante adoptada en G1-AC41). El modelo reportado sigue siendo el de semilla 42, fijado antes de tocar test.
- **G1-AC43 Transparencia sobre test.** La celda de selección y la sección de limitaciones dicen que una versión anterior de este notebook (commit `1a5fb21`) evaluó en test la red grande (accuracy 0.725, macro-F1 0.691), que la regla de selección se cambió después y que el cambio se decidió solo con evidencia de validación (empate dentro del ruido entre semillas).
- **G1-AC44 Decisiones y conceptos nuevos.** Celdas "Decisión / Por qué / Alternativa" para: regla de parsimonia (umbral 0.01), Yeo-Johnson en lugar de logaritmo simple, pesos por clase y regla de adopción del 2×2; se actualizan D-2 (limpieza) y D-16 (desbalance). Explicación en lenguaje llano de: parsimonia, sesgo de una distribución y transformación de potencia, pesos por clase.
- **G1-AC45 Correcciones del revisor (ronda 1, no bloqueantes).** `assert` de que no quedan nulos en las columnas de features (antes solo `print`); la redacción sobre early stopping dice que para tras N épocas sin mejorar y vuelve al mejor checkpoint; "no significa más sobreajuste" se presenta como explicación plausible, no como hecho; ninguna celda cita una cifra antes de calcularla sin remitir a la sección donde se calcula.

## Puntos de decisión abiertos

### A. Requieren decisión del usuario

**PD-1 Manejo del desbalance entre géneros (467 a 986 canciones por género)**
- Concepto: si unos géneros tienen el doble de ejemplos que otros, el modelo puede "preferir" los frecuentes porque así su error promedio baja; se puede compensar o dejar tal cual y medir bien.
- Alternativas: (a) no corregir y vigilar macro-F1 y recall por clase; (b) pesos por clase en la cross-entropy (los errores en jazz "cuestan" más); (c) muestreo (`WeightedRandomSampler` u oversampling de las clases chicas); (d) submuestrear todas las clases a 467 (pierde datos).
- Recomendación: (a) como corrida principal, y si el recall de jazz o de otro género pequeño sale muy bajo, discutir (b) como mejora en la sección 7, o correrlo como un experimento extra explicado. El desbalance es de ≈ 2:1, moderado.

**PD-2 Valor y colocación del dropout**
- Concepto: durante el entrenamiento se "apagan" al azar neuronas de una capa con probabilidad p, para que la red no dependa de unas pocas y generalice mejor.
- Alternativas: p = 0.2, 0.3 o 0.5; el mismo p en los 3 tamaños o uno menor en la red chica (32 neuronas); colocarlo tras cada ReLU oculta o solo en algunas capas; fijarlo o tratarlo como otro hiperparámetro a comparar; sumar un experimento de contraste con p = 0 en el modelo ganador para ver su efecto.
- Recomendación: p = 0.3 fijo, tras cada ReLU oculta, igual en los 3 tamaños y sin ajustarlo; el contraste con p = 0 queda como opcional si quiere ver su efecto (suma 1 corrida).

**PD-3 Diseño y orden de los experimentos (tamaño × learning rate)**
- Concepto: hay 3 tamaños y 3 learning rates; se pueden probar todas las combinaciones o decidir una cosa primero y fijarla.
- Alternativas: (a) rejilla completa de 9 corridas; (b) primero el lr con el modelo mediano y luego los tamaños con ese lr (5 corridas); (c) primero los tamaños con un lr fijo y luego el lr del ganador.
- Recomendación: (a). Es tabular y chico, el costo es bajo, y (b)/(c) pueden elegir mal porque el mejor lr depende del tamaño.

**PD-4 Criterio de early stopping, del mejor checkpoint y de la selección entre corridas**
- Concepto: hay que decidir qué número en validación define "mejor": el loss (qué tan seguro y acertado) o el macro-F1 (qué tan bien clasifica cada género), y cómo desempatar si dos configuraciones quedan casi iguales.
- Alternativas: (a) todo por val loss; (b) todo por val macro-F1; (c) early stopping y checkpoint por val loss, y comparar las corridas por val macro-F1; más una regla de desempate (la más pequeña si la diferencia es menor a un umbral, o simplemente el máximo).
- Recomendación: (c) sin umbral de desempate (se elige el máximo y se comenta en la conclusión si las diferencias son pequeñas). El loss es la misma cantidad que se grafica y es más estable época a época; macro-F1 es la métrica que importa para comparar.

**PD-5 Repeticiones por configuración (semillas)**
- Concepto: el resultado de entrenar cambia un poco según la inicialización aleatoria; con una sola corrida, diferencias de 1 o 2 puntos pueden ser ruido.
- Alternativas: (a) una semilla por configuración; (b) 3 semillas por configuración (27 corridas) y comparar medias; (c) 1 semilla en la rejilla y 3 semillas solo para el ganador para estimar la variación.
- Recomendación: (a), reconociendo la limitación en la sección 7; si el tiempo de ejecución es bajo, (c).

**PD-6 Transformaciones de la distribución antes de estandarizar**
- Concepto: estandarizar solo recentra y reescala; no arregla variables muy sesgadas (p. ej. `duration_ms`, `speechiness`, `instrumentalness`) ni valores raros, y SGD es sensible a eso.
- Alternativas: (a) solo estandarizar (lo ya decidido, sin transformar); (b) además `log1p` en las variables muy sesgadas; (c) recortar valores extremos (winsorizing); (d) otro escalador (p. ej. robusto).
- Recomendación: (a) para la versión base; el EDA mide el sesgo y se menciona en la sección 7 como mejora posible. Puede decidirlo después de ver los histogramas del EDA.

### B. Valores por defecto razonables que basta con explicar
Se implementan así salvo que el usuario diga otra cosa; cada uno lleva su celda **Decisión / Por qué / Alternativa** (G1-AC35) y su explicación en lenguaje llano.

| ID | Valor por defecto | Alternativas | Concepto en lenguaje llano |
|---|---|---|---|
| PD-7 | Batch size 64 | 32, 128, 256 | Cuántas canciones se miran antes de corregir los pesos; lotes pequeños dan correcciones más ruidosas y lotes grandes más suaves |
| PD-8 | Momentum 0.9, sin Nesterov | 0, 0.5, 0.99; Nesterov | Es como una bola que rueda con inercia: sigue en la dirección que ya llevaba y no se frena con cada tropiezo |
| PD-9 | `max_epochs` 200 | 50, 100, 500 | Tope de pasadas completas por los datos si la parada temprana nunca se activa; con lr 0.001 puede hacer falta mucho |
| PD-10 | Paciencia 15, mejora mínima 0 | 5, 10, 30 | Cuántas épocas se espera sin mejorar en validación antes de parar y volver al mejor checkpoint |
| PD-11 | Inicialización por defecto de PyTorch | Xavier, He | Con qué números aleatorios arrancan los pesos; el valor por defecto funciona bien con ReLU en redes chicas |
| PD-12 | Sin scheduler de learning rate (lr constante) | StepLR, cosine | Bajar el lr con las épocas ayuda a afinar al final, pero agrega otro hiperparámetro |
| PD-13 | Semilla 42 para Python, NumPy, PyTorch y la división | cualquier otro entero | Fijarla hace que otra persona obtenga la misma división y casi el mismo resultado |
| PD-14 | Estandarizar solo las 10 columnas continuas; one-hot y binarias quedan en 0/1 | estandarizar todo | Las columnas 0/1 ya tienen escala comparable y estandarizarlas pierde su lectura directa |
| PD-15 | Loss de train promediada por época en modo train (con dropout activo); loss de val en modo eval | re-evaluar train en modo eval | Con dropout, el loss de train sale algo más alto porque entrena "con una mano atada" |
| PD-16 | EDA sobre los datos de los 10 géneros antes de dividir; ninguna estadística de preprocesamiento usa val/test | EDA solo con train | Mirar descriptivos no entrena nada, pero las estadísticas que usa el modelo sí vienen solo de train |
| PD-17 | Regresión logística de sklearn con hiperparámetros por defecto y `max_iter` suficiente para converger; clase mayoritaria con `DummyClassifier` | ajustar C con validación | Es un punto de comparación sencillo, no un competidor optimizado |
| PD-18 | Tablas de predicciones: 10 aciertos aleatorios (semilla) y 10 fallos de mayor confianza | aleatorios en ambos; los de menor confianza | Los fallos "muy seguros" son los más informativos sobre qué confunde el modelo |
| PD-19 | Matriz de confusión en conteos y normalizada por fila | solo una de las dos | Los conteos muestran volumen; la normalizada muestra el recall por género sin que domine el tamaño |
| PD-20 | Dentro de un mismo género, se conserva la primera aparición de una canción repetida | última, al azar | Da igual cuál se conserve si son la misma canción; "primera" es determinista |
| PD-21 | No se reentrena con train+val tras elegir; se evalúa el checkpoint elegido | reentrenar con train+val | Reentrenar usa más datos, pero ya no habría checkpoint validado y complica el uso de test |
| PD-22 | Codificación de etiquetas con mapeo fijo (lista ordenada de los 10 géneros) | `LabelEncoder` | Un mapeo fijo hace reproducibles los ejes de la matriz de confusión |
| PD-23 | Nulos: si caen en columnas de features, se elimina esa fila (son 3 en total); si caen solo en `artists`/`album_name`/`track_name`, la fila se conserva y la clave de deduplicación usa un texto fijo para el faltante | imputar con media/mediana de train; eliminar siempre toda fila con algún nulo | Con 3 nulos en 114,000 filas, imputar agrega más complejidad que valor; lo que importa es que no rompan la deduplicación |
| PD-24 | Valores anómalos (p. ej. `time_signature` 0, `tempo` 0, `duration_ms` extremos): se dejan como están y se reportan en el EDA; `time_signature` 0 es una categoría más del one-hot | eliminarlos; corregirlos; recortar extremos | Cambiar datos "raros" a mano son decisiones que alteran los resultados; primero se mide cuántos hay |
| PD-25 | Las categorías del one-hot se toman de train; una categoría que solo aparece en val/test queda como fila de ceros | fijar de antemano el dominio completo (`key` 0 a 11) en lugar de tomarlo de train; fallar con error | Evita que val/test influyan en cómo se arma la entrada; una categoría nunca vista no se puede aprender de todos modos |

## Riesgos
- **No determinismo en MPS/CUDA**: resultados con pequeñas variaciones entre ejecuciones y entre dispositivos; los asserts de igualdad (INV-10) llevan tolerancia. Para una red tan pequeña, la CPU puede ser tan rápida y determinista, pero `CLAUDE.md` fija el orden `cuda → mps → cpu` y no se cambia sin decisión del usuario.
- **Desbalance y soportes pequeños**: ≈ 70 canciones de jazz en test; las métricas por clase son ruidosas. Mitigación: macro-F1 y lectura prudente (PD-1).
- **Sesgo optimista por la limpieza**: quitar las canciones que aparecen en varios géneros elimina justo los casos ambiguos, así que el rendimiento en datos reales sería peor. Debe figurar como limitación.
- **Etiquetas de género posiblemente ruidosas** (hipótesis, no verificada): que una misma canción esté en varios géneros del dataset sugiere que las etiquetas se solapan; podría haber un techo de accuracy que no depende del modelo. El análisis debe tratarlo como hipótesis.
- **Sobreajuste**: ≈ 5.5 mil canciones de train frente a unos 180 mil parámetros en la red grande; dropout y early stopping lo mitigan, pero hay que mostrar la brecha train/val.
- **Learning rates extremos con SGD**: 0.1 puede divergir o oscilar y 0.001 puede no converger en `max_epochs`; se reporta, no se esconde (PD-9).
- **El baseline puede igualar o superar al MLP** (regresión logística ≈ 63% en validación cruzada): es un resultado válido si se analiza honestamente (`REVIEW.md`: no marcar accuracy "bajo" si está analizado).
- **Fuga de datos**: por canciones repetidas con distinto `track_id`, por scaler/one-hot ajustados con todo el dataset, o por usar test para decidir. Cubierto por INV-1 a INV-6 y G1-AC28.
- **Cambio del snapshot de la URL** (`refs/convert/parquet`) o caída de Hugging Face: el conteo puede no ser 7,813; se explica en vez de forzar (G1-AC14). Sin red, el notebook falla con mensaje claro.
- **Tamaño/tiempo del notebook**: muchas corridas con muchas épocas; solo resumen por corrida en pantalla; si el tiempo total resulta incómodo, avisar al usuario en vez de recortar el diseño en silencio.
- **Uso de test para elegir qué mostrar**: las tablas de ejemplos se eligen con test, pero después de congelar el modelo; eso no cuenta como ajuste.

## Preguntas abiertas
- **Q-1** ¿Se actualiza `README.md` (resultados, descripción del modelo del MLP) en este mismo PR? El enunciado exige el README con resultados, pero el alcance indicado es solo el notebook. Recomendación: dejarlo para el final, cuando estén los tres notebooks.
- **Q-2** Las decisiones de diseño del usuario y del orquestador (dedup, features, split, normalización, arquitectura, optimizador, lr, baselines) aún no están en `docs/decisions/`; el ADR `mlp-genero-spotify` solo dice "~10 géneros". Recomendación: registrar un ADR `2026-11-27-mlp-diseno.md` con ellas y con los PD-1 a PD-6 una vez resueltos, antes de implementar.
- **Q-3** Confirmar la interpretación de duplicados (ver sección de decisiones ya tomadas) solo si el total no da 7,813.
