# 03-RNN: ¿lloverá mañana en Ciudad de Guatemala? RNN simple, LSTM y GRU sobre clima diario de Open-Meteo

> Clasificación: cambio **mediano, de un solo módulo** (un notebook, sin contratos de API propios, sin auth, sin migraciones). Un solo grupo (G1), complejidad media (9 entrenamientos de rejilla más repeticiones, series de tiempo con riesgo de fuga temporal, baselines fuertes), sin `⚠ parada`. Entrenamientos pequeños: el riesgo principal no es el tiempo sino la honestidad de la lectura (puede que ninguna red supere a la persistencia).

## Contexto
El enunciado de DS405 exige una RNN/LSTM/GRU sobre datos secuenciales con las 6 visualizaciones obligatorias y las 7 secciones. Se resuelve con un dataset propio armado con la API de archivo de Open-Meteo (decisión de usuario, `docs/decisions/2026-11-27-rnn-lluvia-guatemala.md`): clima diario de Ciudad de Guatemala 2000-01-01 a 2025-12-31, 9,497 días, 6 variables, sin nulos (medido por el orquestador; datos de reanálisis, no de estación física). Tarea: clasificación binaria "¿llueve mañana?" (`precipitation_sum` del día siguiente ≥ 1.0 mm; 34.6% de positivos). El usuario compara RNN simple, LSTM y GRU con la misma configuración y tres largos de ventana (7, 14, 30 días), y elige por validación. Lecciones aplicadas de MLP y CNN (`docs/decisions/2026-11-28-mlp-ajustes-tras-primera-ejecucion.md`, `2026-11-30-cnn-diseno.md`): ninguna cifra de test motiva decisiones, regla de selección con parsimonia contrastada con el ruido entre semillas, conclusiones escritas tras ejecutar, intervalos de incertidumbre, y comparar siempre contra un baseline fuerte (aquí la persistencia).

## Alcance / Fuera de alcance
**Entra**
- Un único archivo `03_RNN.ipynb` en la raíz, ejecutable de arriba abajo desde kernel limpio y versionado con salidas.
- Descarga única del JSON a `data/` (caché), EDA de series de tiempo, ventanas, normalización, 3 baselines, rejilla 3 tipos × 3 ventanas, repeticiones con 3 semillas de la configuración final, evaluación única en test, incertidumbre, análisis de errores por época del año, efecto del cambio de distribución y conclusiones.
- `assert` dentro del notebook para los invariantes de la sección siguiente.

**No entra**
- `README.md` (Q-3), el extra (+15), CI, deploy, suite de pruebas aparte, ADR (Q-2).
- Dependencias nuevas en `requirements.txt`: descarga con `urllib` + `json` (o pandas), autocorrelación con numpy/pandas, resumen de arquitectura escrito a mano (no hay `statsmodels`, `requests` ni `torchinfo`).
- Ajustar el umbral de decisión, calibrar probabilidades, pesos por clase o muestreo, otras variables o fuentes de datos, otras arquitecturas (Transformer, atención), forecasting multi-día, regresión de la cantidad de lluvia, baseline con la ventana aplanada: quedan como "mejoras posibles".
- Reabrir decisiones ya tomadas (siguiente sección).

## Decisiones ya tomadas (no se reabren; deben quedar explicadas en el notebook)
**Del usuario**: dataset y tarea; PyTorch; un notebook por modelo; comparar RNN simple, LSTM y GRU con la misma configuración y elegir por validación; ventanas de 7, 14 y 30 días elegidas por validación (rejilla 3×3 = 9 entrenamientos); variables por día = las 6 del clima + época del año (día del año con seno y coseno); optimizador Adam.

**Del orquestador (ya explicadas al usuario)**: división **temporal sin barajar** (train 2000–2019, val 2020–2022, test 2023–2025), test una sola vez al final; umbral de lluvia 1.0 mm; umbral de decisión 0.5 (ajustarlo en validación queda como mejora); baselines persistencia ("mañana = hoy"), climatología por mes (solo con train) y regresión logística con los datos del último día; configuración final repetida con semillas 42, 43, 44, modelo reportado = semilla 42 fijado antes de tocar test; normalización con estadísticas de train (R02); loss de clasificación binaria; macro-F1 como métrica principal junto con accuracy y F1 de la clase "lluvia"; early stopping y mejor checkpoint por val loss; desbalance sin corregir; datos descargados una vez a `data/` y no versionados; sin dependencias nuevas.

**Del proyecto** (`CLAUDE.md`/`REVIEW.md`): dispositivo `cuda → mps → cpu` (ver Q-5); semillas fijas de `random`, `numpy` y `torch`; mejor checkpoint por validación; `data/` y `checkpoints/` ignorados por git; markdown y comentarios en español, identificadores en inglés.

## Definiciones que fija este spec
- **Muestra**: el objetivo de una muestra es un día `d`; su etiqueta es `precip(d) ≥ 1.0`; su ventana son los `L` días consecutivos `d−L … d−1` (8 variables por día). La **partición la fija la fecha del objetivo `d`**: train `d` ∈ 2000–2019, val `d` ∈ 2020–2022, test `d` ∈ 2023–2025.
- **Contexto entre particiones**: la primera ventana de val usa días de fin de 2019 y la de test días de fin de 2022 (solo como entrada, que es pasado); jamás se usa como objetivo un día de otra partición. Consecuencia: val y test quedan completos e **idénticos para las tres ventanas** (1,096 y 1,096 muestras: el día 2023-01-01 es objetivo de test; el último día de 2025 es objetivo y nunca entrada). Train pierde las primeras muestras sin historia: `7,305 − L` (7,298 / 7,291 / 7,275), o 7,275 para las tres con objetivos comunes (PD-15). Frente a los conteos del orquestador (7,305 / 1,096 / 1,095), que indexaban por el día de entrada y hacían que la etiqueta de la última muestra de train fuera un día de val, train difiere en `L` y test en +1 (Q-1).
- **Estadísticas de normalización**: solo con los días de calendario 2000-01-01 a 2019-12-31.
- **Persistencia**: predice "llueve mañana" si `precip(d−1) ≥ 1.0` (último día de la ventana). **Climatología**: P(lluvia | mes del día objetivo) aprendida con train; predice lluvia si ≥ 0.5.

## Requisitos funcionales
- **RF-1** Descargar el JSON de Open-Meteo (URL exacta del ADR, sin credenciales) a `data/` una sola vez; las ejecuciones siguientes lo leen sin llamar a la API; verificar integridad (INV-1).
- **RF-2** EDA de series de tiempo con train (y val para comparar períodos): estacionalidad, autocorrelación de la lluvia, tendencia/cambio entre períodos, distribución y sesgo de cada variable.
- **RF-3** Construir etiqueta, ventanas (7, 14, 30), particiones y normalización según las definiciones de arriba.
- **RF-4** Definir y resumir RNN simple, LSTM y GRU con la misma configuración, salida de un logit.
- **RF-5** Entrenar con loop manual, Adam, loss binario, early stopping y mejor checkpoint por val loss; rejilla 3×3 con semilla 42; selección con la regla de PD-5; repetir la configuración final con semillas 42/43/44.
- **RF-6** Baselines: persistencia, climatología por mes y regresión logística con el último día, en la misma tabla de validación que las redes.
- **RF-7** Evaluar una sola vez en test los modelos ya fijados; cuantificar incertidumbre según PD-7.
- **RF-8** Análisis de errores por época del año, por tipo de día (cambio / continuidad respecto de hoy) y del efecto del cambio de distribución en test.
- **RF-9** Conclusiones (interpretación, limitaciones, mejoras) escritas tras ejecutar.

## Requisitos no funcionales relevantes
- Reproducibilidad: semillas fijas, dispositivo `cuda → mps → cpu`, ejecución completa con `nbconvert` sin intervención.
- Tiempo: **no medido**; se imprime el de cada entrenamiento y el total; si pasa de ~15 min se declara y se escala al usuario, no se recorta en silencio. En el MLP la CPU fue más rápida que MPS para redes chicas (Q-5).
- Legibilidad en GitHub: salidas compactas (resumen por corrida, no una línea por época), figuras con título y ejes, `.ipynb` ≤ 4 MB (tope 6 MB; el del MLP pesa 1.8 MB), figuras PNG ≤ 100 dpi.
- Compatibilidad con Colab: solo librerías de `requirements.txt` y stdlib.

## Reglas de negocio y casos borde
Invariantes que el notebook comprueba con `assert` (hacen de pruebas de propiedades; las marcadas "propiedad" se prueban con perturbaciones sobre muestras elegidas con semilla; INV-13 se comprueba por lectura).

| ID | Invariante | Se comprueba en |
|---|---|---|
| INV-1 | Datos: 9,497 filas, fechas diarias consecutivas y únicas de 2000-01-01 a 2025-12-31, las 6 columnas esperadas, 0 nulos, precipitación ≥ 0 y humedad en [0, 100]. Si el JSON difiere (la API puede reprocesar), falla con mensaje claro; no se fuerza | G1-AC3 |
| INV-2 | Etiqueta (propiedad): para 200 muestras al azar, `y` = `precip(d) ≥ 1.0` recalculada de forma independiente desde la tabla; la ventana termina en `d−1`; 1.0 mm exacto cuenta como lluvia | G1-AC13 |
| INV-3 | Particiones: fechas objetivo disjuntas y cronológicas (`max(train) < min(val)`, `max(val) < min(test)`); fechas de val y test estrictamente crecientes (sin barajar entre particiones); la suma de muestras = días objetivo de cada período | G1-AC13 |
| INV-4 | **Sin fuga temporal** (propiedad), en dos niveles. (a) Para cualquier muestra con objetivo `d` y con las estadísticas ya fijadas (o sobre la ventana sin normalizar): alterar con ruido todas las filas con fecha ≥ `d` no cambia su ventana; la ventana tiene exactamente `L` fechas consecutivas `d−L … d−1`. (b) Para una muestra de val y una de test, **rehaciendo todo el pipeline desde la tabla cruda** (incluido el ajuste de media/desviación): alterar las filas con fecha ≥ `d` no cambia su ventana normalizada (esto atrapa "normalizar con todo"); el contexto de la primera muestra de val/test viene de la partición anterior y su objetivo de la propia | G1-AC14 |
| INV-5 | Normalización (propiedad): media/desviación = recalculadas con los días 2000–2019; alterar val/test no las cambia; train normalizado ≈ media 0, std 1; sin NaN/inf; `sin²+cos² = 1` y continuidad del 31 de diciembre al 1 de enero; cualquier transformador de PD-8 ajustado solo con train | G1-AC15, AC16 |
| INV-6 | Modelos: salida `(B, 1)` de logits (el sigmoide no está dentro del modelo); mismos `hidden_size`, capas, dropout y cabeza en los tres tipos; filas de `weight_ih` = 1×, 3× y 4× `hidden_size` (RNN, GRU, LSTM); `sum(p.numel())` coincide con el conteo impreso | G1-AC17 |
| INV-7 | Ventanas independientes: estado inicial en cero y la salida de una muestra no depende de las demás del lote (pasar el lote = pasar una por una, con tolerancia); en `eval()` dos pasadas dan lo mismo | G1-AC17, AC26 |
| INV-8 | Orden: train solo se baraja según PD-6 con generador sembrado; val y test se recorren en orden cronológico (necesario para la gráfica temporal) | G1-AC20, AC30 |
| INV-9 | Por corrida: `best_epoch <= epochs_run <= max_epochs`; con parada temprana `epochs_run == best_epoch + patience`; la métrica del checkpoint recargado coincide con la registrada (tolerancia por MPS) | G1-AC21 |
| INV-10 | Si hay gradient clipping (PD-4): la norma del gradiente tras recortar ≤ `max_norm` (+ eps) en un lote | G1-AC20 |
| INV-11 | Baselines (propiedad): la persistencia solo usa `precip(d−1)` (cambiar `precip(d)` no cambia su predicción); la tabla de climatología solo depende de train (cambiar etiquetas de val/test no la cambia) y la regla es `≥ 0.5`; la logística y su scaler se ajustan solo con train | G1-AC22 |
| INV-12 | Métricas: la matriz de confusión suma el tamaño del conjunto y cada fila su soporte; probabilidades en [0, 1]; predicción = `p ≥ 0.5`; macro-F1 propio = el de scikit-learn | G1-AC27 |
| INV-13 | (por lectura) Test no aparece antes de la sección 6 salvo las excepciones declaradas; solo se evalúan en test los modelos fijados y los baselines; ninguna corrida de la rejilla que no sea la elegida se evalúa en test (R04) | G1-AC26 |
| INV-14 | Intervalos (propiedad): los bloques son contiguos en el tiempo, el remuestreo usa semilla fija y la diferencia modelo − persistencia usa los mismos índices remuestreados | G1-AC28 |

**Excepciones acotadas sobre el período de test antes de la sección 6** (se declaran en el notebook y son las únicas): los `assert` de integridad de INV-1 sobre toda la serie (conteo, fechas, nulos, rangos) y el cálculo de los índices de partición. Ninguna estadística descriptiva (tasa de lluvia, medias, estacionalidad, autocorrelación) ni evaluación de modelo o baseline sobre 2023–2025 antes de la sección 6 (PD-16).

Casos borde:
- **Los baselines de test ya se conocen** (aviso de transparencia): el orquestador calculó durante la exploración, sobre test, persistencia (accuracy 0.750, F1 de lluvia 0.728), climatología por mes (accuracy 0.646) y la tasa de lluvia de test (46.0% frente a 34.6% global). No motivó ninguna elección de modelo, pero se sabe de antemano el número a superar. Esas cifras se citan una sola vez, en la declaración; las del notebook salen de su propia evaluación (1,096 muestras en lugar de 1,095 y la regla de climatología propia pueden cambiar la tercera cifra; se explica, no se fuerza).
- **Cambio de distribución en test**: 46.0% de lluvia frente a 34.6% global. Un modelo entrenado con años más secos podría subestimar la lluvia en test (hipótesis, se comprueba en G1-AC32). Se analiza después de evaluar; no se corrige con test.
- **Persistencia como baseline fuerte**: la lluvia viene en rachas y `precip(d−1)` ya es una variable de entrada, así que una red que no la supere no aporta evidencia de saber más que "mañana = hoy". Si en validación ninguna red la supera, el plan no cambia: se reporta así. Prohibido buscar más configuraciones después de ver test.
- **Estacionalidad**: mayo (49%), agosto (53%) y octubre (50%) rondan el umbral 0.5 (cifras globales; las de train diferirán): la climatología por mes es frágil justo en esos meses. Regla fija `≥ 0.5`.
- **Soportes pequeños**: ≈ 90 días por mes en test (3 años); las métricas por mes son ruidosas y se leen con prudencia. Los días de lluvia consecutivos no son independientes: los intervalos por muestras iid serían optimistas (PD-7).
- **Datos de reanálisis, no de estación**: la API devolvió la celda 14.657°N, −90.502°E, elevación 1,493 m, no una estación física; la "lluvia" es modelada. Se declara como limitación.
- **Datos que cambian**: la API puede reprocesar el archivo. El caché local congela una versión (guarda la URL junto al JSON) y los conteos se verifican con `assert` exacto; las tasas de lluvia se citan con lo que salga.
- **API caída o sin red en la primera ejecución**: error claro con la URL; sin reintentos silenciosos.
- **Divergencia (loss NaN) o RNN simple que no aprende** (gradientes que se desvanecen o explotan): se marca en la tabla y se discute, no se oculta (el enunciado: "documenta el problema").
- **Parámetros distintos con el mismo estado oculto**: a igual `hidden_size`, GRU tiene ≈ 3× y LSTM ≈ 4× los parámetros de la RNN simple; una regla de "menos parámetros" favorece siempre a la RNN simple. El notebook lo declara (PD-5).

## Flujos del mapa de features que toca
No existe `docs/feature-map.md`; no aplica. La verificación equivalente al E2E es `uv run jupyter nbconvert --to notebook --execute --inplace 03_RNN.ipynb` (ADR `2026-11-27-flujo-adaptado-notebooks.md`); `[E2E]` = se comprueba tras esa ejecución, leyendo el notebook guardado.

## Archivos afectados
- Crea: `03_RNN.ipynb` (raíz).
- Genera en ejecución, ignorados por git: `data/<caché JSON de Open-Meteo>`, `checkpoints/*.pt`.
- No cambia: `requirements.txt`, `.gitignore`, `README.md`, `CLAUDE.md`, `REVIEW.md`, `01_MLP.ipynb`, `02_CNN.ipynb`.
- Docs: este spec; ver Q-2.

## Precondiciones del grupo
Antes de implementar G1 el usuario resuelve los puntos "requieren decisión del usuario" (PD-1 a PD-8) y Q-1; se registran en `docs/decisions/`. G1 no escribe valores por defecto para ellos (G1-AC38). El branch de la feature sale de la rama por defecto una vez integrada la CNN.

## Grupos de tareas

### G1 — Notebook `03_RNN.ipynb` completo
Un solo grupo: un archivo, un flujo de datos, secciones dependientes. Complejidad: media. Puede haber varios commits internos; el revisor lee el rango completo.

- Tareas: construir el notebook en las 7 secciones; escribir los asserts; ejecutarlo desde kernel limpio con `nbconvert --inplace` y dejar las salidas guardadas.
- Archivos: `03_RNN.ipynb`.

**Reproducibilidad y entrega**
- G1-AC1 [E2E] La ejecución completa desde kernel limpio termina con código 0, sin editar celdas, dos veces: sin el JSON de Open-Meteo en `data/` (descarga; no se borra nada más de `data/`, que contiene los datos de los otros notebooks) y con el caché presente.
- G1-AC2 [E2E] (R01) 0 celdas con salida `error`, `execution_count` consecutivos 1..N, toda celda que imprime o grafica tiene su salida guardada.
- G1-AC3 [E2E] (R07) Descarga por GET público sin credenciales con `urllib`/pandas; escribe `data/`; con el caché presente no llama a la API (imprime "caché reutilizado") y el caché guarda la URL; INV-1; `git ls-files` no lista nada de `data/`, `checkpoints/` ni `.pt`.
- G1-AC4 El diff del grupo solo agrega `03_RNN.ipynb`; `requirements.txt` no cambia y todo `import` es stdlib o está en `requirements.txt`.
- G1-AC5 [E2E] (R05) Una celda temprana fija semillas de `random`, `numpy` y `torch` (y el generador del barajado), imprime el dispositivo `cuda → mps → cpu` y avisa que MPS/CUDA no son deterministas bit a bit.
- G1-AC6 [E2E] Se imprime el tiempo de cada entrenamiento y el total; `.ipynb` ≤ 6 MB (objetivo ≤ 4 MB) con todas las visualizaciones obligatorias presentes.
- G1-AC7 Comentarios del código en español; identificadores en inglés.

**Estructura, sección 1 y sección 2 (EDA)**
- G1-AC8 Hay 7 encabezados de nivel 2 en orden: 1. Introducción, 2. EDA, 3. Preprocesamiento, 4. Modelo, 5. Entrenamiento, 6. Evaluación, 7. Análisis y conclusiones; cada uno abre con una celda markdown que dice qué se hace y por qué.
- G1-AC9 Introducción: problema ("¿llueve mañana?" y por qué sirve), por qué este dataset (propio, local, armado con API pública), fuente Open-Meteo y su carácter de reanálisis (celda 14.657°N, −90.502°E, 1,493 m), definición de la etiqueta (≥ 1.0 mm), qué es una ventana, y que la persistencia es el número a superar.
- G1-AC10 [E2E] EDA solo con train (y val donde se comparan períodos), con lectura de cada hallazgo: (a) estacionalidad: % de días con lluvia por mes; (b) autocorrelación de la lluvia (ACF hasta 30 días con numpy/pandas) y P(llueve mañana | llueve hoy) frente a P(… | hoy seco), idealmente por época seca/lluviosa; (c) tendencia o cambio entre períodos: tasa de lluvia, precipitación y temperatura por año de 2000 a 2022 y comparación train vs. val; (d) distribución y sesgo (skewness) de cada variable, con la precipitación; (e) desbalance con la tasa de lluvia **de train** (no se cita la global ni la de test aquí) y la ausencia de nulos.
- G1-AC11 [E2E] (visualización "ejemplos del dataset") (a) tramos de la serie de train (≥ 1 año con las 6 variables y los días de lluvia marcados, y un tramo corto que muestre la transición seca → lluviosa); (b) ventanas de ejemplo con su objetivo (≥ 3 con objetivo lluvia y ≥ 3 sin lluvia, elegidas con semilla, de largo 14). Títulos con fechas.
- G1-AC12 [E2E] (R04) Antes de la sección 6 ninguna celda calcula estadísticas, baselines ni evaluaciones sobre 2023–2025, salvo la excepción acotada de INV-1; se comprueba buscando los nombres de test en las celdas previas.

**Sección 3 — Preprocesamiento**
- G1-AC13 [E2E] (R03) Etiqueta y particiones **temporales sin barajar** según las definiciones de este spec; tabla con, por partición y largo de ventana, fechas de inicio/fin y número de muestras (la tasa de lluvia de test se muestra en la sección 6, no aquí); INV-2 e INV-3; el notebook dice que no se estratifica y por qué (estratificar mezclaría épocas) y que el contexto de otra partición entra como entrada y nunca como objetivo.
- G1-AC14 [E2E] Ventanas de 7, 14 y 30 con la forma `(N, L, 8)`; INV-4 (a) y (b) con la perturbación del futuro; se imprime qué días usa la primera ventana de val y de test.
- G1-AC15 [E2E] (R02) Variables: las 6 del clima estandarizadas con estadísticas de train (INV-5) más seno y coseno del día del año de cada día de la ventana (PD-17); lista de columnas impresa.
- G1-AC16 [E2E] Tratamiento de variables sesgadas según PD-8, ajustado solo con train; se muestra el sesgo antes y después en las columnas afectadas.

**Sección 4 — Modelo**
- G1-AC17 [E2E] RNN simple, LSTM y GRU con exactamente la misma configuración (PD-1, PD-2, PD-12, PD-14) y el último estado oculto como entrada de la cabeza; INV-6 e INV-7; se imprime el número de parámetros de cada tipo y se avisa que difieren con el mismo `hidden_size`.
- G1-AC18 [E2E] (visualización "resumen de la arquitectura") `print(model)` de los tres tipos, tabla por capa con forma de salida y parámetros, total que coincide con `sum(p.numel())`, sin librerías nuevas.
- G1-AC19 [E2E] (R09) Declara que no hay pesos pre-entrenados: se usan los módulos `nn.RNN`/`nn.LSTM`/`nn.GRU` de PyTorch como bloques de construcción (según PD-13) y todo lo demás (datos, ventanas, cabeza, loop, selección, evaluación) es del autor.

**Sección 5 — Entrenamiento**
- G1-AC20 [E2E] Loop escrito a mano (`zero_grad`, forward, loss, `backward`, [clipping según PD-4], `step`); `BCEWithLogitsLoss` sin `pos_weight`, `Adam` con `weight_decay=0` explícito y lr según PD-3; batch size, épocas máximas y paciencia declarados; barajado de train según PD-6; INV-8 e INV-10.
- G1-AC21 [E2E] (R05) Early stopping por val loss, mejor checkpoint por corrida en `checkpoints/` (nombre con tipo, ventana y semilla), recargado al terminar; INV-9.
- G1-AC22 [E2E] (R06) Baselines persistencia, climatología por mes y regresión logística con el último día (8 variables, scaler y ajuste solo con train); INV-11; accuracy, F1 de lluvia y macro-F1 en validación en la misma tabla que las 9 redes.
- G1-AC23 [E2E] Rejilla 3 tipos × 3 ventanas con semilla 42: tabla con tipo, ventana, parámetros, épocas corridas, mejor época, mejor val loss, val accuracy, val F1 de lluvia, val macro-F1, tiempo y marca de divergencia o no aprendizaje; los baselines en la misma tabla.
- G1-AC24 [E2E] (visualización "curvas de loss") Curvas train/val por época de las 9 corridas (rejilla 3×3 de subgráficos) y del modelo elegido con la mejor época marcada; ejes y título.
- G1-AC25 [E2E] Selección: la regla de PD-5 se imprime con sus números (mejor val macro-F1, margen, conjunto candidato, elegida y por qué); el modelo reportado es, a priori, la configuración elegida con semilla 42, fijado y declarado antes de cualquier evaluación en test. La configuración elegida se repite con semillas 42/43/44 (promedio ± desviación en validación) y se compara con el ruido que fije PD-5; la celda dice si la elección sobrevive a ese ruido y declara que la rejilla tiene una semilla por celda si es el caso.

**Sección 6 — Evaluación**
- G1-AC26 [E2E] (R04) Una sola evaluación en test, de los modelos fijados (reportado s42, semillas 43/44 solo para la desviación) y de los tres baselines; las otras 8 corridas de la rejilla no se evalúan en test; `model.eval()` y sin gradientes; INV-7, INV-13. La celda de selección declara el aviso de transparencia: el orquestador calculó antes baselines y tasa de lluvia de test (cifras en la sección de casos borde); no motivó ninguna elección; ninguna configuración, ventana o hiperparámetro usó test.
- G1-AC27 [E2E] (visualización "métricas" y "matriz de confusión") Tabla de test del reportado y los baselines (accuracy, precision, recall y F1 de lluvia, F1 de no-lluvia, macro-F1, sobre las mismas muestras); matrices de confusión (conteos y normalizada por fila) del reportado y de la persistencia; curva de aprendizaje del elegido junto a las métricas; INV-12.
- G1-AC28 [E2E] Incertidumbre (PD-7): intervalos sobre test para macro-F1 y accuracy del reportado y de la persistencia, y para la **diferencia pareada reportado − persistencia**; la lectura no declara ganador si el intervalo de la diferencia incluye 0; aclara qué cubre (ruido de muestreo de test, con dependencia temporal según la alternativa elegida) y qué no (varianza de entrenamiento, cambio de distribución); INV-14.
- G1-AC29 [E2E] (visualización "predicciones correctas e incorrectas") Dos rejillas de **días concretos** de test del reportado, ≥ 8 aciertos y ≥ 8 fallos (los fallos con ≥ 4 falsas alarmas y ≥ 4 lluvias no detectadas), cada panel con el contexto de la ventana (p. ej. precipitación y humedad de los días previos), fecha objetivo, probabilidad predicha y lo que ocurrió; una rejilla toda acertada y la otra toda errónea (`assert`); criterio de selección según PD-22 (no a mano).
- G1-AC30 [E2E] (visualización "probabilidad a lo largo del tiempo") Para test, probabilidad predicha frente a la lluvia real en el tiempo, un panel por año (3), con umbral 0.5 y la persistencia superpuesta o en un panel contiguo; INV-8; los paneles cubren todo el período, no tramos escogidos.
- G1-AC31 [E2E] Análisis de errores: (a) accuracy/recall/F1 de lluvia por mes o por época seca/lluviosa/transición (PD-25) del reportado y de la persistencia, con soportes impresos; (b) separar días de **cambio** (lo que ocurre mañana distinto de hoy) y de **continuidad**, que es donde la persistencia acierta o falla por construcción, y comparar el modelo en cada grupo; (c) falsas alarmas frente a lluvias no detectadas; (d) errores de mayor confianza; cada hipótesis apoyada en el EDA o en las rejillas.
- G1-AC32 [E2E] Efecto del cambio de distribución: tasa de lluvia de train, val y test (aquí aparece por primera vez la de test); probabilidad media predicha frente a frecuencia observada en val y en test (tabla de calibración por bandas); accuracy por año de test; el notebook describe sin ajustar nada (umbral y modelo siguen fijos; recalibrar es "mejora posible").

**Sección 7 — Análisis y conclusiones**
- G1-AC33 Escrita tras ejecutar; cada cifra citada en markdown coincide con las salidas (el revisor las coteja) y ninguna se cita antes de calcularse sin remitir a su sección. Cubre: RNN simple vs. LSTM vs. GRU con parámetros, curvas, desviación entre semillas y la advertencia de que "diferencia" solo se afirma si supera el ruido medido (si no, "indistinguible", con números); efecto del largo de ventana (7/14/30) en relación con la autocorrelación vista en el EDA; redes frente a la persistencia con el intervalo, **cualquiera que sea el resultado**; sobreajuste (brecha train/val); cambio de distribución.
- G1-AC34 Limitaciones, al menos: datos de reanálisis; una sola ciudad/celda; rejilla con una semilla por celda (si aplica) y regla de selección con umbral discutible; mismo `hidden_size` con distinto número de parámetros; persistencia como baseline fuerte; test de 3 años con dependencia temporal (intervalos aproximados) y soportes pequeños por mes; cambio de distribución; el aviso de transparencia; no determinismo de MPS; umbral 0.5 no ajustado. Al menos 3 mejoras posibles sin implementarlas (p. ej. ajustar umbral en validación, más variables o estaciones, baseline con la ventana aplanada, ventana por validación cruzada temporal).

**Transversales**
- G1-AC35 (R08) Cada decisión D-1…D-n tiene su celda markdown en español con **Decisión**, **Por qué** y **Alternativa**: dataset y tarea; etiqueta y umbral 1.0 mm; partición temporal por fecha objetivo y contexto entre particiones; ventanas (7/14/30) y variables con época del año; normalización; tratamiento de sesgo (PD-8); arquitecturas y configuración (PD-1, PD-2, PD-12 a PD-14); loss, desbalance y métricas; Adam, lr y clipping (PD-3, PD-4); barajado (PD-6); batch, épocas y paciencia, early stopping y checkpoint; baselines; regla de selección (PD-5) y semillas; incertidumbre (PD-7); dispositivo y semillas; cómo se muestran los ejemplos.
- G1-AC36 Cada concepto tiene 1–2 frases en lenguaje llano donde se usa: ventana y secuencia, estado oculto, gradientes que se desvanecen o explotan (en RNN simple), compuertas de LSTM/GRU, retropropagación a través del tiempo, gradient clipping, autocorrelación, estacionalidad, persistencia (baseline), fuga temporal, barajar dentro vs. entre particiones, early stopping y checkpoint, sobreajuste, macro-F1/precision/recall, matriz de confusión, intervalo de confianza/bootstrap por bloques, cambio de distribución.
- G1-AC37 Todas las figuras tienen título y ejes rotulados; las tablas son legibles en GitHub.
- G1-AC38 Cada punto de "requieren decisión del usuario" aparece con el valor que eligió el usuario, no uno del implementador.
- G1-AC39 Transparencia: además del aviso de G1-AC26, cualquier otra decisión o experimento nacido de una cifra de test se declara; si no hay otra, lo dice.

- Riesgo: — (no toca auth, permisos, secretos, IAM ni migraciones; la descarga es un GET público). Riesgos técnicos más abajo.

## Puntos de decisión resueltos (2026-11-30)
Estos valores sustituyen a las recomendaciones de la sección A de abajo. Detalle y porqué en `docs/decisions/2026-11-30-rnn-diseno.md`. Los valores de la sección B se implementan tal como están, cada uno explicado en el notebook.

| Punto | Resolución | Decidió |
|---|---|---|
| PD-1 Estado oculto y capas | (a) 1 capa, `hidden_size` = 32, igual en los tres tipos | usuario |
| PD-2 Dropout | (b) p = 0.3 sobre el último estado oculto, antes de la capa final | orquestador |
| PD-3 Learning rate | (a) 0.001 fijo en todas las corridas | orquestador |
| PD-4 Gradient clipping | (c) `max_norm=1.0` en los tres tipos, más una corrida de contraste de la RNN simple sin recorte (misma ventana que la configuración elegida, semilla 42, solo validación; no participa en la selección) | usuario |
| PD-5 Regla de selección | (b) Antes de mirar la rejilla se entrena la configuración de referencia **GRU con ventana 14** con semillas 42, 43 y 44 (la de semilla 42 es la misma corrida de la rejilla: 2 corridas extra). Margen = 2 × desviación estándar (ddof=1) de su val macro-F1. Conjunto candidato = corridas de la rejilla con val macro-F1 ≥ mejor − margen. Gana la ventana más corta; a igualdad, la de menos parámetros; a igualdad, la de mayor val macro-F1. La celda imprime desviación, margen, mejor valor, candidatas y elegida, y declara que el margen se estima con 3 semillas de una sola configuración | usuario |
| PD-6 Barajado | (a) Ventanas barajadas dentro de train con generador sembrado; validación y test en orden cronológico | orquestador |
| PD-7 Intervalos | (c) Bootstrap por bloques de 14 días sobre test, con la diferencia pareada contra la persistencia | orquestador |
| PD-8 Variables sesgadas | (c) Yeo-Johnson (`PowerTransformer`) ajustado solo con train en las columnas con abs(skewness) > 1 medido en train; después se estandariza | orquestador |

Preguntas abiertas resueltas: Q-1 sí, la frontera de las particiones va por la fecha del día que se predice; Q-2 ADR registrado; Q-3 el README se actualiza al final con los tres notebooks; Q-4 el notebook cita a Open-Meteo como fuente y declara que son datos de reanálisis (los términos de uso se verifican al redactar el README); Q-5 se mantiene `cuda → mps → cpu` y se declaran los tiempos.

## Ajustes de la segunda iteración (2026-11-30)
Decididos tras la primera ejecución. Detalle y porqué en `docs/decisions/2026-11-30-rnn-fuente-era5.md`. **Donde contradigan a lo anterior, mandan estos**; el resto de criterios e invariantes sigue vigente. Todas las cifras de datos que este spec citaba (tasas de lluvia, baselines del orquestador) eran de la fuente anterior y dejan de valer: el notebook cita solo las suyas.

- **G1-AC40 Fuente ERA5.** La URL de descarga es la misma más `&models=era5`:
  `https://archive-api.open-meteo.com/v1/archive?latitude=14.6349&longitude=-90.5069&start_date=2000-01-01&end_date=2025-12-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,relative_humidity_2m_mean,surface_pressure_mean&timezone=America%2FGuatemala&models=era5`. El archivo de caché lleva la fuente en el nombre. Asserts: 9,497 días, fechas consecutivas, 0 nulos en las 6 variables. Se imprimen las coordenadas y la elevación de la celda que devuelve la API.
- **G1-AC41 El salto como hallazgo del EDA.** Una subsección del EDA compara la fuente por defecto (`best_match`, misma URL sin `models`, descargada una vez y cacheada aparte) con ERA5: tabla y figura de la tasa anual de días con lluvia y del viento medio anual de ambas fuentes, **solo para años de train y validación (hasta 2022)**, con una lectura en lenguaje llano de qué pasó en 2017 y por qué se cambió de fuente. La fuente por defecto no se usa para nada más. Las cifras de la comprobación quedan así reproducibles dentro del notebook (ya no se citan cifras externas).
- **G1-AC42 Contraste de recorte de gradiente con ventana 30.** La corrida de contraste sin recorte es la RNN simple con ventana 30 y semilla 42 (no la ventana elegida), comparada con su par de la rejilla: curvas, norma máxima del gradiente y porcentaje de lotes recortados. No participa en la selección. Sustituye a la definición de PD-4 (c) de arriba.
- **G1-AC43 Transparencia.** La celda de transparencia y la sección de limitaciones declaran: (a) que una primera versión de este notebook se ejecutó completa con la fuente por defecto, incluida la evaluación en test (RNN simple con ventana 7: accuracy 0.769; persistencia 0.750); (b) que el cambio de fuente lo motivó el salto observado en train y validación, no esos resultados, y que no se cambió ninguna regla ni hiperparámetro; (c) que al validar la corrección el orquestador miró la tasa anual de lluvia de todos los años, incluidos los de test; (d) lo que ya exigía el spec sobre los baselines calculados de antemano, aclarando que eran de la fuente anterior.
- **G1-AC44 Sin arrastre de la versión anterior.** Ninguna cifra, lectura ni conclusión de la primera ejecución se conserva sin recalcular: tasas por partición, columnas transformadas, ruido y margen, rejilla, configuración elegida, semillas, test e intervalos salen de la nueva ejecución, y las lecturas se reescriben con esos números. No se da por hecho quién gana ni si se supera a la persistencia.
- Quedan aceptados tal como están los añadidos y definiciones de la primera iteración: comparación extra con la regresión logística, norma del gradiente por corrida, controles negativos de fuga, figura de calibración, y las épocas del año definidas con la tabla mensual de train (seca < 25% de días con lluvia, lluviosa > 50%, transición el resto), recalculadas con ERA5.

## Puntos de decisión abiertos

### A. Requieren decisión del usuario

**PD-1 Tamaño del estado oculto y número de capas**
- Concepto: el estado oculto es la "memoria" de la red: un vector de `H` números que se actualiza día a día; más `H` y más capas = más capacidad, pero más parámetros y más riesgo de sobreajuste. La señal aquí es débil y hay ≈ 7 mil muestras.
- Alternativas: (a) 1 capa, `H` = 32; (b) 1 capa, `H` = 64; (c) 2 capas apiladas (con `H` = 32); (d) `H` = 16.
- Recomendación: (a), igual en los tres tipos. Con 8 variables por día da ≈ 1.4 mil parámetros en la RNN simple, ≈ 4 mil en la GRU y ≈ 5.4 mil en la LSTM, pequeño frente a 7 mil muestras. Con 2 capas hay dropout interno y mucho más para entrenar; se puede dejar como mejora.

**PD-2 Dropout**
- Concepto: se "apagan" al azar neuronas durante el entrenamiento para que la red no dependa de unas pocas. En PyTorch el `dropout` de `nn.LSTM`/`nn.GRU`/`nn.RNN` solo actúa **entre capas**; con 1 capa no hace nada (avisa), así que se pone sobre el último estado antes de la capa final.
- Alternativas: (a) sin dropout; (b) p = 0.3 sobre el último estado antes de la capa final, igual en los tres; (c) p = 0.5; (d) dropout recurrente (no viene en PyTorch; habría que implementarlo).
- Recomendación: (b), como en el MLP y la CNN, igual en los tres tipos para que la comparación mida el tipo de celda.

**PD-3 Learning rate de Adam**
- Concepto: Adam ajusta el paso de cada peso por separado, por eso funciona razonablemente sin tocar casi nada; aun así el lr marca qué tan rápido (o inestable) aprende, y la RNN simple suele ser la más sensible.
- Alternativas: (a) 0.001 (valor por defecto de Adam) fijo para las 9 corridas; (b) 0.001 en la rejilla y, después de elegir, probar 0.0003 y 0.003 solo con la configuración elegida (2 corridas extra; se adopta uno solo si mejora el val macro-F1 por más del margen de PD-5); (c) rejilla completa con 3 lr (27 corridas).
- Recomendación: (a). Con Adam el lr importa menos que con SGD y evita triplicar la rejilla; (b) si se quiere ver el efecto.

**PD-4 Recorte de gradientes (gradient clipping)**
- Concepto: en una RNN el gradiente atraviesa muchos pasos de tiempo y puede explotar (pasos enormes) o desvanecerse (no aprende). Recortar su norma a un máximo evita lo primero; para lo segundo existen las compuertas de LSTM/GRU.
- Alternativas: (a) sin recorte; (b) `clip_grad_norm_` con `max_norm = 1.0` en los tres tipos; (c) (b) más una corrida de contraste de la RNN simple sin recorte (1 corrida extra, solo validación) para ver el efecto en las curvas.
- Recomendación: (c) por valor didáctico (el contraste con p = 0 del MLP funcionó igual); (b) si se quiere lo mínimo.

**PD-5 Regla de selección entre las 9 corridas y cómo relacionarla con el ruido**
- Concepto: dos corridas que difieren menos que lo que cambia el resultado al cambiar la semilla no son distinguibles; entonces conviene elegir la más simple. En el MLP se usó "a menos de 0.01 del mejor macro-F1, gana la de menos parámetros" y después se midió un ruido de ±0.013: el umbral quedó más chico que el ruido. Aquí el ruido todavía no se ha medido: con 1,096 días de validación y días de lluvia en rachas, mi estimación (a verificar, no un dato) es que el muestreo solo ya mueve el macro-F1 unas centésimas, y el del entrenamiento se suma; al comparar corridas sobre los mismos días parte de ese ruido es compartido. Además "menos parámetros" favorece siempre a la RNN simple (≈ 1×, GRU ≈ 3×, LSTM ≈ 4×).
- Alternativas: (a) umbral fijo 0.01 sobre las 9 corridas (una semilla cada una), desempate por ventana más corta y luego menos parámetros; se declara que el umbral puede estar por debajo del ruido; (b) antes de elegir, entrenar con 3 semillas una configuración de referencia fijada de antemano (p. ej. LSTM con ventana 14; +2 corridas) y usar como margen la desviación o el rango medido; mismo desempate; (c) 3 semillas en las 9 celdas (27 corridas), comparar promedios y usar la desviación medida como margen (cambia el "9 entrenamientos" acordado, por eso va solo como alternativa); (d) el máximo sin desempate.
- Recomendación: (b). Cuesta 2 corridas, el margen sale de datos y no de una cifra arrastrada del MLP, y mantiene la rejilla de 9 acordada. Si el tiempo cabe, (c) es lo más limpio. Cualquiera sea la elección, el modelo reportado es la elegida con semilla 42 y la lectura entre tipos dice cuántas semillas la respaldan.

**PD-6 ¿Barajar las ventanas dentro de train?**
- Concepto: la prohibición de barajar (R03) es **entre** particiones: val y test van después de train en el tiempo. Dentro de train, cada ventana es una muestra independiente (la red arranca con memoria en cero en cada una), así que mezclar el orden de las muestras en cada época solo reparte mejor los casos en los lotes; no filtra el futuro porque cada ventana ya contiene solo su pasado.
- Alternativas: (a) barajar train en cada época con generador sembrado; (b) orden cronológico (lotes de días seguidos, de una misma estación del año, lo que puede sesgar cada paso de gradiente); (c) "stateful": pasar el estado oculto de un lote al siguiente (no se adapta a ventanas independientes y rompe INV-7).
- Recomendación: (a). Val y test siempre en orden cronológico (necesario para la gráfica de probabilidad en el tiempo).

**PD-7 Intervalos de incertidumbre sobre test**
- Concepto: con 1,096 días de test, una diferencia pequeña entre modelos puede ser suerte de qué días tocaron. Un bootstrap común remuestrea días sueltos y supone que son independientes; pero la lluvia viene en rachas y eso hace los intervalos demasiado angostos. El bootstrap por bloques remuestrea tramos de días seguidos.
- Alternativas: (a) sin intervalos, solo desviación entre semillas; (b) bootstrap común de días (1,000 remuestreos); (c) bootstrap por bloques (bloques de 14 días, 1,000 remuestreos, semilla fija) y diferencia pareada con la persistencia; (d) (c) con otros largos de bloque para ver la sensibilidad.
- Recomendación: (c), solo con numpy; el intervalo que importa es el de la diferencia modelo − persistencia, y se declara que cubre el muestreo de test y no el entrenamiento ni el cambio de distribución.

**PD-8 Tratamiento de variables sesgadas antes de estandarizar** (el sesgo real se mide en el EDA; aún no hay cifras)
- Concepto: `precipitation_sum` suele tener muchos ceros y una cola larga (unos pocos días de lluvia muy fuerte): estandarizar solo la recentra y esos días quedan como valores gigantes. El logaritmo o una transformación de potencia la "aplana". La forma exacta se confirma en el EDA.
- Alternativas: (a) solo estandarizar (como el MLP en su versión inicial); (b) `log1p` solo en la precipitación y luego estandarizar; (c) la regla del MLP: Yeo-Johnson (`PowerTransformer`) ajustado solo con train sobre las columnas con |skewness| > 1 medido en train, y luego estandarizar.
- Recomendación: (c): reusa una regla ya aprobada, se fija antes de ver resultados y no escoge columnas a mano; (b) si se prefiere lo más simple de explicar. Lleva INV-5. Aviso: el cambio no se evalúa en test.

### B. Valores por defecto que basta con explicar
Se implementan así salvo que el usuario diga otra cosa; cada uno lleva su celda **Decisión / Por qué / Alternativa** y su explicación llana.

| ID | Valor por defecto | Alternativas | Concepto en lenguaje llano |
|---|---|---|---|
| PD-9 | Batch size 64 | 32, 128 | Cuántas ventanas se miran antes de corregir los pesos |
| PD-10 | `max_epochs` 100, paciencia 10, mejora mínima 0 | 50/5, 200/20 | Tope de pasadas y cuántas se espera sin mejorar antes de volver al mejor checkpoint |
| PD-11 | Adam con betas por defecto, `weight_decay=0` explícito, sin scheduler | AdamW, cosine | Adam recuerda la dirección y el tamaño típico de cada gradiente; lr constante evita otro hiperparámetro |
| PD-12 | Cabeza: último estado oculto de la última capa, luego dropout, `Linear(H, 1)` y un logit; `BCEWithLogitsLoss`; el sigmoide solo al evaluar; umbral 0.5 | promedio de todos los estados; atención | La red resume la ventana en el estado del último día y de ahí sale una probabilidad |
| PD-13 | Módulos nativos `nn.RNN` (tanh), `nn.LSTM`, `nn.GRU` con `batch_first=True` y estado inicial en cero por ventana | celda RNN escrita a mano (ejercicio didáctico, sin cambiar resultados); ReLU en la RNN | Los módulos hacen el mismo cálculo que la fórmula; el loop de entrenamiento sí es manual |
| PD-14 | Mismo `hidden_size`, capas, dropout y cabeza en los tres tipos (lo acordado: "misma configuración"); los parámetros difieren y se imprimen | igualar el número de parámetros (distinto `H` por tipo) | LSTM tiene cuatro juegos de pesos, GRU tres y RNN uno: más pesos no es lo mismo que mejor |
| PD-15 | Las tres ventanas entrenan con los mismos objetivos de train (desde 2000-01-31: 7,275 muestras) | cada ventana con todas las suyas (`7,305 − L`) | Así la diferencia entre ventanas no viene de entrenar con días distintos; val y test ya son iguales |
| PD-16 | EDA solo con train (y val para comparar períodos); test aparece en la sección 6 (excepción de INV-1) | EDA con toda la serie | Mirar descriptivos no entrena, pero respeta R04 y evita decidir viendo test |
| PD-17 | Época del año: seno y coseno de `2π·día_del_año/365.25` por cada día de la ventana; sin estandarizar (ya van en [−1, 1]) | un solo `sin`; día del año normalizado; mes one-hot | Seno y coseno juntos hacen que el 31 de diciembre quede junto al 1 de enero |
| PD-18 | `precip ≥ 1.0` mm cuenta como lluvia (1.0 exacto es lluvia) | `> 1.0`; 0.1 mm | El umbral define qué es "llover": las lloviznas por debajo de 1 mm no cuentan |
| PD-19 | Climatología: P(lluvia dado el mes del día objetivo) con train, predice lluvia si ≥ 0.5 | mes del día actual; por día del año | Es "lo que suele llover ese mes", sin mirar a ayer |
| PD-20 | Regresión logística de scikit-learn con parámetros por defecto, `max_iter` suficiente, sobre las 8 variables del último día (incluye la lluvia de hoy y la época) | con la ventana aplanada | Un punto de comparación lineal sencillo, no un competidor optimizado |
| PD-21 | Caché: JSON en `data/` con la URL guardada; descarga con `urllib` y un User-Agent genérico; un solo intento con error claro | `requests` (dependencia nueva); reintentos | Se descarga una vez para que el notebook sea reproducible aunque la API cambie |
| PD-22 | Rejillas de ejemplos: 8 aciertos al azar (semilla) y de fallos las 4 falsas alarmas y las 4 lluvias no detectadas de mayor confianza | al azar en ambos; menor confianza | Los fallos "muy seguros" dicen más de qué confunde el modelo |
| PD-23 | Matriz de confusión en conteos y normalizada por fila | solo una | Conteos muestran volumen; la normalizada, el recall por clase |
| PD-24 | No se reentrena con train+val; se evalúa el checkpoint elegido | reentrenar con train+val | Reentrenar usa más datos pero ya no hay checkpoint validado |
| PD-25 | Épocas seca/lluviosa/transición en el análisis de errores: se definen con la tabla mensual de train (meses con ≥ 0.5 de lluvia = lluviosa) y se imprimen | por mes, o fija mayo–octubre | Agrupar meses da más días por grupo y menos ruido que mirarlos uno a uno |

## Riesgos
- **Ninguna red supera a la persistencia** (hipótesis, no medida: la lluvia viene en rachas): es un resultado válido si se analiza (`REVIEW.md`: no marcar accuracy "bajo"); el riesgo es la tentación de cambiar el diseño tras ver test. Se evita con INV-13 y G1-AC26; la lectura se escribe igual en los dos casos.
- **Cambio de distribución** (46.0% de lluvia en test): puede bajar el recall de lluvia aunque el modelo sea bueno; se analiza sin corregir (G1-AC32).
- **Fuga temporal** (barajar entre particiones, normalizar con todo, ventanas que miran el futuro, desfase de un día entre ventana y etiqueta): cubierta por INV-2 a INV-5 y las dos propiedades de perturbar el futuro (INV-4 a y b). La frontera por fecha del objetivo evita que la etiqueta de una partición caiga en otra (Q-1).
- **Ruido de las comparaciones** (estimación, no medida): una semilla por celda de la rejilla, 1,096 días de validación con dependencia temporal y 3 semillas solo en la final; diferencias pequeñas de macro-F1 pueden ser ruido (en el MLP el ruido entre semillas fue ±0.013). PD-5 y G1-AC25 lo tratan; la lectura RNN vs. LSTM vs. GRU declara cuántas semillas la respaldan.
- **API caída o datos que cambian**: Open-Meteo puede reprocesar el archivo o no responder; el caché y INV-1 convierten eso en un error explícito en lugar de resultados distintos sin aviso. Quien lo ejecute por primera vez necesita red.
- **No determinismo en MPS/CUDA**: pequeñas variaciones entre ejecuciones y entre dispositivos; los asserts de igualdad llevan tolerancia. Se declara.
- **Test de 3 años**: pocos regímenes de lluvia (p. ej. el efecto de un año seco o húmedo); los intervalos cubren solo el muestreo. Se declara.
- **Datos de reanálisis**: la "lluvia" es modelada para una celda a 1,493 m de elevación; no equivale a lo que cae en una estación; se declara como limitación.
- **RNN simple sin aprender**: puede estancarse (gradientes que se desvanecen) y parecer "peor" por razones de optimización, no de capacidad; la lectura lo separa citando curvas y, si se aprueba PD-4 (c), el contraste con y sin recorte.
- **Tamaño del `.ipynb`**: 9 curvas, rejillas de ejemplos y paneles anuales; una figura por visualización, ≤ 100 dpi (G1-AC6).
- **Uso de test para escoger qué mostrar**: los días de las rejillas (PD-22) se eligen con test después de congelar el modelo; no cuenta como ajuste, pero se dice.
- **Licencia/atribución de Open-Meteo**: no verificable desde el repo (Q-4).

## Preguntas abiertas
- **Q-1** La frontera de partición va por la **fecha del objetivo** (adoptada en este spec: evita que la etiqueta de la última muestra de train sea el 2020-01-01 y la de val el 2023-01-01, y deja val/test idénticos para las 3 ventanas). Los conteos pasan a train `7,305 − L` (o 7,275 con PD-15), val 1,096, test 1,096; los del orquestador (7,305 / 1,096 / 1,095) indexaban por el día de entrada. Las cifras de los baselines de test del orquestador (0.750 / 0.728 / 0.646) pueden cambiar en la tercera cifra con la nueva frontera. ¿Se confirma? Recomendación: sí.
- **Q-2** ¿Se registra un ADR `docs/decisions/<fecha>-rnn-diseno.md` con las decisiones del orquestador (frontera por objetivo, definiciones de las baselines, selección, intervalos) y las que el usuario resuelva (PD-1 a PD-8) antes de implementar, más la declaración de los baselines de test conocidos de antemano? Recomendación: sí, como en la CNN (este spec no lo crea).
- **Q-3** El `README.md` dice "LSTM/GRU" para `03_RNN.ipynb` y la comparación incluye la RNN simple. ¿Se actualiza al final con los tres notebooks (como la Q-1 de la CNN)? Recomendación: sí.
- **Q-4** Atribución y términos de uso de Open-Meteo (el notebook cita la fuente; la licencia de los datos y las condiciones de uso no se pueden verificar desde el repo): ¿hay que mencionarla en README y notebook? Recomendación: citar la fuente y confirmar los términos en su página antes de entregar.
- **Q-5** Dispositivo: `REVIEW.md` R05 y `CLAUDE.md` fijan `cuda → mps → cpu`; en el MLP la CPU fue más rápida que MPS para redes pequeñas. ¿Se mantiene la regla aunque MPS sea más lento, o se aprueba un cambio (PR aparte sobre `REVIEW.md`/`CLAUDE.md`)? Recomendación: mantener la regla y declarar los tiempos medidos; solo cambiar la regla si el tiempo total resulta incómodo.
