# RNN: diseño del modelo y de los experimentos

- **Estado**: Aceptada
- **Fecha**: 2026-11-30
- **Feature / PR**: 03-rnn
- **Decidió**: usuario (las marcadas "orquestador" las tomó el flujo y se le explicaron)

## Contexto
Tarea: predecir si lloverá mañana en Ciudad de Guatemala con el clima diario de Open-Meteo (2000–2025). La lluvia es muy estacional (8–10% de los días de diciembre a marzo, 68–70% en junio y septiembre) y la persistencia ("mañana igual que hoy") es un baseline fuerte. En el MLP, el margen fijo de 0.01 para elegir modelo resultó menor que el ruido entre semillas (±0.013).

## Decisión
- **Tipo de red**: comparar RNN simple, LSTM y GRU con la misma configuración.
- **Ventana**: comparar 7, 14 y 30 días (rejilla 3×3, semilla 42).
- **Variables**: las 6 del clima más la época del año (seno y coseno del día del año).
- **Optimizador**: Adam.
- **Tamaño**: 1 capa recurrente con estado oculto de 32.
- **Gradient clipping**: sí (`max_norm=1.0`) en los tres tipos, más una corrida de la RNN simple sin recorte como contraste.
- **Regla de selección**: medir primero el ruido con 3 semillas de una configuración de referencia (GRU, ventana 14) y usar como margen dos veces esa desviación; entre las corridas dentro del margen del mejor macro-F1 de validación gana la ventana más corta y, a igualdad, la red con menos parámetros.
- **Extra (Transformer)**: se decide al cerrar este notebook.
- **Orquestador — partición**: temporal sin barajar y definida por la fecha del día que se predice: train hasta 2019, validación 2020–2022, test 2023–2025.
- **Orquestador — etiqueta y decisión**: lluvia = 1.0 mm o más; se predice lluvia si la probabilidad supera 0.5.
- **Orquestador — dropout**: 0.3 antes de la capa final.
- **Orquestador — learning rate**: 0.001 fijo.
- **Orquestador — barajado**: las ventanas se barajan dentro de train; validación y test van en orden cronológico.
- **Orquestador — variables sesgadas**: Yeo-Johnson ajustado solo con train en las columnas con |skewness| > 1, como en el MLP.
- **Orquestador — incertidumbre**: 3 semillas en la configuración final e intervalos por bootstrap de bloques de 14 días, con la diferencia pareada contra la persistencia.
- **Orquestador — baselines**: persistencia, climatología por mes y regresión logística con el último día.
- **Orquestador — capas recurrentes**: los módulos de PyTorch (`nn.RNN`, `nn.LSTM`, `nn.GRU`), con loop de entrenamiento manual.

## Por qué
- Comparar los tres tipos muestra con datos por qué existen LSTM y GRU; el enunciado menciona los tres y cada entrenamiento tarda segundos.
- La ventana responde cuánta historia sirve de verdad; elegirla a mano sería adivinar.
- La época del año es información gratuita y decisiva en un clima con estación seca y lluviosa.
- Adam es el estándar en redes recurrentes, cuyos gradientes son inestables; además permite contrastar con el SGD de los otros dos notebooks.
- Una red pequeña (unos miles de parámetros) para ~7,300 días reduce el riesgo de memorizar.
- El contraste sin recorte deja ver el problema del gradiente en lugar de afirmarlo.
- Medir el ruido antes de elegir corrige lo que pasó en el MLP: el margen sale de los datos y no de un número fijo.
- La frontera por fecha objetivo evita que una muestra de train tenga como etiqueta un día de validación.
- Barajar dentro de train no es fuga: lo prohibido es mezclar días entre particiones.
- La lluvia viene en rachas; remuestrear días sueltos daría intervalos demasiado angostos.

## Alternativas descartadas
- Solo LSTM o solo GRU; ventana fija de 14 o 30 — sin evidencia de la elección.
- Solo las 6 variables, o pedir más a la API — pierde la estacionalidad, o exige volver a explorar datos.
- SGD con momentum — consistente con los otros notebooks, pero exige buscar learning rate y converge lento en RNN.
- Estado oculto de 64 o 2 capas — más capacidad de la necesaria para 8 variables por día.
- Sin clipping, o clipping sin contraste — riesgo de inestabilidad, o sin evidencia del efecto.
- Margen fijo de 0.01, o el máximo sin desempate — ya se vio que puede ser menor que el ruido.
- Tres semillas en las 9 celdas de la rejilla — 27 corridas.
- División por año del día "hoy" — dejaba dos etiquetas en la partición equivocada.

## Consecuencias
- 14 entrenamientos: 9 de la rejilla, 2 semillas extra de la referencia, 1 contraste sin recorte y hasta 2 semillas extra de la configuración final.
- La regla "menos parámetros" favorece a la RNN simple (la GRU tiene unas 3 veces y la LSTM unas 4 veces sus parámetros); por eso va después de la ventana y se declara.
- El margen se estima con solo 3 semillas de una configuración: es una estimación gruesa y se declara.
- Durante la exploración ya se calcularon sobre el período de test los baselines triviales (persistencia ≈ 0.75 de accuracy) y la tasa de lluvia (46%): no motivaron ninguna elección, pero el número a superar se conoce de antemano y el notebook lo declara.
- En el período de test llueve más que en el histórico (46% frente a 34.6%): hay cambio de distribución que afecta a la lectura de los resultados.
