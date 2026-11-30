# RNN: ¿llueve mañana en Ciudad de Guatemala? con datos de Open-Meteo

- **Estado**: Aceptada; la fuente de datos (modelo por defecto de la API) fue reemplazada por [2026-11-30-rnn-fuente-era5.md](./2026-11-30-rnn-fuente-era5.md)
- **Fecha**: 2026-11-27
- **Feature / PR**: 03-rnn
- **Decidió**: usuario

## Contexto
El enunciado pide una RNN/LSTM/GRU sobre datos secuenciales y valora la originalidad del dataset (10 puntos), incluyendo armarlo desde APIs públicas.

## Decisión
Armar un dataset propio con la API de archivo de Open-Meteo (sin API key): clima diario de Ciudad de Guatemala 2000–2025 (9,497 días, 6 variables, sin nulos). Tarea: clasificación binaria, lluvia ≥ 1 mm al día siguiente (34.6% de positivos).

## Por qué
- Dataset propio y local: máxima originalidad.
- Como clasificación permite matriz de confusión y aciertos/errores; como regresión de temperatura, el baseline de persistencia sería casi imbatible en clima tropical.

## Alternativas descartadas
- Reseñas de Amazon en español — dataset retirado por Amazon, mirror sin licencia.
- Tweets en español — 1,839 ejemplos, insuficiente para una LSTM desde cero.
- Temperatura máxima (regresión) o multi-tarea — sin matriz de confusión o más complejidad.

## Consecuencias
- División **temporal** obligatoria (sin barajar): train = años antiguos, test = años recientes.
- Son datos de reanálisis (modelados), no de estación física; se declara como limitación.
- Hay que comparar contra baselines de persistencia y de climatología por mes.
