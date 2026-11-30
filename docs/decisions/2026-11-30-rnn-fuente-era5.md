# RNN: usar ERA5 como única fuente de datos

- **Estado**: Aceptada. Reemplaza la fuente de datos de [2026-11-27-rnn-lluvia-guatemala.md](./2026-11-27-rnn-lluvia-guatemala.md) (la tarea y el resto siguen vigentes).
- **Fecha**: 2026-11-30
- **Feature / PR**: 03-rnn
- **Decidió**: usuario

## Contexto
La API de archivo de Open-Meteo, si no se le indica un modelo (`best_match`), combina fuentes distintas según el año. En Ciudad de Guatemala eso produce un salto artificial entre 2016 y 2017 en varias variables a la vez:

| Año | Días con lluvia, `best_match` | Días con lluvia, ERA5 | Viento medio, `best_match` | Viento medio, ERA5 |
|---|---|---|---|---|
| 2016 | 17% | 17% | 12.0 km/h | 12.0 km/h |
| 2017 | 53% | 28% | 17.6 km/h | 11.4 km/h |
| 2020 | 58% | 30% | 17.6 km/h | 11.4 km/h |

Con `best_match`, train (2000–2019) tenía 29% de días con lluvia, validación 58% y test 46%: el modelo entrenaba sobre todo con un régimen y se evaluaba con otro. La primera versión del notebook se ejecutó completa con esos datos.

## Decisión
Pedir a la API un solo modelo, `models=era5`, para todo 2000–2025. El notebook muestra el salto como hallazgo del EDA comparando ambas fuentes.

## Por qué
- ERA5 es coherente los 26 años (17–35% de días con lluvia por año, viento ~11–12 km/h), trae las 6 variables y no tiene nulos (verificado).
- Corrige la causa en lugar de describirla: con dos regímenes mezclados, los resultados hablan más del cambio de fuente que de predecir lluvia.
- El hallazgo, documentado, es parte de construir un dataset propio.

## Alternativas descartadas
- Dejar `best_match` y declararlo como limitación — sin trabajo extra, pero invalida la lectura de los resultados.
- Usar solo 2017 en adelante (modelo más fino, ~9 km) — unos 3,300 días: muy poco para entrenar, validar y evaluar.
- ERA5-Land — en esta ubicación no devuelve precipitación, viento ni presión diarios.
- Agregar una variable que marque el régimen — parche que deja el salto en los datos.

## Consecuencias
- Cambian todos los números; la clase "lluvia" pasa a ser más minoritaria (~26% de los días).
- La celda de ERA5 es más gruesa (~28 km, centrada en 14.75°N, −90.50°E) que la de `best_match`.
- Transparencia: la primera versión se ejecutó completa con `best_match`, incluida la evaluación en test (RNN simple con ventana 7: accuracy 0.769 frente a 0.750 de la persistencia, diferencia dentro del ruido). El cambio de fuente lo motivó el salto visto en train y validación, no esos resultados, y no se cambia ninguna regla ni hiperparámetro. Además, al validar la corrección se miró la tasa anual de lluvia de todos los años, incluidos los de test. El notebook lo declara.
- La descripción inicial de "en test llueve más que en el histórico" como cambio en el tiempo era incorrecta: era el cambio de modelo.
