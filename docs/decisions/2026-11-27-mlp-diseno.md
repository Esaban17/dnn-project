# MLP: diseño del modelo y de los experimentos

- **Estado**: Aceptada; criterio de selección, desbalance, variables sesgadas y limpieza reemplazados por [2026-11-28-mlp-ajustes-tras-primera-ejecucion.md](./2026-11-28-mlp-ajustes-tras-primera-ejecucion.md)
- **Fecha**: 2026-11-27
- **Feature / PR**: 01-mlp
- **Decidió**: usuario (las marcadas "orquestador" las tomó el flujo y se le explicaron)

## Contexto
Con el caso de uso fijado (género musical con Spotify), faltaba decidir qué géneros, qué red, cómo regularizarla, cómo optimizarla y cómo comparar alternativas. Se midieron cuatro listas de 10 géneros con una regresión logística como baseline lineal.

## Decisión
- **Géneros (lista "C mixta")**: salsa, reggaeton, tango, classical, heavy-metal, hip-hop, jazz, techno, country, k-pop. 7,813 canciones tras limpiar; baseline lineal 63%.
- **Arquitectura**: comparar tres tamaños — (32), (128→64), (512→256→128) — con ReLU.
- **Regularización**: dropout 0.3 tras cada ReLU oculta, igual en los tres tamaños, más early stopping. Una corrida extra de la red ganadora sin dropout como contraste.
- **Optimizador**: SGD con momentum.
- **Experimentos**: rejilla completa 3 tamaños × 3 learning rates (0.001, 0.01, 0.1) = 9 corridas con semilla 42. La ganadora se repite con 3 semillas (42, 43, 44) y se reporta promedio y desviación.
- **Desbalance** (467 a 986 canciones por género): no se corrige; se vigila con macro-F1 y recall por género.
- **Orquestador — criterio de "mejor"**: early stopping y checkpoint por loss de validación; comparación entre corridas por macro-F1 de validación.
- **Orquestador — variables sesgadas**: solo estandarización; el EDA mide el sesgo y, si es fuerte, se vuelve a consultar al usuario.
- **Orquestador — limpieza**: se elimina una canción solo si aparece en más de uno de los 10 géneros elegidos.
- **Orquestador — test y semillas**: el modelo reportado es el de semilla 42, fijado de antemano; las otras dos semillas solo informan estabilidad, nunca se elige entre ellas con test.

## Por qué
- La lista C tiene géneros reconocibles y con presencia latina, y un baseline de 63% deja margen para ver qué aportan las capas ocultas.
- Tres tamaños muestran underfitting y overfitting con evidencia, y el entrenamiento tarda segundos.
- El contraste sin dropout deja ver su efecto en las curvas en lugar de afirmarlo.
- El mejor learning rate depende del tamaño de la red, por eso rejilla completa y no búsqueda secuencial.
- Tres semillas en la ganadora dicen si el resultado final es estable sin triplicar toda la rejilla.
- Un desbalance de 2 a 1 es moderado; corregirlo agrega una técnica más sin evidencia de que haga falta.
- El loss de validación cambia aunque ninguna predicción cambie de clase, así que es mejor señal para parar; macro-F1 es lo que de verdad importa para comparar.

## Alternativas descartadas
- Lista D "por datos" (baseline 82%) — géneros raros (comedy, sleep, study) y poco margen de mejora.
- Lista B "latina" (baseline 50%) — `latin` es casi inseparable (F1 0.04).
- Adam — era la recomendación (converge casi sin ajustar); el usuario prefirió SGD con momentum, lo que obliga a buscar el learning rate.
- Weight decay y batch normalization — se solapan con dropout o aportan poco en una red de 2-3 capas.
- Pesos por clase o submuestreo a 467 — complejidad sin necesidad, o pérdida del 40% de los datos.
- Una sola semilla, o tres en toda la rejilla — poca evidencia de estabilidad, o 27 corridas.
- Eliminar toda canción con más de un género en el dataset completo — dejaba el reggaetón con 71 canciones.

## Consecuencias
- 12 corridas en total (9 + 2 semillas extra + 1 sin dropout).
- Con SGD, lr 0.1 puede divergir y lr 0.001 puede no converger en 200 épocas: se documenta, no se oculta.
- Quitar canciones multi-género deja los casos fáciles: sesgo optimista que se declara como limitación.
- Si el recall de jazz sale muy bajo, los pesos por clase se discuten como mejora.
