# REVIEW.md

Reglas de revisión de este repositorio. `spec-reviewer` lee este archivo **desde la rama por defecto** (`origin/main`), nunca desde el branch que está revisando. Los cambios a este archivo van en su propio PR y requieren aprobación humana.

## Enfoque
Lo que más importa revisar, en orden:
1. Que el modelo no vea el conjunto de test antes de la evaluación final (fugas de datos).
2. Que el notebook se pueda reproducir de principio a fin y traiga todo lo que exige la rúbrica.
3. Que cada decisión de diseño esté explicada con su alternativa.

Qué **no** marcar como hallazgo: estilo de código, nombres de variables, elección de colores en gráficas, accuracy "bajo" si está analizado honestamente.

## Checklist por triggers

| ID | Trigger (detectable en el diff) | Qué verificar | Origen |
|---|---|---|---|
| R01 | Cambia un `.ipynb` | Tiene salidas guardadas, sin celdas con error y con contadores de ejecución en orden (ejecutado de arriba abajo desde kernel limpio) | Enunciado: entregable leído en GitHub |
| R02 | Código que ajusta un scaler, encoder, vocabulario o estadísticas de normalización | Se ajusta **solo con train** y se aplica a val/test | Enunciado: "no normalizar", "dividir mal" |
| R03 | Código que divide los datos | Hay train/val/test; estratificado en clasificación; **temporal sin barajar** en series de tiempo; sin duplicados entre particiones | Enunciado: "dividir mal train/val/test" |
| R04 | Código que usa el conjunto de test | Test solo aparece en la evaluación final: no en early stopping, selección de modelo ni ajuste de hiperparámetros | Enunciado: "entrenar con el conjunto de test" |
| R05 | Código de entrenamiento | Semillas fijas (`random`, `numpy`, `torch`); dispositivo `cuda → mps → cpu`; se guarda el mejor checkpoint según validación | Enunciado: "no fijar random seeds", "guardar checkpoints" |
| R06 | Se agrega o cambia un modelo | Hay comparación contra un baseline y están las visualizaciones obligatorias: curvas de loss train/val, métricas, matriz de confusión, ejemplos del dataset, predicciones correctas e incorrectas, resumen de arquitectura. La matriz de confusión aplica solo a tareas de clasificación: en una tarea de generación se sustituye por la comparación de loss contra baselines y por ejemplos generados elegidos con una regla fijada de antemano | Enunciado: visualizaciones obligatorias |
| R07 | Código que carga datos | Se descargan de una fuente pública sin credenciales; no se versionan datos, checkpoints ni llaves | Decisión de entorno |
| R08 | Celdas markdown de modelo, entrenamiento o preprocesamiento | Cada decisión de diseño dice qué se eligió, por qué y cuál era la alternativa, en español | Requisito del usuario |
| R09 | Uso de pesos pre-entrenados | El notebook dice explícitamente qué parte es pre-entrenada y qué se implementó | Enunciado: FAQ de transfer learning |
| R10 | Cambia `README.md` o una celda markdown de lectura, análisis o conclusiones | Cada cifra y cada afirmación de resultado se rastrea a una salida guardada (o a `docs/decisions/` si es historia del proyecto); no se declara ganador si el intervalo de la diferencia incluye 0; se dice si la comparación es de validación o de test y con cuántas semillas; ningún "siempre", "todos" o "ninguno" que una salida contradiga | PR #3 (ronda 1 rechazada) y PR #5 (rondas 1 y 2 rechazadas) |
| R11 | Cambia `README.md` | El cambio pasó por revisión contra las salidas de los notebooks antes del merge, aunque sea solo documentación; el veredicto y su SHA figuran en el PR | PR #4 (mergeado sin revisión; corregido en PR #5) |

## Historial de poda
- (sin podas)
