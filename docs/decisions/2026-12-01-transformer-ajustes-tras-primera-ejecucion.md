# Transformer: ajustes tras la primera ejecución

- **Estado**: Aceptada. Reemplaza un punto de [2026-12-01-transformer-diseno.md](./2026-12-01-transformer-diseno.md): el umbral del alfabeto (98% → 99%).
- **Fecha**: 2026-12-01
- **Feature / PR**: 04-transformer
- **Decidió**: usuario (alfabeto y ablación); implementador y orquestador (los puntos de la sección "Decisiones que no tomó el usuario", explicadas al usuario)

## Contexto
La primera versión completa de `04_Transformer.ipynb` (sin commit; ejecutada cuatro veces desde un kernel limpio, con cifras idénticas en las cuatro según la comparación línea por línea de sus salidas de texto) dejó estos hechos medidos:

- **Alfabeto de 92 caracteres.** La regla "menor conjunto que cubre el 98% de los caracteres de los pares de train" dio 92 (cobertura 98.010%), no los ~100 que anticipaba el diseño (esa cifra se había contado sobre el dataset completo). Quedaban fuera la ñ (puesto ~102) y la X mayúscula, entraban 6 letras cirílicas y se excluía el 8.8% de los pares (8,530 de 97,115). Los pares con ñ son 317 (0.33%): 41 de tango y 36 de salsa.
- **Tiempo.** Un entrenamiento de 6,000 pasos tarda entre 126 y 159 s en MPS y la parada temprana no se activó. Con 3 semillas con positional encoding y 1 sin él, el notebook completo tardó entre 573 y 607 s; con 3 + 3 serían unos 14 minutos solo de entrenamiento.
- **Ablación.** Sin positional encoding la val loss fue 1.8880 frente a 1.7971 con él (semilla 42): +0.0909 nats, con un ruido entre las 3 semillas con positional encoding de 0.0030 (2 desviaciones). Las dos variantes no arrancan con los mismos pesos iniciales: crear la tabla de posiciones consume números al azar.
- **Esa versión ya evaluó test** (una vez por ejecución, cuatro en total): mini-GPT 1.7830 nats frente a 2.3336 de la interpolación de n-gramas.

## Decisión
1. **Alfabeto con umbral de 99%** (usuario). La regla sigue siendo "el menor conjunto de caracteres, por frecuencia en los pares de train, que cubre al menos el umbral"; solo cambia el umbral. Medido antes de reejecutar: 193 caracteres (cobertura 99.003%), con la ñ y la X dentro; se excluye el 5.8% de los pares (5,593) y quedan 91,522.
2. **Ablación con 3 + 1 semillas y texto corregido** (usuario). No se reejecuta por esto. El texto deja de llamar "pareada" a la diferencia y dice que el ruido de la variante sin positional encoding no se midió.
3. **Transparencia.** El notebook declara: que el umbral se cambió de 98% a 99% después de una primera versión que ya había evaluado test; cuántas veces se ejecutó el notebook completo; y que una prueba de depuración leyó por error las etiquetas de género de 16 filas de test para rotular una figura, sin calcular nada con ellas.

## Por qué
- El usuario prefirió no perder la ñ en un modelo que genera títulos de salsa, reggaeton y tango, y hacerlo con una regla y no agregando letras a mano.
- El cambio de umbral no lo motivó ninguna cifra de test: lo motivó ver qué caracteres dejaba fuera el alfabeto, que se calcula solo con train. Aun así, test se vuelve a evaluar después de un cambio de diseño, y eso se declara.
- El ruido entre semillas ya incluye arrancar con pesos iniciales distintos, así que esa diferencia no explica un efecto 30 veces mayor que el ruido. Reejecutar con 3 + 3 llevaría el notebook a unos 15 minutos.

## Alternativas descartadas
- Mantener 92 caracteres y declararlo — era la recomendación del orquestador (regla fijada antes de ver resultados, sin reejecutar); el usuario prefirió recuperar la ñ.
- Regla del 98% más ñ, Ñ, ¿ y ¡ agregadas a mano — excepción fuera de la regla.
- Reejecutar la ablación con 3 + 3 semillas y pesos iniciales iguales — diferencia pareada real, pero ~15 minutos por ejecución.
- 3 + 1 igualando los pesos iniciales — obliga a reejecutar y sigue siendo una sola semilla sin positional encoding.

## Decisiones que no tomó el usuario
Las fijó el implementador antes de ejecutar (o el orquestador en el encargo) y están marcadas en el notebook con su alternativa:

- **Los n-gramas leen la marca de género como contexto**, igual que el modelo. Alternativa: un inicio genérico. Se eligió porque hace más fuerte al baseline.
- **Unigramas suavizados con add-k** (k elegido con validación). Con la exclusión por alfabeto quedan caracteres del alfabeto sin ningún ejemplo en train y, sin suavizar, la loss de validación sale infinita.
- **Género barajado por intercambios.** Repetir la permutación completa hasta que ningún par conserve su género prácticamente no termina (quedan decenas de coincidencias por permutación); se intercambian solo los que coinciden y un assert verifica que no queda ninguno.
- **El alfabeto se cuenta sobre pares de train**, como dice el spec, no sobre títulos distintos.
- **"Supera el ruido"** = más de 2 desviaciones muestrales (n − 1) entre semillas, la misma regla de la RNN.
- **Trigramas en común contados como conjunto** en la preselección de candidatos para la distancia de edición.
- **Curva de train medida en modo eval** sobre una submuestra fija de train del tamaño de validación.
- **La regla "paréntesis sin cerrar"** de los ejemplos "malos" mira solo `(`.
- **Semillas 3 + 1**: la alternativa prevista en el spec cuando 3 + 3 no cabe en ~10 minutos.
- **Implementador `implementer-opus`**, voz impersonal y sin códigos internos del spec en el notebook (orquestador).

## Consecuencias
- El notebook se regenera y se reejecuta; todas las cifras cambian y las lecturas se reescriben a partir de las salidas nuevas.
- La tabla de embeddings y la capa de salida crecen (193 caracteres en vez de 92); 52 caracteres del alfabeto aparecen menos de 100 veces en train y 15 no tienen ningún ejemplo tras la exclusión.
- La parte del diseño que descartaba "ampliar el alfabeto" queda reemplazada: entran letras cirílicas, kana y algunos caracteres chinos frecuentes, con pocos ejemplos cada uno.
