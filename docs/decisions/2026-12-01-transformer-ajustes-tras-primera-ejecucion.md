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
- La tabla de embeddings y la capa de salida crecen (193 caracteres en vez de 92). Contando antes de la exclusión, 52 caracteres del alfabeto aparecen menos de 100 veces en los pares de train; después de la exclusión son 98 (83 con 1 a 99 apariciones y 15 sin ningún ejemplo).
- La parte del diseño que descartaba "ampliar el alfabeto" queda reemplazada: entran letras cirílicas, kana y algunos caracteres chinos frecuentes, con pocos ejemplos cada uno.

## Resultado de la reejecución (misma fecha)
- La versión con 99% se ejecutó completa tres veces desde un kernel limpio (siete ejecuciones en total contando las cuatro de la versión con 98%; cada una evalúa test una vez). Tiempo total medido desde fuera con `nbconvert`: 603, 604 y 636 s; la segunda, que fue la guardada en el commit `31331cf`, imprime 601 s en su última celda.
- **Las cifras de esta versión no se repiten exactamente** entre ejecuciones, a diferencia de la anterior. Lo que cambió entre las tres:
  - la desviación de los bits por carácter entre semillas: 0.0010 o 0.0011;
  - la perplejidad media de validación: 6.152 o 6.151 (tercer decimal);
  - la loss media de dos de los títulos de mayor loss de la figura de 6.2: 6.69 o 6.70, y 6.35, 6.36 o 6.37;
  - en la tercera ejecución, 1 de los 1,000 títulos generados con T = 1.0 (el quinto de classical en la tabla de 6.3), con lo que el largo medio pasó de 17.5 a 17.6 y dos tramos del histograma de distancias se movieron 0.1 puntos.
  
  Todo lo demás coincidió en las tres, incluidas las val loss de los cuatro entrenamientos y todas las cifras de test. Ninguna conclusión cambia.
- **Ejecución guardada en el commit `31331cf`: la segunda** (implementador). La ejecución guardada hoy es otra, posterior: ver "Correcciones tras la revisión". Es la primera hecha con el código final; la primera tenía otra lista de fuentes y avisos en sus salidas. No se eligió por sus resultados. Alternativa: guardar la primera, lo que exigía injertar texto sobre otro código sin reejecutar.
- **Fuente de respaldo "Arial Unicode MS"** en las figuras (implementador), para que los kana y caracteres chinos del alfabeto no salgan como huecos. Es solo presentación; en una máquina sin esa fuente vuelven los avisos de matplotlib.

## Otros datos de la construcción que el notebook cita
- **Tiempo por paso** (prueba de tiempo previa del implementador, fuera del notebook): unos 85 ms en CPU frente a unos 18 ms en MPS; un entrenamiento de 6,000 pasos tardaría unos 8.5 minutos en CPU.
- **Pruebas de depuración**: se hicieron con menos pasos y con validación en el lugar de test. En una de ellas, la figura de 6.2 leyó por error las etiquetas de género de 16 filas de test para rotularse, sin calcular nada con ellas.
- **Ejecución de verificación del revisor** (ronda 1, sobre una copia fuera del repo, 608 s): evaluó test una vez más (octava evaluación en total) y no motivó ninguna decisión de diseño. Reprodujo las val loss, las cifras de test y las conclusiones; cambiaron solo las cifras ya listadas como variables (perplejidad 6.152, loss 6.70, largo medio 17.6 y dos tramos del histograma), y en esa ejecución el título generado que cambió no fue el quinto de classical: cuál cambia varía entre ejecuciones.

## Correcciones tras la revisión (ronda 1, misma fecha)
- La revisión rechazó el commit `31331cf` sin encontrar fugas ni errores del modelo: cuatro defectos de texto (una cifra de la versión anterior, diferencias entre ejecuciones sin registro, comparaciones que no decían "validación" y dos afirmaciones más amplias que las salidas) y un assert que pedía el spec y faltaba (que el softmax del modelo suma 1 sobre el soporte).
- **Assert y reejecución** (usuario). La alternativa, que recomendaba el orquestador, era eximirlo por cumplirse por construcción y no reejecutar; el usuario prefirió cumplir el spec al pie de la letra.
- **Cambios de código de esta vuelta, sin efecto de diseño**: los asserts del softmax (en las comprobaciones del modelo y en la evaluación), la impresión del puesto y las apariciones en train de los caracteres de los 4 títulos de mayor loss, y un comentario.
- **Ejecuciones de esta vuelta**: dos con el código final. La guardada tardó 591 s medidos con `nbconvert` (587 s según su última celda); la segunda, sobre una copia fuera del repo y solo para comparar, 584 s. Suman **diez ejecuciones completas y diez evaluaciones de test** (4 con 98%, 3 con 99% antes de la revisión, 1 de verificación durante la revisión y estas 2).
- **Diferencias entre las dos de esta vuelta**: la desviación de los bits por carácter entre semillas (0.0011 en la guardada, 0.0010 en la copia) y la loss media del título '好き好き好き' (6.69 y 6.70). No cambió ningún título generado; coincidieron las val loss, todas las cifras de test y las tablas de novedad y temperatura.
- **Ejecución guardada: la primera de esta vuelta.** Las lecturas se ajustaron a sus salidas y se insertaron sin volver a ejecutar. Su perplejidad media de validación es 6.152.
- **Ronda 2 de la revisión** (commit `63dd8c2`): confirmó resueltos los cinco hallazgos y rechazó por una frase nueva de la sección 7, que decía que las diferencias entre ejecuciones están "en el tercer o cuarto decimal" cuando la loss de dos títulos de 6.2 varía en el segundo (6.69 o 6.70; 6.35, 6.36 o 6.37). La frase venía del encargo del orquestador, escrita de memoria. Se corrigió a "entre el segundo y el cuarto decimal", solo texto y sin reejecutar (usuario: corregir y revisar otra vez). No hubo ejecuciones nuevas: siguen siendo diez.
