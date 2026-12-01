# 04-Transformer: mini-GPT de títulos de canciones condicionado por género (extra +15)

> Clasificación: cambio **de un solo módulo pero de complejidad alta**, el más pesado de los cuatro notebooks (atención escrita a mano, 4 a 6 entrenamientos, generación, distancia de edición sin librería). Un solo grupo (G1) por decisión del usuario; sin `⚠ parada` (GET público, sin auth, secretos ni migraciones). Riesgos principales: presupuesto de ~10 min (no medido), honestidad de las lecturas y fuga por títulos casi iguales.

## Contexto
El enunciado de DS405 da +15 por un Transformer (mini-BERT, GPT simplificado o ViT). Se construye un **mini-GPT a nivel de carácter** que aprende de títulos de Spotify (`maharshipandya/spotify-tracks-dataset`, el del notebook 1) e inventa títulos **condicionados por género**. Es una tarea de generación: no hay matriz de confusión; sus equivalentes son la loss frente a baselines, los títulos generados y los análisis de novedad y memorización. Lecciones aplicadas (`2026-11-28-mlp-ajustes-tras-primera-ejecucion.md`, `2026-11-30-cnn-diseno.md`, `2026-11-30-rnn-fuente-era5.md`): cada cifra del markdown sale de una salida guardada, nada "mejora" dentro del ruido entre semillas, test no motiva nada, y se declara el no determinismo de MPS y lo que no se midió.

## Alcance / Fuera de alcance
**Entra**: un único `04_Transformer.ipynb` en la raíz, ejecutable de arriba abajo desde kernel limpio y versionado con salidas; las 7 secciones del enunciado adaptadas a generación; `assert` para los invariantes.
**No entra**: `nn.Transformer*`, `nn.MultiheadAttention`, pesos pre-entrenados, tokenizador por subpalabras, KV-cache, evaluación humana de calidad, README/ADR (ver Preguntas abiertas), CI, dependencias nuevas, reabrir decisiones ya tomadas. Quedan como "mejoras posibles": intervalos bootstrap sobre test, top-k, pérdida por posición en la ablación, versión sin condicionar.

## Decisiones ya tomadas (no se reabren; el notebook las explica con Decisión / Por qué / Alternativa)
**Del usuario**: mini-GPT de títulos en notebook aparte; atención a mano (self-attention causal, varias cabezas, bloque con residuales y positional encoding, solo `Linear`, `Embedding`, `LayerNorm`, `Dropout`); condicionado por género (marca delante, 114 marcas); token = carácter; ablación sin positional encoding.
**Del orquestador**: alfabeto = caracteres más frecuentes hasta cubrir ~98% del texto (~100), definido solo con train, con exclusión de los títulos con caracteres fuera de él en las tres particiones; títulos tal cual (mayúsculas y sufijos); partición 80/10/10 agrupada por título base; pares género + título únicos; loss de entropía cruzada por carácter (y perplejidad o bits por carácter); baselines uniforme, unigramas, bigramas y trigramas ajustados solo con train; análisis de novedad, copias y temperatura; control de género barajado; mapa de atención y máscara causal; 4 capas, 4 cabezas, d=128, contexto 64 (~0.8 M parámetros); AdamW, early stopping y mejor checkpoint por val loss; 3 semillas (42, 43, 44), reportado = semilla 42 fijado antes de tocar test; test una sola vez; ~10 min en un Mac M5 Pro con MPS (si no cabe, decide el usuario); sin dependencias nuevas.
**Del proyecto**: dispositivo `cuda → mps → cpu`, semillas fijas de `random`, `numpy` y `torch`, `data/` y `checkpoints/` ignorados por git, markdown en español.

## Definiciones que fija este spec
- **Secuencia**: `[marca_género] c1 … cn [FIN]` (la marca hace de inicio; no hay otro símbolo de inicio) más relleno a la derecha. Entradas = secuencia sin el último token; objetivos = secuencia sin el primero. Máximo 1 + 60 + 1 = 62 tokens: cabe en el contexto de 64 sin truncar.
- **Pérdida**: media por posición contada, en nats; bpc = loss / ln 2; perplejidad = exp(loss). Cuentan `c1 … cn` y `FIN` (si no, el modelo no aprende a parar); nunca la marca ni el relleno. Modelo y baselines predicen sobre el **mismo soporte** (alfabeto + `FIN`) y las mismas posiciones.
- **Título base**: del título, cortar desde el primer `" - "` hasta el final; quitar todo grupo `(...)` y `[...]`; colapsar espacios, `strip` y minúsculas; si queda vacío, usar el título completo en minúsculas (hay 12 casos tipo `(dream)`, que si no se fundirían en un solo grupo).
- **Orden del pipeline**: quitar nulos y largos fuera de 2–60 → título base → partición por grupos → alfabeto con train → excluir títulos con caracteres fuera del alfabeto en las tres particiones → tabla de conteos. La partición se hace antes de la exclusión: los tamaños 80/10/10 son aproximados.
- **Alfabeto**: caracteres ordenados por frecuencia en train (sobre pares únicos de train), el menor conjunto que cubra ≥ 98% de los caracteres. La **regla** manda, no el número: sobre el dataset completo los 100 más comunes cubren 97.996% y la regla pide 101. Más los especiales: `FIN`, relleno y las 114 marcas.

## Requisitos funcionales
- **RF-1** Cargar `data/spotify_tracks.parquet` (descarga con `urllib` si falta, mismo nombre y URL que el notebook 1; columnas `track_name`, `track_genre`) y construir pares únicos género + título.
- **RF-2** EDA con train: longitudes, frecuencia de caracteres y cola del alfabeto, sufijos y paréntesis, títulos repetidos entre géneros, tamaño por género.
- **RF-3** Título base, partición, alfabeto, codificación y lotes según las definiciones.
- **RF-4** Mini-GPT con atención a mano, y la misma clase sin positional encoding.
- **RF-5** Entrenar con loop manual un único diseño: 3 semillas con PE y las de la ablación sin PE según PD-4.
- **RF-6** Baselines de n-gramas en la misma tabla de val loss.
- **RF-7** Evaluar test una vez; condicionamiento, generación, novedad, memorización, atención.
- **RF-8** Conclusiones tras ejecutar.

## Requisitos no funcionales relevantes
- Tiempo ~10 min con MPS (**no medido**): se imprime el de cada entrenamiento y el total; si no cabe, se detiene y se escala al usuario (PD-4), no se recorta en silencio.
- `.ipynb` ≤ 6 MB (objetivo ≤ 4 MB), salidas compactas (resumen por corrida, no una línea por paso), figuras PNG ≤ 100 dpi. Solo librerías de `requirements.txt`.

## Reglas de negocio e invariantes (`assert`; "propiedad" = con perturbaciones sobre muestras elegidas con semilla)
| ID | Invariante |
|---|---|
| INV-1 | Datos: 114 géneros; sin nulos; largo 2–60; pares únicos; las 114 marcas existen en train y cada género tiene ≥ 1 par en cada partición. Si el parquet difiere de las 114,000 filas esperadas, se explica, no se fuerza |
| INV-2 | Particiones (propiedad): ningún título base en dos particiones; todas las variantes y todos los géneros de un título base caen juntos (agregar `" - Remastered"`, `"(feat. x)"` o pasar a mayúsculas a 200 títulos no cambia su grupo); la suma de pares = total. No se asserta el número de títulos base |
| INV-3 | Alfabeto (propiedad): igual al recalculado solo con train; alterar val/test no lo cambia; cumple la regla de cobertura; ningún título de ninguna partición tiene caracteres fuera de él; `decode(encode(t)) == t` en 1,000 títulos |
| INV-4 | Tensores: `(B, T)` con T ≤ 64; objetivos = entradas desplazadas; la máscara de pérdida suma Σ(n + 1) y excluye marca y relleno; logits `(B, T, |alfabeto|+1)` |
| INV-5 | **Máscara causal** (propiedad, en `eval()`, en el modelo con PE y en el de sin PE): cambiar los caracteres en posiciones ≥ t no altera los logits en posiciones < t; cambiar el relleno no altera los logits de las posiciones reales; los pesos de atención suman 1 por fila y son 0 estrictamente por encima de la diagonal (tolerancia por MPS) |
| INV-6 | La atención a mano coincide con `F.scaled_dot_product_attention(is_causal=True)` en un lote (solo como verificación, no se usa en el modelo) |
| INV-7 | Probabilidades: el softmax del modelo suma 1 sobre el soporte y también cada distribución de cada baseline en contextos muestreados; la loss del uniforme = `ln |soporte|` |
| INV-8 | Baselines (propiedad): rehacer sus tablas tras alterar val/test las deja idénticas; el suavizado se elige solo con val |
| INV-9 | `sum(p.numel())` = conteo impreso = fórmula por capas; sin PE = con PE menos la tabla de posición (declarado) |
| INV-10 | Por corrida: `best_step <= steps_run <= max_steps`, con parada temprana `steps_run == best_step + paciencia·intervalo`; el checkpoint recargado reproduce la val loss registrada (tolerancia MPS); `eval()` sin gradientes y dos pasadas dan lo mismo |
| INV-11 | Generación: solo caracteres del alfabeto y `FIN`, nunca relleno ni marca; largo ≤ 60 (si no hay `FIN`, se corta y se marca); misma semilla, mismo dispositivo y misma ejecución dan las mismas muestras |
| INV-12 | Género barajado distinto del real en todos los pares de val |
| INV-13 | (por lectura) Test solo en la sección 6; salvo los conteos de la tabla de particiones, ningún estadístico de texto, baseline ni loss sobre test antes |

Casos borde:
- **Exclusión desigual por género** (medido sobre el dataset completo y su alfabeto de 100, antes de partir; los números del notebook mandan): cantopop conserva 58 de 940 pares, mandopop 83, j-idol 243 y romance 273; los 10 géneros del notebook 1 conservan ≥ 400. Esos géneros casi no tienen datos y sus muestras no son interpretables (PD-3). El modelo solo genera con el alfabeto reducido: no habla de escrituras no latinas.
- **Casi-duplicados no cubiertos por el título base**: diferencias de signos, acentos, `feat.` fuera de paréntesis, `Pt. 1` frente a `Part 1`, remixes con otro nombre. No se miden como regla; se mide la distancia de val a train como referencia (G1-AC20) y se declara el resto como no medido.
- **"No existe en train" no es "no existe"**: train es el ~80% del catálogo; un título generado puede ser real. Se dice.
- **Generación degenerada**: vacía, sin `FIN`, repeticiones: se cuentan, no se filtran en silencio.
- **Aviso de transparencia**: las estadísticas de datos (largos, alfabeto, sufijos, variantes, géneros) se midieron sobre el dataset completo antes de partir. No motivaron ninguna elección de modelo; sí el alfabeto, el filtro 2–60 y la regla de título base. El notebook lo declara. Un recálculo previo a este spec reproduce el mínimo de 53 títulos exclusivos (reggaeton); mediana y máximo difieren ligeramente de los del pedido.

## Flujos del mapa de features que toca
No existe `docs/feature-map.md`. Equivalente al E2E: `uv run jupyter nbconvert --to notebook --execute --inplace 04_Transformer.ipynb`; `[E2E]` = se comprueba tras esa ejecución leyendo el notebook guardado.

## Archivos afectados
Crea `04_Transformer.ipynb`. Genera en ejecución (ignorados): `data/spotify_tracks.parquet` si falta, `checkpoints/*.pt`. No cambia `requirements.txt`, `.gitignore`, `README.md`, `CLAUDE.md`, `REVIEW.md` ni los otros notebooks.

## Reglas de `REVIEW.md` aplicables
| Regla | Cómo se cumple | AC |
|---|---|---|
| R01 | salidas guardadas, 0 errores, `execution_count` 1..N | G1-AC1 |
| R02 | alfabeto y estadísticas de baselines solo con train | G1-AC6, AC13 |
| R03 | train/val/test sin duplicados entre particiones (por título base); "estratificado" no aplica (no es clasificación): se asserta que cada género está en cada partición | G1-AC5 |
| R04 | test una sola vez, en la sección 6 | G1-AC16 |
| R05 | semillas, `cuda → mps → cpu`, mejor checkpoint por val loss | G1-AC2, AC12 |
| R06 | baselines y visualizaciones; **matriz de confusión no aplica** (el enunciado la pide "en los problemas de clasificación"): el notebook lo dice y la sustituyen AC16 a AC19 | G1-AC13 a AC19 |
| R07 | GET público sin credenciales, nada versionado | G1-AC2 |
| R08 | Decisión / Por qué / Alternativa | G1-AC25 |
| R09 | no hay pesos pre-entrenados; la atención y el bloque son del autor | G1-AC9 |

## Grupos de tareas

### G1 — Notebook `04_Transformer.ipynb` completo
Un solo grupo: un archivo, un flujo de datos. Puede haber varios commits internos (datos y baselines; modelo y entrenamiento; evaluación y generación); el revisor lee el rango completo.
- Tareas: construir el notebook en las 7 secciones, escribir los asserts, ejecutarlo desde kernel limpio con `nbconvert --inplace` y dejar las salidas guardadas.
- Archivos: `04_Transformer.ipynb`.

**Entrega y reproducibilidad**
- G1-AC1 [E2E] (R01) Ejecución completa desde kernel limpio con código 0, con y sin el parquet en `data/` (sin él descarga; no se borra nada más de `data/`); 0 celdas con error, `execution_count` 1..N, toda celda que imprime o grafica tiene salida; `.ipynb` ≤ 6 MB.
- G1-AC2 [E2E] (R05, R07) Una celda temprana fija semillas de `random`, `numpy` y `torch` (y los generadores del barajado y del muestreo) e imprime el dispositivo; descarga por GET público sin credenciales; se imprime el tiempo de cada entrenamiento y el total (~10 min, si no se escala); `git ls-files` no lista `data/`, `checkpoints/` ni `.pt`; el diff solo agrega el `.ipynb`; todo `import` es stdlib o está en `requirements.txt`.
- G1-AC3 [E2E] No determinismo: el notebook se ejecutó completo al menos dos veces desde kernel limpio; el markdown dice qué cifras cambiaron y qué conclusiones se mantienen (orden frente a baselines, signo y tamaño de la ablación, efecto del género, rango de novedad). Las cifras del markdown son las de la ejecución guardada; ningún título generado se cita en el markdown fuera de lo que muestra una salida.

**Secciones 1 a 3 (introducción, EDA, preprocesamiento)**
- G1-AC4 [E2E] 7 encabezados de nivel 2 en orden (1. Introducción … 7. Análisis y conclusiones), cada uno abre con markdown que dice qué se hace y por qué. La introducción explica el problema, por qué el dataset, qué es un Transformer y la atención, y qué significa condicionar; declara el aviso de transparencia y el alcance (mini-GPT propio, no pre-entrenado).
- G1-AC5 [E2E] (R03) Filtros, título base, partición y tabla de conteos (títulos y pares por partición y paso: nulos, largo, exclusión por alfabeto; pares por género en train/val/test, con los 10 géneros del notebook 1 y los 5 géneros con menos pares); INV-1 e INV-2; se explica por qué no se estratifica y por qué se agrupa.
- G1-AC6 [E2E] (R02) Alfabeto con la regla de las definiciones: tamaño, cobertura, lista de caracteres, especiales e ids; INV-3; cuántos títulos y qué fracción por género se excluyen (PD-3).
- G1-AC7 [E2E] EDA solo con train, con lectura de cada hallazgo: distribución de largos, cobertura frente al tamaño del alfabeto, % con sufijo de versión y con paréntesis, % de títulos en más de un género. Visualización "ejemplos del dataset": ≥ 3 títulos por cada uno de los 10 géneros del notebook 1, elegidos con semilla.
- G1-AC8 [E2E] Declara lo no medido: casi-duplicados fuera de la regla de título base y escrituras no latinas excluidas.

**Sección 4 (modelo)**
- G1-AC9 [E2E] (R09) Atención a mano: proyecciones Q, K, V con `Linear`, scores / √d, máscara causal, softmax, dropout, cabezas concatenadas y proyección de salida; bloque con residuales y `LayerNorm`; sin `nn.Transformer*` ni `nn.MultiheadAttention`; declara que todo es del autor y nada pre-entrenado. INV-5 e INV-6, en ambas variantes.
- G1-AC10 [E2E] (visualización "resumen de la arquitectura") `print(model)`, tabla por capa con forma de salida y parámetros, total = `sum(p.numel())` (INV-9) y comparado con los ~0.8 M anunciados (si difiere más de 15%, se explica), con las formas de los tensores de un título de ejemplo de punta a punta; la variante sin PE y su diferencia de parámetros.

**Sección 5 (entrenamiento)**
- G1-AC11 [E2E] Loop manual (`zero_grad`, forward, loss enmascarada, `backward`, recorte, `step`, calendario según PD-7) con `AdamW`; hiperparámetros declarados (PD-7 a PD-11); INV-4 e INV-10.
- G1-AC12 [E2E] (R05) Early stopping y mejor checkpoint por val loss en `checkpoints/` (nombre con variante y semilla), recargado al terminar. El eje de las curvas dice su unidad (pasos; cuántos pasos es una época).
- G1-AC13 [E2E] (R02, R06) Baselines uniforme, unigramas, bigramas y trigramas con suavizado (PD-13), tablas solo con train y suavizado elegido con val; INV-7 e INV-8; tabla de val con loss en nats, bpc y perplejidad de baselines y del modelo (media ± desviación de 3 semillas).
- G1-AC14 [E2E] (visualización "curvas de loss") Curvas train y val de las semillas del modelo y de la variante sin PE, mejor punto marcado, con la brecha train/val comentada.
- G1-AC15 [E2E] Semillas 42/43/44: val loss por semilla y desviación; reportado = semilla 42, declarado antes de cualquier evaluación en test.

**Sección 6 (evaluación)**
- G1-AC16 [E2E] (R04, R06) Una sola celda de test: reportado (s42) y baselines sobre las mismas posiciones; loss, bpc y perplejidad en tabla; el modelo frente al mejor baseline se lee contra la desviación entre semillas de val. Ni las semillas 43/44 ni la variante sin PE se evalúan en test. Ninguna cifra de test motiva un experimento o una decisión; si algo lo hizo, se declara.
- G1-AC17 [E2E] Condicionamiento: val loss con el género correcto frente al género barajado (INV-12), diferencia pareada por semilla y su desviación; la lectura no dice que el género "sirve" si la diferencia no supera ese ruido; la misma comparación sobre test se hace dentro de la celda de G1-AC16 solo para el reportado.
- G1-AC18 [E2E] (visualización "predicciones correctas e incorrectas") Sobre test: accuracy top-1 y top-3 del siguiente carácter; ≥ 8 títulos con cada carácter coloreado según acierte o falle el modelo y la probabilidad que dio al correcto; los 8 primeros de una permutación con semilla, más los 4 de menor y los 4 de mayor loss media (cada grupo rotulado con su criterio).
- G1-AC19 [E2E] (visualización "títulos generados") ≥ 5 títulos por cada uno de los 10 géneros del notebook 1 con la temperatura de PD-14, los primeros en el orden de muestreo con semilla; ejemplos buenos y malos con las reglas objetivas de PD-15 y sus conteos; INV-11.
- G1-AC20 [E2E] Novedad y memorización del reportado: % de generados que no están en train (exacto y por título base), % distintos entre sí, % vacíos o sin `FIN`, y % de copias casi literales con la definición de PD-5 (tamaño de muestra y método impresos); la **misma medida sobre títulos reales de val** como referencia; lectura prudente (aproximación del método, "no existe en train" no es "no existe").
- G1-AC21 [E2E] Efecto de la temperatura: tabla con las columnas de G1-AC20 y largo medio para el barrido de PD-14, y lectura.
- G1-AC22 [E2E] Ablación del positional encoding: val loss de la variante con PE y sin PE (semillas según PD-4, mismas semillas, pasos, calendario y regla de parada), media ± desviación y diferencia pareada. "Empeora" solo si supera el ruido; si no, "indistinguible", con números. Explica sin presuponer el resultado por qué la máscara causal podría permitir inferir la posición, como hipótesis no medida.
- G1-AC23 [E2E] Mapa de atención de ≥ 1 título de val elegido con una regla fija: capas × cabezas con los caracteres en los ejes; `assert` de filas que suman 1 y ceros por encima de la diagonal; la lectura es descriptiva (no se afirma qué "aprendió" una cabeza más allá de lo que se ve).

**Sección 7 y transversales**
- G1-AC24 Conclusiones y limitaciones escritas tras ejecutar, con cada cifra rastreable a una salida: modelo frente a baselines, ablación, condicionamiento, novedad y copias, temperatura. Limitaciones al menos: no determinismo, exclusión no uniforme de géneros y alfabeto reducido, casi-duplicados no medidos, aviso de transparencia, una sola partición y 3 semillas, generación sin evaluación humana, modelo chico. ≥ 3 mejoras posibles sin implementar.
- G1-AC25 (R08) Cada decisión (ya tomadas y PD-1 a PD-6 con el valor del usuario, más los valores por defecto de la sección B) tiene su celda markdown con **Decisión**, **Por qué** y **Alternativa**; cada concepto se explica en 1–2 frases llanas donde se usa (token, embedding, atención, query/key/value, máscara causal, cabeza, residual, `LayerNorm`, positional encoding, perplejidad y bpc, calentamiento, temperatura, memorización).
- G1-AC26 Todas las figuras con título y ejes rotulados; tablas legibles en GitHub; comentarios en español, identificadores en inglés.
- G1-AC27 Cada punto de la sección A aparece con el valor que eligió el usuario; si no está resuelto o el notebook no cabe en el tiempo, el implementador se detiene y avisa.

- Riesgo: — (no toca auth, permisos, secretos, IAM ni migraciones).

## Puntos de decisión resueltos (2026-12-01)
Estos valores sustituyen a las recomendaciones de la sección A de abajo. Detalle y porqué en `docs/decisions/2026-12-01-transformer-diseno.md`. Los valores de la sección B se implementan tal como están, cada uno explicado en el notebook.

| Punto | Resolución | Decidió |
|---|---|---|
| PD-1 Positional encoding | (a) Aprendido: `Embedding(64, 128)` sumado al embedding del carácter. "Quitarlo" = no sumar nada, con el resto idéntico; se declara que el modelo sin PE tiene 8,192 parámetros menos | usuario |
| PD-2 Lotes | (a) Un título por fila, con relleno hasta el más largo del lote y la pérdida enmascarada | orquestador |
| PD-3 Géneros casi vacíos | (a) Se mantienen las 114 marcas; se imprime cuántos pares quedan por género y no se interpretan muestras ni comparaciones de los géneros pobres | orquestador |
| PD-4 Semillas de la ablación | (a) 3 semillas con PE y 3 sin PE, con diferencia pareada, si el notebook completo cabe en ~10 min; si no, (b) 3 con PE y 1 sin PE. Si ni (b) cabe, el implementador se detiene y avisa | orquestador |
| PD-5 Copia casi literal | (a) Distancia de edición normalizada ≤ 0.2 sobre el título base en minúsculas, con preselección de 50 candidatos por trigramas, sobre 100 generados por cada uno de los 10 géneros del notebook 1; umbral fijado antes de mirar resultados, histograma de distancias y la misma medida en 1,000 títulos reales de validación | orquestador |
| PD-6 Dispositivo | (a) `cuda → mps → cpu`; al menos 2 ejecuciones completas para declarar si las cifras se repiten y qué conclusiones se mantienen. Si las cifras cambian entre ejecuciones, se reporta al orquestador como decisión pendiente | orquestador |

**Ajustes tras la primera ejecución (2026-12-01)**, detalle en `docs/decisions/2026-12-01-transformer-ajustes-tras-primera-ejecucion.md`. Donde este documento diga 98% para el alfabeto, vale **99%** (decisión del usuario: 193 caracteres, con la ñ dentro); PD-4 quedó en (b), 3 semillas con PE y 1 sin PE, y la diferencia de la ablación no se describe como pareada (decisión del usuario); el notebook declara el cambio de umbral posterior a una versión que ya había evaluado test.

Preguntas abiertas resueltas: Q-1 ADR registrado; Q-2 la nota a R06 (la matriz de confusión aplica solo a clasificación) ya está en `REVIEW.md` de `main`, junto con R10 y R11; Q-3 `README.md` y `CLAUDE.md` se actualizan al cerrar, en su propio PR y con revisión (R11).

## Puntos de decisión abiertos

### A. Requieren decisión del usuario

**PD-1 Positional encoding: tipo y qué significa "quitarlo"**
- Concepto: la atención sola no sabe el orden: ve un conjunto de caracteres. El positional encoding le dice en qué posición está cada uno; la ablación mide qué pasa sin eso.
- Alternativas: (a) aprendido: `Embedding(64, 128)` sumado al embedding del carácter (8,192 parámetros, como GPT-2); (b) sinusoidal fijo (sin parámetros, como el Transformer original); (c) rotatorio (RoPE), más complejo, fuera. "Quitarlo" = no sumar nada y dejar el resto idéntico; con (a) el modelo sin PE tiene 8,192 parámetros menos y se declara.
- Recomendación: (a), por ser lo más fácil de leer y de quitar. Nota: con la máscara causal el modelo puede deducir parcialmente la posición (cada carácter solo ve los anteriores), así que el empeoramiento puede ser pequeño; la lectura no lo presupone.

**PD-2 Cómo se arman los lotes**
- Concepto: la red procesa bloques de largo fijo; hay que decidir qué va en cada bloque.
- Alternativas: (a) un título por fila, con relleno hasta el título más largo del lote y la pérdida enmascarada (gasta cómputo en relleno: la mediana es 15 caracteres); (b) texto corrido: títulos concatenados y cortados en bloques de 64 (sin relleno, pero un bloque parte títulos por la mitad, la atención cruza títulos y la marca de género no queda delante de cada uno).
- Recomendación: (a): es la única que mantiene "género + título" como unidad y deja medir la loss por título. Para ahorrar tiempo se podría agrupar por largo; no es el valor por defecto.

**PD-3 Géneros que casi se quedan sin títulos** (hallazgo medido, ver casos borde)
- Concepto: el alfabeto de ~100 caracteres excluye los títulos en chino, japonés, coreano y similares; algunos géneros quedan casi vacíos (cantopop ≈ 58 pares de 940).
- Alternativas: (a) mantener las 114 marcas, imprimir cuántos pares quedan por género y no interpretar muestras ni comparaciones de los géneros pobres; (b) quitar los géneros con menos de N pares tras el filtro (~110 marcas; cambia lo ya decidido de "114"); (c) ampliar el alfabeto (rompe la regla de ~98% y entra Hangul/CJK: inviable a 128 dimensiones y 0.8 M).
- Recomendación: (a).

**PD-4 Semillas de la ablación y presupuesto**
- Concepto: para decir "empeora" hay que saber cuánto cambia el resultado solo por la semilla.
- Alternativas: (a) 3 semillas con PE y 3 sin PE (6 entrenamientos, diferencia pareada); (b) 3 con PE y 1 sin PE (4; se compara con la dispersión de las 3); (c) 1 y 1 (no mide ruido; solo descriptivo).
- Recomendación: (a) si el notebook completo cabe en ~10 min; si no, (b) antes que recortar pasos. El tiempo por entrenamiento no está medido: si ni (b) cabe, el implementador se detiene y avisa.

**PD-5 Copia casi literal**
- Concepto: un modelo puede "inventar" un título que es otro de train con un cambio mínimo. Se mide con la distancia de edición (inserciones, borrados y cambios de letra para pasar de un título a otro) al título más cercano de train. `requirements.txt` no trae librería para eso y comparar 1,000 generados con ~58 mil títulos en Python puro no cabe.
- Alternativas: (a) distancia normalizada (distancia / largo mayor) ≤ 0.2 sobre el título base en minúsculas, con candidatos preseleccionados (los 50 de train con más trigramas de caracteres en común) y distancia exacta solo contra ellos, sobre 100 generados por cada género del notebook 1; es aproximada y puede subestimar copias; (b) coincidencia exacta o subcadena común ≥ 80% del largo, sin distancia de edición (más simple, no ve erratas); (c) (a) sin preselección sobre 200 generados.
- Recomendación: (a), con el umbral 0.2 fijado antes de mirar resultados, el histograma de distancias a la vista (para que el umbral no cargue la conclusión) y la misma medida en 1,000 títulos reales de val como referencia.

**PD-6 Dispositivo: MPS o CPU**
- Concepto: la GPU de Apple no es determinista bit a bit: en la CNN, con las mismas semillas, las cifras cambiaron entre ejecuciones; en el MLP la CPU fue más rápida que MPS en redes chicas.
- Alternativas: (a) mantener `cuda → mps → cpu` (R05, `CLAUDE.md`), declarar el no determinismo y comprobar con ≥ 2 ejecuciones qué conclusiones se mantienen (G1-AC3); (b) entrenar en CPU para que sea determinista en el mismo equipo y versión: contradice R05 y `CLAUDE.md`, así que exige un **PR aparte sobre `REVIEW.md`/`CLAUDE.md` con aprobación humana** (como la Q-5 de la RNN), y que el notebook quepa en ~10 min en CPU (no medido); (c) MPS para entrenar y CPU solo para evaluar y generar (más reproducible la generación, mismo problema con R05).
- Recomendación: (a), por ser lo que piden las reglas del repo y no requerir cambiarlas; (b) solo si el tiempo en CPU resulta cómodo.

### B. Valores por defecto que basta con explicar
Se implementan así salvo que el usuario diga otra cosa; cada uno lleva su celda **Decisión / Por qué / Alternativa**. Si alguno no cabe en el tiempo, se escala (no se ajusta solo).

| ID | Valor por defecto | Alternativas | Concepto en lenguaje llano |
|---|---|---|---|
| PD-7 | AdamW lr 1e-3, calentamiento de 200 pasos y decaimiento coseno hasta 10% en `max_steps`, `weight_decay` 0.1 solo en matrices, betas (0.9, 0.95), recorte de gradiente 1.0 | lr constante sin calentamiento; lr 3e-4 | Los Transformers se desestabilizan con lr alto al inicio: se sube el lr poco a poco y luego se baja |
| PD-8 | Dropout 0.1 en atención, residuales y embeddings | 0; 0.2 | Apagar al azar conexiones para no memorizar |
| PD-9 | Lote de 128 títulos; val cada 250 pasos; hasta 6,000 pasos (~11 épocas de ~560 pasos, por verificar); paciencia 6 evaluaciones; curvas en pasos | 64 o 256; 3,000 o 12,000 pasos | Cuántos títulos se miran antes de corregir y cuánto se espera sin mejorar |
| PD-10 | Bloque pre-LN, FFN de 512 con GELU, `LayerNorm` final, bias, init N(0, 0.02) con proyecciones residuales escaladas por 1/√(2·capas) | post-LN, ReLU, init de PyTorch | Normalizar antes de cada subcapa estabiliza el entrenamiento profundo |
| PD-11 | Capa de salida propia (~13 mil parámetros), sin atar a los embeddings | atar los pesos al embedding de caracteres (como GPT-2) | Atar = usar la misma tabla para leer y escribir caracteres: menos parámetros |
| PD-12 | Marca de género = fila extra de la misma tabla de embeddings, solo al inicio | embedding de género aparte sumado a todas las posiciones (condiciona más fuerte) | La marca es como el inicio de un "prompt" |
| PD-13 | Bigramas y trigramas con add-k (k de la rejilla {1, 0.1, 0.01, 0.001} elegido con val) y además una interpolación uni + bi + trigrama con pesos elegidos con val como referencia fuerte | solo add-k (trigrama flojo, baseline fácil de ganar); Kneser-Ney | Con 100 caracteres casi todos los trigramas posibles no aparecen: hay que suavizar |
| PD-14 | Referencia: temperatura 1.0 sin top-k (la distribución del modelo); barrido T ∈ {0.5, 0.8, 1.0, 1.2}; 100 generados por género de los 10 del notebook 1 (1,000 por T); se muestran 5 por género; parada en `FIN` o 60 caracteres | otra T de referencia; top-k 20 | T baja repite lo típico, T alta arriesga; top-k recorta las opciones raras |
| PD-15 | Generados: se muestran los primeros por orden de muestreo. "Malos" por reglas objetivas (sin `FIN` en 60, vacío o de 1 carácter, ≥ 4 caracteres repetidos seguidos, paréntesis sin cerrar); "buenos" = nuevos, a distancia mayor que el umbral de PD-5 y con todas sus palabras presentes en train; siempre con conteos | elegir a ojo (descartado); por verosimilitud del propio modelo | Evita mostrar solo lo que luce bien |
| PD-16 | Partición aleatoria por grupos de título base con semilla 42, sin estratificar por género; se asserta que cada género está en cada partición | `StratifiedGroupKFold` | Se reparten grupos de títulos, no títulos sueltos, para que no se filtren variantes |
| PD-17 | Filtro 2–60 caracteres y sin nulos (1 nulo; ≈ 1,400 pares de > 60 y 60 de 1 carácter quedan fuera); 60 + marca + `FIN` cabe en 64 | truncar títulos largos; contexto mayor | Así ningún título se corta |
| PD-18 | Género barajado: permutación con semilla de los géneros de los pares de val, repitiendo hasta que ninguno coincida | usar un género fijo para todos | Control: si el género equivocado da la misma loss, el modelo no lo usa |

## Riesgos
- **Presupuesto** (no medido): hasta 6 entrenamientos más generación y distancia de edición en ~10 min. Mitigación: PD-4 y PD-5; no se recorta sin avisar.
- **Fuga por casi-duplicados**: la regla de título base no cubre mayúsculas ya normalizadas aparte, signos, acentos ni remixes con otro nombre; la referencia de val a train acota el efecto sin eliminarlo.
- **Sesgo del alfabeto**: la exclusión no es uniforme entre géneros (PD-3); el condicionamiento de los géneros pobres no se puede leer.
- **Lecturas que sobreafirmen**: "el PE importa", "el género sirve", "el modelo inventa" con diferencias dentro del ruido; cubierto por G1-AC3, AC17, AC20 y AC22.
- **Generación no reproducible** entre ejecuciones con MPS: los ejemplos del markdown pueden dejar de coincidir con las salidas (G1-AC3).
- **Un solo grupo grande**: puede ser rechazado en revisión por tamaño; se reduce con commits internos por bloque.
- **Distancia de edición aproximada** (PD-5): puede subestimar copias; se declara.

## Preguntas abiertas
- **Q-1** ¿Se registra el ADR `docs/decisions/<fecha>-transformer-diseno.md` con las decisiones del usuario y del orquestador (y las de PD-1 a PD-6) antes de implementar, como en la CNN y la RNN? Este spec no lo crea. Recomendación: sí.
- **Q-2** `REVIEW.md` R06 pide matriz de confusión; este notebook es generativo y la declara "no aplica" (G1-AC13). ¿Se añade una nota a R06 en un PR aparte, para que el revisor no la marque? Recomendación: sí, con aprobación humana (el cambio a `REVIEW.md` no va en este PR).
- **Q-3** `README.md` y `CLAUDE.md` hablan de tres notebooks y el README ya menciona "un Transformer" como mejora. ¿Se actualizan al cerrar (tabla, dataset compartido, resultados, tiempos)? Recomendación: sí, al final y en su propio PR.
