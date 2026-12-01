# Transformer (extra): mini-GPT de títulos de canciones

- **Estado**: Aceptada
- **Fecha**: 2026-12-01
- **Feature / PR**: 04-transformer
- **Decidió**: usuario (las marcadas "orquestador" las tomó el flujo y se le explicaron)

## Contexto
El enunciado da +15 puntos por implementar un Transformer (mini-BERT, GPT simplificado o ViT). Los tres notebooks obligatorios ya estaban cerrados. Se midieron cuatro ideas con datos ya descargados: 72,342 títulos únicos de Spotify (1.3 millones de caracteres); un baseline lineal que adivina el género por el título con 49% de accuracy; las ventanas de clima, donde la RNN no supera con claridad a la persistencia; y las 1,495 fotos de café, pocas para un ViT.

## Decisión
- **Caso de uso**: un mini-GPT a nivel de carácter que aprende de títulos de canciones de Spotify y genera títulos nuevos, en `04_Transformer.ipynb`.
- **Implementación**: self-attention con máscara causal, varias cabezas, bloques residuales y positional encoding escritos a mano con capas básicas de PyTorch; sin `nn.Transformer*` ni `nn.MultiheadAttention`.
- **Condicionamiento**: cada título se entrena con la marca de su género delante (114 marcas).
- **Token**: carácter.
- **Positional encoding**: aprendido (una tabla de 64 posiciones sumada al embedding del carácter).
- **Experimento**: ablación sin positional encoding (no se suma nada; el resto queda idéntico).
- **Orquestador — alfabeto**: el menor conjunto de caracteres que cubra al menos el 98% del texto de train; los títulos con otros caracteres se excluyen de las tres particiones.
- **Orquestador — géneros casi vacíos**: se mantienen las 114 marcas; se imprime cuántos títulos quedan por género y no se interpretan los géneros pobres (cantopop conserva unos 58 de 940).
- **Orquestador — títulos tal cual**, con mayúsculas y sufijos de versión, de 2 a 60 caracteres.
- **Orquestador — partición** 80/10/10 por grupos de título base (sin sufijo de versión ni paréntesis, en minúsculas).
- **Orquestador — lotes**: un título por fila con relleno y pérdida enmascarada.
- **Orquestador — tamaño**: 4 capas, 4 cabezas, dimensión 128, contexto 64 (unos 0.8 millones de parámetros); AdamW.
- **Orquestador — evaluación**: entropía cruzada por carácter contra baselines de n-gramas ajustados con train; novedad y copias casi literales (distancia de edición normalizada ≤ 0.2 al título de train más cercano, con el umbral fijado de antemano y la misma medida en títulos reales de validación); efecto de la temperatura; loss con el género correcto frente a un género barajado.
- **Orquestador — semillas**: 3 con positional encoding y 3 sin él si cabe en unos 10 minutos; si no, 3 y 1.
- **Orquestador — dispositivo**: `cuda → mps → cpu`, con al menos dos ejecuciones completas para comprobar si las cifras se repiten.

## Por qué
- La generación es la tarea que más muestra del Transformer: atención causal, posición y muestreo; y es distinta de las tres tareas de los notebooks obligatorios.
- Escribir la atención a mano es lo que demuestra que se entiende el mecanismo y lo que mejor sostiene el extra.
- La marca de género conecta con el notebook del MLP y permite comprobar con un número si el modelo la usa.
- A nivel de carácter el vocabulario cabe en una tabla, no hacen falta librerías y el modelo puede inventar palabras.
- El positional encoding aprendido es el más fácil de leer y de quitar en la ablación.
- Agrupar por título base evita evaluar con variantes de títulos ya vistos (7,881 títulos son variantes de otro): la misma fuga que apareció en el MLP.
- El no determinismo de MPS apareció solo en la CNN; el MLP y la RNN se repitieron exactamente, así que se mantiene la regla del repo y se comprueba.

## Alternativas descartadas
- Transformer sobre el clima — el más rápido, pero con resultado previsible y poca atención que mostrar en secuencias de 7 a 30 días.
- Adivinar el género por el título — con 5,500 títulos podía no superar al baseline lineal.
- ViT sobre hojas de café — pocas imágenes, el atajo del fondo otra vez y cifras inestables.
- Módulos de PyTorch para la atención — menos código, mecanismo oculto.
- Sin condicionar, o tokens de palabra o BPE — sin control sobre lo generado; vocabulario enorme para tan poco texto; o una sección entera para el tokenizador.
- Positional encoding sinusoidal, o comparar ambos — fórmula menos intuitiva; más entrenamientos de los que caben.
- Ampliar el alfabeto para incluir chino, japonés y coreano — miles de símbolos casi sin ejemplos.
- Entrenar en CPU para garantizar determinismo — contradice la regla del repo y no se sabe si cabe en el tiempo.

## Consecuencias
- Es una tarea de generación: no hay matriz de confusión (la regla R06 se aclaró en el PR #6).
- Las estadísticas de los títulos se midieron sobre el dataset completo antes de partir los datos; motivaron el alfabeto y la regla de título base, y el notebook lo declara.
- La regla de título base no cubre casi-duplicados que difieran en signos, acentos o nombre del remix; se declara.
- Con la máscara causal el modelo puede deducir parte de la posición, así que la ablación puede mostrar un efecto pequeño; la lectura no lo presupone.
- La detección de copias es aproximada (preselección por trigramas) y puede subestimarlas.
