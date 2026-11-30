# MLP: ajustes tras la primera ejecución

- **Estado**: Aceptada. Reemplaza cuatro puntos de [2026-11-27-mlp-diseno.md](./2026-11-27-mlp-diseno.md): criterio de selección, desbalance, variables sesgadas y limpieza de duplicados.
- **Fecha**: 2026-11-28
- **Feature / PR**: 01-mlp
- **Decidió**: usuario (qué ajustar); orquestador (cómo, explicado al usuario)

## Contexto
La primera versión del notebook (commit `1a5fb21`, aprobada por el revisor) dejó cuatro hechos medidos:
- La red grande (180,874 parámetros) ganó a la mediana (12,746) por 0.004 de macro-F1 en validación, lo mismo que varía el resultado entre semillas (±0.004).
- 5 de las 10 features continuas tienen sesgo fuerte (|skewness| > 1; `duration_ms` 7.6).
- Jazz tiene recall 0.33 y reggaeton 0.48 (medidos en test de esa versión: la idea de probar pesos por clase nació de mirar test; no se adoptó, así que no afectó al modelo final).
- Quedaban 15 canciones cuyo nombre + artista aparecía en otro género con distinto `track_id`, y 22 grabaciones con audio idéntico repartidas entre train y validación/test (misma canción con título o artista escrito distinto).

Esa versión ya evaluó la red grande en test (accuracy 0.725, macro-F1 0.691).

## Decisión
1. **Selección con parsimonia** (usuario: "preferir la red mediana"): entre las configuraciones de la rejilla cuyo macro-F1 de validación esté a menos de 0.01 del mejor, gana la de menos parámetros.
2. **Experimento 2×2 sobre la configuración ganadora** (usuario: probar transformación y pesos por clase): sin cambios, con Yeo-Johnson, con pesos por clase y con ambos. Se adopta la mejor variante solo si supera a la versión sin cambios en más de 0.01 de macro-F1 de validación.
3. **Transformación**: Yeo-Johnson (`PowerTransformer` de scikit-learn) ajustada solo con train, sobre las columnas continuas con |skewness| > 1 en train, en lugar de logaritmo simple.
4. **Pesos por clase**: inversamente proporcionales a la frecuencia de cada género en train, dentro de la cross-entropy.
5. **Limpieza estricta** (usuario: "cerrar ambos huecos"): una canción se elimina si cualquiera de sus tres claves — `track_id`, nombre + artista, o vector completo de features del modelo — aparece con otro género en el conjunto de los 10 géneros; después queda una fila por clave.
6. **Transparencia**: el notebook declara que una versión anterior evaluó otra red en test y que el cambio de regla se decidió solo con validación.

## Por qué
- Una diferencia de 0.004 no distingue dos modelos cuando el ruido entre semillas es 0.004; con resultados equivalentes, el modelo 14 veces más chico es más fácil de entrenar y de explicar. El umbral 0.01 es unas dos veces ese ruido.
- Una regla escrita se puede defender; elegir la mediana a mano después de ver resultados no.
- El mismo umbral para adoptar variantes evita complicar el pipeline por mejoras que podrían ser ruido.
- `speechiness`, `liveness` e `instrumentalness` van de 0 a 1, donde `log1p` es casi una línea recta, y `loudness` es negativa: el logaritmo simple solo ayudaría a `duration_ms`. Yeo-Johnson generaliza el logaritmo, admite ceros y negativos y ajusta su intensidad por columna.
- El 2×2 muestra el efecto de cada técnica por separado y combinadas con solo 3 entrenamientos extra.
- Como el notebook se regenera de todos modos, cerrar las fugas conocidas ya no cuesta nada extra.

## Alternativas descartadas
- Dejar el notebook como estaba y documentar los cuatro puntos como mejoras — era la recomendación por tiempo; el usuario prefirió probarlos.
- Fijar la red mediana a mano — sin criterio reproducible.
- `log1p` solo en `duration_ms` — deja 4 columnas sesgadas igual.
- Adoptar cualquier mejora, por pequeña que sea — confunde ruido con efecto.
- Eliminar solo las grabaciones idénticas, o no tocar la limpieza — quedaba ambigüedad o fuga conocida.

## Consecuencias
- El modelo reportado y todos los números cambian respecto a `1a5fb21`; el total de canciones baja de 7,814 a unas 7,760 (lo que salga, sin forzar).
- Cambiar la regla de selección después de haber visto test con otra red es delicado: se justifica solo con validación y se declara como limitación.
- La validación se usa para más elecciones (rejilla + 2×2): su métrica es algo más optimista; test sigue usándose una sola vez.
- 15 entrenamientos en total (9 + 3 + 2 semillas + 1 sin dropout).

## Nota tras la re-ejecución (2026-11-28)
Con la limpieza estricta y la red mediana, la variación entre semillas medida es ±0.013 de macro-F1 en validación (antes ±0.004 con la red grande). El umbral de 0.01 ya no es "dos veces el ruido" sino del mismo orden. La elección no depende del valor exacto del umbral: las dos candidatas difieren en 0.0016 y la tercera corrida queda a casi 0.04. Con el margen que sugeriría el ruido nuevo (≈ 0.026) el resultado sería el mismo: red mediana y ninguna variante del 2×2 adoptada. El notebook lo anticipa en D-19 y D-22 y lo declara en 5.5, 5.6 y la sección 7.
