# CNN: diseño del modelo, de los experimentos y de la demostración del atajo

- **Estado**: Aceptada
- **Fecha**: 2026-11-30
- **Feature / PR**: 02-cnn
- **Decidió**: usuario (las marcadas "orquestador" las tomó el flujo y se le explicaron)

## Contexto
Al explorar las fotos de café se midió (en la partición de test) que el fondo delata la clase: Phoma 100% y Miner 98.6% sobre fondo claro de estudio, Rust 55.1%, Healthy 35.4% y Red Spider Mite 0% (todas en campo). La resolución original también se correlaciona con la clase. Una CNN puede acertar mirando el fondo en vez de la lesión (aprendizaje por atajo). Hay 1,511 fotos de train y la clase Red Spider Mite tiene 116.

## Decisión
- **Atajo del fondo**: se mantiene el dataset; el atajo se mide y se demuestra, no se neutraliza.
- **CNN propia**: una arquitectura de 4 bloques (16→32→64→128 filtros), entrenada sin y con data augmentation.
- **Transfer learning**: ResNet18 pre-entrenada en ImageNet, todo congelado salvo una capa final nueva.
- **Optimizador**: SGD con momentum.
- **Augmentation**: volteo horizontal y vertical, rotación ±15°, zoom/recorte aleatorio (80–100%), brillo y contraste ±20%; sin cambio de tono.
- **Dropout**: 0.3 antes de la capa final, igual en las dos variantes.
- **Semillas**: 3 (42, 43, 44) en ambas variantes de la CNN propia.
- **Orquestador — forma de la CNN**: kernel 3×3 con padding 1, una convolución + batch norm + ReLU por bloque, max pooling 2×2, global average pooling y `Linear(128, 5)`.
- **Orquestador — entrada**: 224×224 redimensionando la foto completa; caché local tras la primera descarga.
- **Orquestador — learning rate**: se prueban 0.001, 0.01 y 0.1 con la CNN con augmentation; la variante sin augmentation usa el elegido.
- **Orquestador — demostración del atajo**: baseline de regresión logística con el color de un marco de 16 px; baseline con solo ancho y alto originales; accuracy por tipo de fondo dentro de Healthy y Rust; Grad-CAM a mano sobre fotos de test elegidas al azar con semilla, con la fracción del mapa que cae en el borde.
- **Orquestador — ResNet18**: mismos tres learning rates y tres semillas, sobre features precalculadas.
- **Orquestador — incertidumbre**: intervalos de confianza por bootstrap sobre test.
- **Orquestador — desbalance**: sin corregir; macro-F1 y recall de Red Spider Mite.
- **Orquestador — duplicados**: por hash del contenido; los que crucen particiones se quitan de train.
- **Orquestador — miniaturas**: el notebook muestra fotos reducidas citando la fuente (la ficha del dataset indica uso académico/educativo, sin licencia formal).
- **Orquestador — presupuesto**: ~15 minutos de ejecución; si no cabe se recortan épocas, luego semillas de la variante sin augmentation, y por último se acepta más tiempo. La resolución no se toca.

## Por qué
- Demostrar el atajo convierte un defecto del dataset en análisis: sin esa medición, un accuracy alto sería engañoso.
- Sin/con augmentation es el concepto clave cuando hay pocas imágenes y se ve directamente en las curvas.
- Congelar todo salvo la capa final deja claro qué es pre-entrenado y qué es propio, y casi no puede sobreajustar.
- No se cambia el tono porque el color de la lesión es señal (la roya es anaranjada).
- El mismo dropout en ambas variantes hace que la comparación mida solo el augmentation.
- Tres semillas en ambas variantes evitan confundir el efecto del augmentation con el ruido de la inicialización; en el MLP ese ruido fue de ±0.013.
- Global average pooling deja ~100 mil parámetros para 1,500 fotos y da un mapa 14×14 que Grad-CAM usa directamente.
- Con 330 fotos de test (26 de la clase minoritaria) las diferencias pequeñas son ruido; el bootstrap lo cuantifica.

## Alternativas descartadas
- Enmascarar el fondo, quitar Red Spider Mite o cambiar de dataset — más código frágil, atajo que persiste, o perder la relevancia local y tiempo.
- Comparar profundidades de CNN — más entrenamientos de imágenes con menos tiempo disponible.
- Fine-tuning completo o en dos etapas — más accuracy probable, pero más tiempo y riesgo de sobreajuste.
- Adam — era la recomendación (evita buscar el learning rate); el usuario prefirió SGD con momentum.
- Augmentation fuerte con cambios de color — puede borrar la diferencia de color entre enfermedades.
- Sin dropout o dropout 0.5 — menos regularización, o demasiada para una red pequeña.
- Una semilla, o tres solo con augmentation — sin medida del ruido, o comparación injusta.
- Aplanar hacia una capa densa — unos 25 mil valores de entrada a la capa final: sobreajuste.

## Consecuencias
- 8 entrenamientos de la CNN propia (3 de learning rate, 2 semillas extra con augmentation, 3 sin augmentation), más la ResNet.
- El accuracy final se interpreta con cautela: parte puede venir del fondo.
- La comparación CNN propia vs. ResNet no es del todo pareja (una usa augmentation y la otra features precalculadas sin augmentation); se declara.
- El atajo se detectó midiendo en test durante la exploración; no motivó ninguna elección de modelo, pero se declara.

## Confirmado por el usuario tras la revisión (2026-11-30)
La primera versión del notebook fue aprobada por el revisor, que pidió confirmar varios puntos que el spec no fijaba. El usuario los aceptó tal como están:
- **Orientación EXIF sin aplicar.** Las fotos se decodifican tal cual; las que traen rotación EXIF (en train, el 100% de Red Spider Mite y alrededor del 70% de Healthy y de Rust) se quedan giradas, 90° o 180° según la etiqueta. Es otra pista de cámara ligada a la clase y queda como limitación, coherente con "medir el atajo, no neutralizarlo". Alternativa descartada: enderezarlas, que obliga a regenerar el caché y reentrenar todo.
- **Umbral de "fondo claro" por Otsu**, calculado con train, para separar fotos de estudio y de campo. Alternativas: umbral fijo o k-means de 2 grupos.
- **Usos de test fuera del notebook, declarados**: en un prototipo se miró la fracción de fondo claro por clase en test para comprobar el umbral, y se añadieron tablas de reporte tras ver cifras de test de ejecuciones previas. No cambiaron modelo, hiperparámetros ni reglas.
- **No determinismo de MPS: se declara, sin segunda iteración.** En siete ejecuciones el learning rate elegido alternó entre 0.01 y 0.1 y el recall de Red Spider Mite en test varió entre 0.33 y 0.83. El notebook dice qué conclusiones se repitieron. Alternativas descartadas por tiempo: elegir el learning rate con 3 semillas, o además subir el tope de 40 épocas (varios entrenamientos llegan al tope sin converger).
- **Convenciones de implementación**: zoom 0.8–1.0 como fracción del área, relleno por reflejo al rotar y convoluciones sin sesgo (la batch norm ya tiene el suyo).
- **`pillow`** se importa y no figuraba en `requirements.txt` (llega con torchvision y matplotlib); se agrega al cerrar el proyecto.
