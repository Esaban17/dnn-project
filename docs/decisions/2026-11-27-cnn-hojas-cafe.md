# CNN: enfermedades en hojas de café, desde cero + transfer learning

- **Estado**: Aceptada
- **Fecha**: 2026-11-27
- **Feature / PR**: 02-cnn
- **Decidió**: usuario

## Contexto
El enunciado pide una CNN de visión, permite transfer learning si se explica qué es pre-entrenado y advierte contra datasets demasiado grandes.

## Decisión
Usar `brainer-fp66/coffee-leaf-diseases` (Hugging Face, ~2,200 fotos, 5 clases, ya dividido 70/15/15). Modelo principal: CNN propia entrenada desde cero con augmentation. Comparación: red pre-entrenada reentrenando solo la capa final.

## Por qué
- Relevancia regional (el café es cultivo clave en Guatemala) y originalidad.
- Pocos datos obligan a trabajar overfitting y augmentation, que es el contenido del curso.
- La comparación con transfer learning muestra el efecto real de la escasez de datos sin que el modelo principal deje de ser implementación propia.

## Alternativas descartadas
- JMuBEN, 58.5K imágenes (CC BY 4.0) — demasiado grande y con posible fuga por copias aumentadas (sin confirmar).
- EuroSAT — benchmark conocido, menos original.
- Hojas de frijol — dataset de tutoriales, al límite de la regla "no hello world".
- Solo desde cero / solo transfer learning — el primero arriesga accuracy bajo sin referencia; el segundo deja poca implementación propia.

## Consecuencias
- Licencia no especificada y procedencia poco documentada: las imágenes se descargan, no se redistribuyen, y se declara en el README.
- Descarga de 1.7 GB; conviene redimensionar una sola vez y cachear.
- Dos entrenamientos en un notebook.
