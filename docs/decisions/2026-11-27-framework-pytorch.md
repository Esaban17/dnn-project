# Framework: PyTorch

- **Estado**: Aceptada
- **Fecha**: 2026-11-27
- **Feature / PR**: proyecto completo
- **Decidió**: usuario

## Contexto
El enunciado permite PyTorch, TensorFlow/Keras o ambos.

## Decisión
Los tres modelos se implementan en PyTorch.

## Por qué
- Es el framework de la tarea anterior del curso.
- El loop de entrenamiento se escribe a mano (forward, loss, backward, step): cada concepto queda visible y explicable.
- El mismo código corre en MPS (Mac) y CUDA (Colab).

## Alternativas descartadas
- TensorFlow/Keras — menos código, pero `model.fit()` oculta el loop.

## Consecuencias
Más líneas por notebook; el resumen de arquitectura hay que construirlo (no hay `model.summary()` nativo).
