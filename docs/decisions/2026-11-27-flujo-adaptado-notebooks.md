# Flujo de trabajo adaptado a un repo de notebooks

- **Estado**: Aceptada
- **Fecha**: 2026-11-27
- **Feature / PR**: proyecto completo
- **Decidió**: usuario

## Contexto
El `feature-workflow` global asume una app con CI, deploy y pruebas E2E con Playwright. Este repo son tres notebooks y un README, con entrega en menos de una semana.

## Decisión
- Se mantiene: spec, ADRs, un branch y un PR por notebook, subagentes implementadores y `spec-reviewer` por commit con `REVIEW.md`.
- Se sustituye: el E2E por ejecutar cada notebook completo desde un kernel limpio (`nbconvert --execute`).
- Se omite: deploy y verificación en producción.
- Sin CI: cada PR lo aprueba el usuario antes del merge.
- Un notebook por modelo, trabajados uno a la vez (MLP → CNN → RNN), con una ronda de decisiones de diseño del usuario antes de escribir código.
- El PDF del enunciado no se versiona.

## Por qué
- La revisión independiente por commit sigue aportando (fugas de datos, rúbrica incompleta).
- Uno a la vez permite que el usuario decida cada diseño habiendo visto resultados del anterior.

## Alternativas descartadas
- Agregar un CI mínimo para merge automático — un archivo más que mantener en un proyecto de curso.
- Sin flujo, commits directos en main — se pierde la revisión independiente.
- Tres notebooks en paralelo — obligaría a decidir todo de entrada.
- Un solo notebook integrado — demasiado largo; reentrenar todo por cada cambio.

## Consecuencias
Más lento que hacerlo directo. El extra (+15) queda por decidir al terminar los tres obligatorios.
