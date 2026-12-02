# Proyecto Final DS405 — Deep Learning

Repo de un curso: cuatro notebooks de PyTorch en la raíz (`01_MLP.ipynb`, `02_CNN.ipynb`, `03_RNN.ipynb` y `04_Transformer.ipynb`, el punto extra), más `README.md`. La rúbrica está en el PDF del enunciado (local, no versionado).

## Reglas del proyecto

- **Las decisiones las toma el usuario.** Si una tarea requiere elegir algo con alternativas reales (arquitectura, loss, optimizador, división de datos, manejo de desbalance, hiperparámetros), no lo elijas en silencio: repórtalo como punto de decisión con sus alternativas. Lo que sí se decida queda en `docs/decisions/`.
- Cada decisión de diseño se explica en una celda markdown del notebook: qué se eligió, por qué y cuál era la alternativa.
- Idioma: markdown y comentarios en español; identificadores en inglés.
- Los notebooks se versionan **con sus salidas** (el evaluador los lee en GitHub).
- Los datos se descargan desde el notebook a `data/`; nunca se versionan datos ni checkpoints.
- Dispositivo: `cuda` → `mps` → `cpu`. Semillas fijas (`random`, `numpy`, `torch`).

## Flujo (feature-workflow adaptado)

Ver `docs/decisions/2026-11-27-flujo-adaptado-notebooks.md`. Un branch y un PR por notebook. No hay CI: el merge lo aprueba el usuario.

El `README.md` y cualquier texto que cite resultados también pasan por `spec-reviewer` antes del merge (regla R11 de `REVIEW.md`): las cifras y afirmaciones se copian de las salidas guardadas, no se parafrasean de memoria.

## Verificación local

Sustituye al E2E con Playwright: ejecutar el notebook completo desde un kernel limpio y guardar las salidas.

```bash
uv run jupyter nbconvert --to notebook --execute --inplace 01_MLP.ipynb
```

Pasa si termina sin errores y el notebook contiene las visualizaciones obligatorias del enunciado.

## Deploy

No hay. La entrega es pegar el enlace del repo en GES.
