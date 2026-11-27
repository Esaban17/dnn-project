# Entorno: uv + Python 3.12 + requirements.txt

- **Estado**: Aceptada
- **Fecha**: 2026-11-27
- **Feature / PR**: proyecto completo
- **Decidió**: flujo (explicada al usuario)

## Contexto
El Python del sistema es 3.9.6 y no tiene PyTorch. El evaluador puede querer correr los notebooks en Colab.

## Decisión
Entorno local con `uv` y Python 3.12; dependencias en un único `requirements.txt`. El código elige dispositivo en orden `cuda → mps → cpu`.

## Por qué
- `requirements.txt` funciona igual con `uv`, `pip` y Colab: un solo archivo.
- El orden de dispositivos hace que el mismo notebook corra en el Mac (MPS) y en Colab (CUDA).

## Alternativas descartadas
- Trabajar solo en Colab — el entorno y los datos se pierden en cada sesión.
- `pyproject.toml` + lockfile — más reproducible, pero Colab no lo usa directamente.

## Consecuencias
Versiones sin fijar con exactitud: si una versión futura rompe algo, se fijan en `requirements.txt`.
