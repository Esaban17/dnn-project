# MLP: clasificar género musical con Spotify Tracks

- **Estado**: Aceptada
- **Fecha**: 2026-11-27
- **Feature / PR**: 01-mlp
- **Decidió**: usuario

## Contexto
El enunciado pide un MLP sobre datos tabulares, prohíbe datasets "hello world" y exige matriz de confusión en clasificación. Sin credenciales de Kaggle, el dataset debe bajarse de una fuente abierta.

## Decisión
Usar `maharshipandya/spotify-tracks-dataset` (Hugging Face, 114,000 filas, licencia BSD) para clasificar el género de una canción a partir de sus features de audio, sobre un subconjunto de ~10 géneros.

## Por qué
- Clasificación multiclase encaja con todas las visualizaciones obligatorias.
- 114 géneros con solo features de audio no es aprendible (`latin` vs. `latino`); un subconjunto separable sí.
- Tema propio y más original que los ejemplos del enunciado.

## Alternativas descartadas
- Deserción estudiantil (UCI 697) — era la recomendada; el usuario prefirió Spotify.
- Intención de compra online (UCI 468) — tema genérico.
- Predecir popularidad (regresión o "¿es un hit?") — señal débil y sin matriz de confusión en el caso de regresión.

## Consecuencias
- 24,259 filas son la misma canción en varios géneros: hay que eliminarlas antes de dividir o habrá fuga entre train y test.
- La lista de géneros es una decisión propia que cambia la dificultad; se documenta en el notebook.
