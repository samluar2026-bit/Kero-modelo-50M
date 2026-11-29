# Kero AI 50M

Proyecto experimental para entrenar desde cero un modelo de lenguaje pequeño, orientado al español y a la generación de código web.

## Estado actual

- Arquitectura GPT causal implementada en PyTorch.
- Configuración inicial de aproximadamente 50 millones de parámetros.
- Tokenizador BPE entrenable desde un corpus local.
- Script de entrenamiento con checkpoints reanudables.
- Script de generación de texto.
- API HTTP básica con FastAPI.

**Importante:** el repositorio contiene el código, no un modelo ya entrenado. Los pesos se generan al entrenar y no se suben a GitHub. Un modelo de 50M parámetros sin entrenamiento no sabe conversar todavía.

## Requisitos

Python 3.10 o superior. Para entrenar de forma práctica se recomienda una GPU compatible con PyTorch; en CPU solo sirve para pruebas pequeñas.

```bash
pip install -r requirements.txt
```

## Preparar datos

Crea `data/corpus.txt` con texto que tengas permiso para usar. Un documento o ejemplo por línea. No incluyas datos personales, contraseñas ni contenido con derechos de autor que no tengas permiso para utilizar.

Entrena el tokenizador:

```bash
python -m kero_ai.tokenizer train --input data/corpus.txt --output artifacts/tokenizer.json
```

Entrena el modelo:

```bash
python train.py --data data/corpus.txt --tokenizer artifacts/tokenizer.json --steps 1000
```

Los checkpoints se guardan en `checkpoints/` y permiten reanudar el entrenamiento con `--resume`.

Genera texto:

```bash
python generate.py --checkpoint checkpoints/latest.pt --tokenizer artifacts/tokenizer.json --prompt "Hola, soy Kero"
```

## Diseño inicial

- Decoder Transformer causal.
- 12 bloques, dimensión 512, 8 cabezas de atención.
- Vocabulario BPE de 24.000 tokens.
- Longitud de contexto inicial: 1.024 tokens.
- Embeddings de entrada y salida compartidos.

El número real de parámetros se puede comprobar ejecutando:

```bash
python -c "from kero_ai.model import KeroConfig, KeroLM; m=KeroLM(KeroConfig()); print(sum(p.numel() for p in m.parameters()))"
```

## Licencia

Pendiente de elegir una licencia antes de distribuir o reutilizar el código.
