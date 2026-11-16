# API de inferência

A criar: `POST /predict` recebe uma questão derivada e devolve se ela é válida, com a probabilidade, usando o classificador em Production no Model Registry, com a mesma conta que o app faz em Go (`src/mlflow/models.py`); `GET /predictions` lista as inferências gravadas. Veja [`../docs/requisitos.md`](../docs/requisitos.md).
