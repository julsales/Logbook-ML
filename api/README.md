# API de inferência

A criar: `POST /predict` recebe uma questão derivada e devolve se ela é válida, com a probabilidade, usando o mesmo classificador do app (`src/ml/validity`); `GET /predictions` lista as inferências gravadas. Veja [`../docs/requisitos.md`](../docs/requisitos.md).
