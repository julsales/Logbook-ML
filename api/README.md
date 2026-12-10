# API de inferência

Serve o classificador `questao_valida` (modelo ENEM) do Model Registry, estágio Production, com a mesma conta que o app faz em Go (`src/mlflow/models.py`).

| Rota | O que faz |
| --- | --- |
| `POST /predict` | Recebe `{"itemId": "...", "features": [8 números]}` e devolve `pInvalid`, `invalid` (bloquear ou não), `threshold`, de onde veio o modelo (`modelSource`, `modelVersion`) e `labelSource`. Grava a inferência. |
| `POST /best-of-n` | Recebe `{"baseId": "...", "candidates": [{"itemId": "...", "features": [...]}, ...]}` (as N candidatas da mesma questão-base) e devolve a pontuação de cada uma, `chosenIndex` (a de menor `pInvalid`, se passa do limiar) e `fallbackToOriginal` (verdadeiro quando nenhuma passa: o app serve a questão original do ENEM, [ADR 0016](../docs/decisions/0016-the-app-serves-the-best-of-n-candidates-with-a-fallback-to-the-original-question.md)). |
| `GET /predictions?limit=50&offset=0` | Lista as inferências gravadas, as mais recentes primeiro. |
| `GET /health` | Estado do modelo e quantas inferências há. |
| `GET /metrics` | Requisições, erros (status 400 ou maior) e latência p50, p95 e máxima por rota desde que a API subiu. Fica em memória, então zera quando ela reinicia, e não conta `/health` nem o próprio `/metrics`. É JSON, não o formato do Prometheus. |

Os oito atributos de embedding (`FEATURE_NAMES` em `src/mlflow/models.py`) vêm do pipeline (`src/enem/embeddings.py`, mesmo cálculo do `classify-features` do Logbook); esta API só aplica o classificador. Um modelo treinado com rótulos *silver* devolve `labelSource: "silver"` (veja o [ADR 0015](../docs/decisions/0015-silver-labels-only-test-the-pipeline.md)): serve para testar, não é resultado.

## Modelo

Em ordem: `VALIDITY_MODEL_PATH` (um `validity-model.json`), o Registry (`models:/logbook-enem-validade/Production`) e `data/validity-model.json`. Sem nenhum, as rotas respondem 503. As inferências ficam em `mlruns/predictions.db` (mude com `PREDICTIONS_DB`).

## Rodar

```bash
docker compose up --build api            # http://127.0.0.1:8000/docs
# ou, na máquina:
pip install -r requirements.txt -r api/requirements.txt
uvicorn main:app --app-dir api --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"itemId":"q1","features":[0.8,0.7,0.5,0.2,0.6,0.7,2.1,1.5]}'
```

Testes: `cd api && python3 -m unittest -v` (rodam também em `src/testes.sh`).

Os atributos seguem o `featureNames` do modelo. Um modelo com os atributos lexicais (42 no modelo silver) aceita o vetor completo ou só os 8 de embedding mais `item` e `base` (o item derivado e a questão-base), de onde a API calcula os lexicais com `src/enem/atributos_lexicais.py`; o vetor completo fica gravado em `/predictions`.
