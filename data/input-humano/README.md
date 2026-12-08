# data/input-humano

Batches with human-reviewed labels, kept apart from `data/input/` because the pipeline never mixes human and silver labels in one run ([0015](../../docs/decisions/0015-silver-labels-only-test-the-pipeline.md)).

| Batch | What it is |
| --- | --- |
| `lote-py/` | The 363 items of `lote-py` that have stored embedding features, with the final labels of [0024](../../docs/decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md). Written by `python3 src/geracao/rotulos_finais.py` from `data/labeling/lote-py/`; do not edit by hand. |

```bash
INPUT_DIR=data/input-humano python3 src/pipeline/run.py                       # 42 features
ATRIBUTOS_ERROS=1 INPUT_DIR=data/input-humano python3 src/pipeline/run.py     # + 11 error flags (training only, ADR 0025)
```
