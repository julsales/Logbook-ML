# data

Dados e resultados da trilha de ML. O treino (`src/`) e a linha de comando do Logbook (`go run ./cmd/logbook-ml ...`, com `LOGBOOK_ML_DATA` apontando para cá) escrevem aqui, e o dashboard (`app`) lê daqui.

Entra no git: o dataset do ENEM mesclado (`enem/`, de `src/enem/enem_dataset.py`), questões base e derivadas, planilhas dos anotadores (`labeling/`), `labelled.jsonl`, atributos, relatórios (`*-report.json`, `*-eval.json`, `bench.json`), as notas do plano B e as rodadas congeladas em `evals/<enem|socratic|rag|bench>/<AAAA-MM-DD>-<nome>/` (com um `NOTES.md` dizendo o commit, os modelos e as flags). A raiz de `data/` também guarda o snapshot da última execução do pipeline (`validity-report.json`, `enem-eval.json`, `filtro-eval.json`, `pipeline-run.json`, `pipeline-status.json`, `pipeline-run.log` e `features.jsonl`), sobrescrito a cada rodada, para o dashboard público do Streamlit Cloud abrir com dados.

Fica fora do git (veja o `.gitignore` da raiz): o workspace de experimento, os downloads de modelos (`data/`, `model/`, `enem-model.json.gz`), os modelos treinados (publicados no Hugging Face) e os pacotes de evidência do RAG, que trazem trechos de notas reais.

Os anotadores não devem abrir `labeling/items.jsonl` nem `socratic-blind-key.csv` antes de terminar as planilhas, porque eles desfazem o cegamento. A `socratic-blind-key.csv` nem entra no git (nem em `data/` nem nas rodadas de `evals/socratic/`): fica só na máquina de quem rodou a avaliação. Todo texto gerado por LLM aqui é sintético, mesmo com rótulos humanos.
