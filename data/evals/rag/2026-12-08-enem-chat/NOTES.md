# RAG, recuperação do ENEM e do chat (RF08), 2026-12-08

O relatório do dashboard (`data/rag-report.json`) vem desta rodada. O julgamento humano das respostas segue pendente.

| Recuperador | Consultas | Corpus | Hit@8 (meta ≥ 0,80) | MRR (meta ≥ 0,50) |
| --- | --- | --- | --- | --- |
| ENEM | 40 | 1662 questões | 0,750, não atingida | 0,477, não atingida |
| Chat geral | 20 | 67 trechos de 3 notas | 1,000, atingida | 0,867, atingida |

O corpus do chat é pequeno: 8 resultados são cerca de 12% dele, então o número do chat não se compara ao do ENEM.

Método (ADR 0063 do Logbook): cada consulta foi escrita por um modelo local a partir de um item sorteado, que é o único relevante. Consultas sintéticas.

- Commit do Logbook: `a10339f`
- Consultas do ENEM: as mesmas de `../2026-12-08-enem/`
- Consultas do chat: `qwen3:14b` (`bdbd181c33f2`), semente 1, 1 fonte descartada; 24 dos 67 trechos tinham 120 caracteres ou mais
- Embeddings: `nomic-embed-text` (`0a109f422b47`), Ollama 0.40.16
- As notas são anotações de estudo reais. Elas, as consultas do chat e o `run.json` ficam fora do git

```bash
go run ./cmd/logbook-ml rag-index -dir <pasta-de-notas>
go run ./cmd/logbook-ml rag-queries -chat-only -model qwen3:14b -out ../Logbook-ML/data/rag-run-02-queries
go run ./cmd/logbook-ml rag-eval -retrieval-only -enem-queries ../Logbook-ML/data/evals/rag/2026-12-08-enem/enem-queries.jsonl -chat-queries ../Logbook-ML/data/rag-run-02-queries/chat-queries.jsonl -revision a10339f -corpus-kind real -out ../Logbook-ML/data/rag-run-02
python3 src/rag/relatorio.py --run data/rag-run-02/run.json
```
