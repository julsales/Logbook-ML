# Reproduzir a avaliação da busca do RAG (RF08)

Para quem não tem as notas nem as consultas da rodada de 2026-12-08.

- `../rag-corpus/`: o corpus do chat, três notas de estudo (IHC, engenharia de software e visualização de dados), cópia exata, sem dados pessoais. **Não renomeie a pasta nem os arquivos**: o nome da pasta importada e o do arquivo entram na identidade de cada trecho, e as consultas apontam para essas identidades.
- `enem-queries.jsonl`: 40 consultas do ENEM, 10 por área. É o mesmo arquivo de `data/evals/rag/2026-12-08-enem/`.
- `chat-queries.jsonl`: 20 perguntas do chat, uma por trecho sorteado das notas.

Cada consulta foi escrita pelo `qwen3:14b` a partir de um item conhecido, que é o único relevante (`relevant_ids`). São consultas sintéticas; o método está no [ADR 0063 do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0063-rag-retrieval-is-measured-with-queries-derived-from-their-source.md).

## Passos

Precisa do Ollama local com `nomic-embed-text` instalado. Rode a partir de um clone do Logbook com este repositório ao lado (`../Logbook-ML`), depois de importar o ENEM (`enem-import`, em [`docs/README.md`](../../../docs/README.md)):

```bash
go run ./cmd/logbook-ml rag-index -dir ../Logbook-ML/reports/relatorio-sbc/rag-corpus
go run ./cmd/logbook-ml rag-eval -retrieval-only -enem-queries ../Logbook-ML/reports/relatorio-sbc/consultas-rag/enem-queries.jsonl -chat-queries ../Logbook-ML/reports/relatorio-sbc/consultas-rag/chat-queries.jsonl -revision "$(git rev-parse HEAD)" -corpus-kind real -out ../Logbook-ML/data/rag-run-03
```

```bash
python3 src/rag/relatorio.py --run data/rag-run-03/run.json --saida data/rag-report-03.json
```

Confira em `data/rag-run-03/run.json` os `corpus_fingerprints`: `enem` deve ser `eefe9de973f05c112cb92fe60aeed9604852c642adf6e5b83225b4a0072bce14` e `chat` deve ser `e6dad30f7bb4f27f4824aa6623075f013fffde2393714ed0ca8ff1d1d1f01e3f` (67 trechos). Com outro valor o `rag-eval` recusa as consultas.

Resultado da rodada original, com o mesmo modelo de embedding:

| Busca | Hit@8 | MRR |
| --- | --- | --- |
| ENEM, 40 consultas | 0,750 | 0,477 |
| Chat, 20 consultas | 1,000 | 0,867 |

O corpus do chat é pequeno (8 resultados são cerca de 12% dele). Congelado em [`data/evals/rag/2026-12-08-enem-chat/`](../../../data/evals/rag/2026-12-08-enem-chat/NOTES.md).
