# RAG, recuperação do ENEM (RF08), 2026-12-08

Só o recuperador do ENEM. O chat geral fica pendente (falta a pasta de notas) e o julgamento humano das respostas também.

| Métrica | Valor | Meta |
| --- | --- | --- |
| Hit@8 | 0,750 (30 de 40) | ≥ 0,80, não atingida |
| MRR | 0,477 | ≥ 0,50, não atingida |

| Área (10 consultas cada) | Hit@8 | MRR |
| --- | --- | --- |
| natureza | 0,80 | 0,68 |
| matemática | 0,80 | 0,45 |
| humanas | 0,80 | 0,58 |
| linguagens | 0,60 | 0,20 |

Método (ADR 0063 do Logbook): cada consulta foi escrita por um modelo local a partir de uma questão sorteada, que é o único item relevante. Consultas sintéticas.

- Commit do Logbook: `ba1501bd0da191f7d7903994700228d529333d73`
- Corpus: 1662 questões só de texto de `data/enem/` (todas as edições, 2024 incluída), embutidas com `nomic-embed-text` (`0a109f422b47`)
- Consultas: `qwen3:14b` (`bdbd181c33f2`), semente 1, Ollama 0.40.16, nenhuma fonte descartada
- Um primeiro conjunto, escrito pelo `qwen3:1.7b`, foi descartado antes de qualquer medição: tinha assuntos vagos e consultas em inglês

```bash
go run ./cmd/logbook-ml enem-import -dir ../Logbook-ML/data/enem
go run ./cmd/logbook-ml rag-queries -enem-only -model qwen3:14b -out ../Logbook-ML/data/evals/rag/2026-12-08-enem
go run ./cmd/logbook-ml rag-eval -enem-only -retrieval-only -enem-queries ../Logbook-ML/data/evals/rag/2026-12-08-enem/enem-queries.jsonl -revision ba1501b -corpus-kind real -out ../Logbook-ML/data/rag-run-01
python3 src/rag/relatorio.py --run data/rag-run-01/run.json
```
