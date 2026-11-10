# RF08 — executar a avaliação do RAG

Os comandos reutilizam os serviços reais do app. Os testes usam um servidor Ollama simulado e dados **sintéticos**; seus números não demonstram as metas acadêmicas. Os templates versionados (`rag/enem-queries.template.jsonl` e `rag/chat-queries.template.jsonl` neste repositório, padrão do `rag-eval`) contêm **40 + 20 consultas candidatas sintéticas, sem gabarito e sem revisão humana**. A equipe precisa revisá-las ou substituí-las e julgar relevância.

Contrato e fórmulas: [`specs/technical/rag-evaluation.md`](https://github.com/julsales/Logbook/blob/main/specs/technical/rag-evaluation.md). Dependência: RF01 / PR #112. Não precisa esperar RF02, classificador ou benchmark de latência.

## 1. Preparar os corpora em um workspace de experimento

Use `ml-experiments/workspace.sqlite3`, nunca o workspace real do aluno. Com Ollama local e os modelos já instalados, importe o ENEM pelo procedimento RF01 no README de ML. Importe uma pasta de Markdown autorizada para o corpus do chat:

```powershell
go run ./cmd/logbook-ml rag-index -dir "C:\caminho\corpus-curado"
```

`rag-index` reutiliza a importação com proteção de caminhos e o indexador/embedding do app. Sem `-dir`, reindexa as notas já presentes no experimento. Fontes KB já aprovadas e indexadas nesse workspace também entram na avaliação. O ENEM fica separado.

Confira o total importado/embutido, a origem e a versão do dataset. O avaliador registra o total real; não altera a seleção para fabricar uma contagem esperada. Não há download automático de pesos. Registre também a versão do Ollama, o digest dos modelos e a configuração de geração junto aos artefatos da execução; a CLI registra os ids dos modelos.

## 2. Exportar inventário e julgar relevância

```powershell
go run ./cmd/logbook-ml rag-eval -prepare -out ml-experiments/rag-annotation
```

Esse passo não chama o modelo nem calcula métricas. Exporta `enem-corpus.jsonl`, `chat-corpus.jsonl`, os fingerprints e cópias das consultas com o corpus preenchido e revisão pendente. O campo `id` de cada item do inventário é o valor usado em `relevant_ids`.

Sem consultar o ranking, a equipe revisa as consultas, lê o corpus e preenche todos os `relevant_ids`, `judged_by` (use um identificador de avaliador) e `reviewed: true`. Mantenha `data_kind: synthetic` quando a consulta continuar derivada do template. Consultas originalmente escritas pela equipe podem ser marcadas `real`. Versione apenas o conjunto revisado e autorizado, em arquivos próprios; não declare os templates aprovados sem fazer a revisão.

Mudou o corpus, caminho relativo, título ou texto de uma fonte? Refaça o inventário e a revisão dos ids/fingerprints afetados. A identidade inclui tipo de fonte, caminho relativo persistido, posição da ocorrência e conteúdo: arquivos diferentes e parágrafos repetidos não colidem. Reconstruir o mesmo inventário de arquivos com novos ids SQLite preserva a identidade; reimportar com outros nomes de arquivo cria outro inventário. Complete os embeddings antes de congelar esse inventário. Os arquivos de saída precisam ter nomes novos: a ferramenta nunca substitui evidência anterior.

## 3. Rodar recuperação e gerar as 20 respostas

```powershell
$revision = git rev-parse HEAD
go run ./cmd/logbook-ml rag-eval -enem-queries ml-experiments/rag-annotation/enem-queries.jsonl -chat-queries ml-experiments/rag-annotation/chat-queries.jsonl -revision $revision -corpus-kind real -model qwen3:1.7b -out ml-experiments/rag-run-01
```

Use `-corpus-kind synthetic` ou `mixed` se essa for a origem das fontes. Essa classificação é separada da origem das consultas e das respostas geradas. O comando recusa consultas sem revisão, fingerprints antigos e conjuntos com contagem diferente de 40/20. Hit@8 e MRR são reportados por recuperador. MRR usa o ranking elegível completo, sem truncá-lo no limite da interface.

`run.json` guarda os contextos efetivamente usados e as respostas para julgamento. `rater-a.csv` e `rater-b.csv` são planilhas independentes. Tudo permanece local e ignorado pelo Git. Não publique notas privadas ou respostas brutas; isso é evidência para os avaliadores, não um relatório público. Após integrar mudanças de idioma/guard/geração, gere uma nova execução da versão final antes de avaliar o produto.

## 4. Dois humanos preenchem as planilhas

Cada pessoa lê as mesmas 20 perguntas, respostas e fontes em `run.json`, sem ver os julgamentos da outra. Não use um modelo para dar notas.

- Linha `answer`: preencha `faithful` com `true/false`, `1/0` ou `sim/não` e `relevance` com inteiro de 1 a 5. Fidelidade exige que as afirmações sejam apoiadas pelo contexto; relevância mede quanto a resposta atende à pergunta.
- Linha `citation`: preencha `supported` no mesmo formato booleano. Para apoio positivo, copie em `sentence` a afirmação exata da resposta e em `source_excerpt` o trecho literal da fonte capturada que a sustenta. O sistema verifica que cada trecho pertence ao texto correto; a decisão semântica continua sendo humana. Uma referência sem associação justificável recebe `false`.
- Preserve os ids e o identificador do avaliador de cada planilha. O app hoje exibe fontes por turno: esse procedimento avalia apoio dessas referências mediante alinhamento humano, não marcadores inline emitidos pelo modelo.

O protocolo `turn-reference-human-alignment-v2` distingue contexto recuperado, referências exibidas e alinhamentos humanos. A precisão usa apenas as referências exibidas, com os julgamentos dos dois avaliadores; não mede cobertura das afirmações nem precisão de citações inline produzidas pelo modelo. Referências duplicadas com o mesmo id e fontes ausentes do contexto são recusadas. Gere uma nova execução e novas planilhas para essa versão; não reaproveite as planilhas antigas como se já atendessem à exigência de evidência textual.

## 5. Agregar e verificar as metas

```powershell
go run ./cmd/logbook-ml rag-score -run ml-experiments/rag-run-01/run.json -a ml-experiments/rag-run-01/rater-a.csv -b ml-experiments/rag-run-01/rater-b.csv -out ml-experiments/rag-report-01.json
```

O agregador recusa planilhas incompletas, ids repetidos, avaliador duplicado, campos fora da escala, julgamentos de outra execução e evidência alterada. Exige julgamento de toda referência exibida. Fidelidade é conservadora: ambos precisam concordar com o apoio ao conteúdo. Relevância e precisão das referências usam os dois avaliadores; divergências de fidelidade aparecem no relatório.

Após integrar #104, o avaliador usa o mesmo construtor de idioma do app, congela a preferência por execução e registra o código em `output_language`. Sobre a base RF01 anterior a #104, esse campo fica vazio e a execução usa o prompt dessa versão, sem declarar suporte à nova configuração de idioma.

As metas são Hit@8 >= 0,80 e MRR >= 0,50 **em cada recuperador**, fidelidade >= 0,80, precisão das referências >= 0,80 e relevância média >= 4/5. O relatório agregado contém métricas, hashes, ids e procedência, sem conteúdo das notas ou respostas. Resultados abaixo da meta são resultados válidos: registre-os e investigue as falhas sem modificar gabaritos para melhorar a pontuação.

**Estado inicial:** ferramenta e fixtures testáveis; corpus final, consultas aprovadas, execução local e dois julgamentos humanos pendentes. Nenhum resultado acadêmico é reivindicado por este PR.
