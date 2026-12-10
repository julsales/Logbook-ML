# Trilha de ML — planejamento das tarefas restantes

Plano das tarefas de Machine Learning da revisão SR1 ([`docs/Logbook_Revisao_SR1.pdf`](Logbook_Revisao_SR1.pdf), contrato em [`docs/specs/ml-track.md`](specs/ml-track.md)). Os números de PR e de issue sem prefixo são do repositório Logbook, onde a trilha ficava até 2026-11-16; o que fica em cada repositório hoje está no [`docs/ml.md` do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/ml.md). As exigências da disciplina (Airflow, API, Compose, relatório SBC) estão em [`requisitos.md`](requisitos.md). O status vivo de cada tarefa fica nas issues (Linear ↔ GitHub); este arquivo descreve **o que cada uma deve ser** e em que ordem.

## Estado em 2026-11-16

| # | Tarefa | Linear | GitHub | Onde está |
| --- | --- | --- | --- | --- |
| 1 | RF01 — importar o ENEM e recuperar pelo submodelo | LOG-13 | #116 | Logbook #112, mesclado |
| 2 | RF02 — gerar 3 questões derivadas por questão base | LOG-14 | #117 | Logbook #113, mesclado; múltipla escolha desde 2026-11-11 |
| 3 | RF03 — rotulagem cega e Kappa de Cohen | LOG-15 | #118 | Logbook #114, mesclado; faltam os rótulos humanos |
| 4 | RF04 — classificador vs baselines, CV agrupada, teste 2024 | LOG-16 | #119 | treino em Python aqui (`src/enem/treino.py`); falta treinar com os rótulos reais |

Como rodar cada passo: [`README.md`](README.md). As metas experimentais (rótulos de dois avaliadores humanos, κ ≥ 0,60 e desempenho no teste de 2024) precisam de evidência própria; a implementação dos comandos não comprova esses resultados.

## Entregas restantes

O filtro RF06 (`PairFeatures`, `NewFilter` e `Check`) está no app, no Logbook, e usa o classificador que vem no download do modelo ENEM. Falta a avaliação com o modelo treinado em dados reais.

### 5. RF06 — filtro do classificador no app · LOG-17 / #120
- Carregar o classificador exportado pelo RF04 (`validity-model.json`, que vai dentro do modelo ENEM baixado) com `validity.LoadClassifier`; recusar modelo com lista de features diferente da build.
- Calcular as features na geração (mesmo modelo de embedding), guardar P(inválida) e a decisão em cada questão derivada.
- Sem modelo ou sem embeddings: manter as questões marcadas como "não filtradas", sem bloquear o quiz.
- Testes: reprovadas nunca chegam ao quiz nem aos flashcards; ausência do modelo degrada sem erro.
- Aceite: filtro antes do quiz e dos flashcards. MUST (vira SHOULD se o prazo apertar).

### Contrato RF06 ↔ RF05 (LOG-17 entrega, LOG-18 consome)

Definido de antemão para lfan (RF06) e tcq (RF05) trabalharem em paralelo sem combinar nada. Já está implementado na biblioteca incluída no #115, em `internal/ml/validity/filter.go` (Logbook):

```go
type Decision string

const (
	DecisionApproved   Decision = "approved"
	DecisionRejected   Decision = "rejected"
	DecisionUnfiltered Decision = "unfiltered" // sem modelo ou sem embeddings
)

type Verdict struct {
	Decision Decision
	PInvalid float64 // P(inválida); 0 quando Unfiltered
	Model    string  // "família params" do classificador; "" quando Unfiltered
}

type Embedder interface {
	Embed(ctx context.Context, model string, texts []string) ([][]float32, error)
}

// NewFilter: classifier nil faz todo veredito sair Unfiltered.
func NewFilter(classifier *Classifier, embedder Embedder) *Filter

// Check devolve um veredito por par, na mesma ordem de pairs.
func (f *Filter) Check(ctx context.Context, base enem.Question, pairs []derived.Pair) ([]Verdict, error)
```

- Limiar: o `Threshold` do classificador exportado pelo RF04; não há limiar por chamada.
- Textos e embeddings: `validity.PairFeatures`, já compartilhado pelo treino (`buildExamples` em `cmd/logbook-ml/classify.go`, Logbook) e pelo filtro no #115, usa `ai.EmbedModel` em um lote por chamada.
- Falhas: sem classificador ou com o embedding indisponível, todos os pares saem `Unfiltered` com `err == nil`, para nunca bloquear o quiz. Só o cancelamento do contexto devolve erro (`ctx.Err()`).
- Uso no RF05: `Approved` e `Unfiltered` podem ir para o quiz e para a proposta de flashcards; `Rejected` nunca. No Logbook, o RF05 consome o filtro por `internal/ml/enemstudy` (`enemstudy.ModelFilter`, que usa o classificador do modelo ENEM baixado).
- Persistência: a migração do RF05 cria em cada questão derivada `p_invalid REAL NULL`, `filter_decision TEXT NOT NULL CHECK (filter_decision IN ('approved','rejected','unfiltered'))` e `filter_model TEXT NULL`. O RF06 não cria tabela.

### 6. RF05 + RF07 — quiz com questões do ENEM e flashcards no FSRS por área · LOG-18 / #121
- O desacoplamento do quiz (#109 / LOG-10) já foi mesclado em 2026-10-23. Consome o filtro do RF06 pelo contrato acima.
- RF05: para a nota aberta, recuperar questões do ENEM relacionadas, gerar as derivadas (múltipla escolha A–E, ADR 0004) em job assíncrono (eventos Wails, cancelável) e servir as aprovadas como fonte de quiz independente dos flashcards.
- RF07: aprovadas viram flashcards **só após confirmação do usuário**, agendadas pelo FSRS existente; cada cartão guarda área e questão base para o histórico por área.
- Migração para questões derivadas persistidas; regenerar bindings. As questões do ENEM chegam pelo download do modelo ENEM; a importação do dataset por seletor de pasta foi removida (ADR 0003 aqui; ADR 0025 no Logbook).
- Aceite: quiz funcionando com questões do ENEM; histórico de revisões por área. MUST.

### 7. RF08 — avaliação do RAG · LOG-19 / #122
- Conjuntos de 40 consultas do submodelo (→ questões do ENEM) e 20 perguntas do chat geral (→ trechos das notas). `logbook-ml rag-queries` gera cada consulta a partir de um item conhecido, que é o relevante.
- `logbook-ml rag-eval`: Hit@8 e MRR para o recuperador do ENEM e para `rag.Service.Retrieve`; `src/rag/relatorio.py` grava o relatório do dashboard.
- Planilhas de julgamento humano (sem LLM avaliador): fidelidade, precisão das citações, relevância 1–5 por dois avaliadores, e um agregador (`src/rag/pontuar.py`).
- Aceite: Hit@8 ≥ 0,80, MRR ≥ 0,50, fidelidade ≥ 0,80, citações ≥ 0,80, relevância média ≥ 4. MUST.

### 8. RF09 — conversas socráticas e ajuste QLoRA · LOG-20 / #123
- `src/socratic/` em Python: gerar conversas socráticas em português e inglês ancoradas em questões do ENEM (sem 2024), nos formatos de nota e busca (substituindo o `facat/Socratic` original; ADRs [0030](decisions/0030-the-socratic-model-trains-on-portuguese-conversations-generated-from-enem-questions.md) e [0031](decisions/0031-the-socratic-model-answers-in-the-language-the-student-writes.md)).
- Critério de promoção (ADR 0030, no lugar do teste de plausibilidade do SocraticChat): nota cega de duas pessoas sobre a planilha cega da avaliação com e sem; média do modelo ≥ 3,5 e as duas preferem o modelo (`src/socratic/nota_cega.py`).
- Script de treino Qwen3-1.7B + QLoRA (GPU fora do CI), exportar GGUF + Modelfile do Ollama (`src/socratic/reproduzir.sh`), documentar comando e hiperparâmetros.
- Aceite: nota cega aprovada; modelo no Ollama. MUST (SHOULD se a Frente B parar).

### 9. RF10 — avaliação do modelo socrático · LOG-21 / Logbook-ML #5
- 60 cenários reais com questões de 2024, versionados.
- Comparar modelo ajustado vs Qwen3-1.7B com a instrução socrática atual do app, em `src/socratic/avaliacao.py`.
- Métrica principal: turno socrático válido (faz pergunta, não revela o gabarito, no idioma do aluno); McNemar exato p < 0,05; vazamento e idioma reportados à parte; nota pedagógica cega 1–5; tempo por resposta (≤ 10 s).
- Aceite: relatório nos 60 cenários. MUST (se a Frente B parar, avalia só a instrução atual).

### 10. RF11 — modo socrático com o modelo ajustado · LOG-22 / #125
- Modo socrático usa o modelo ajustado se estiver instalado; senão, o modelo escolhido com a instrução atual (plano B, ADR 0030 no Logbook).
- Incluir o id do modelo na allowlist sem abrir para nomes arbitrários; manter o escopo da nota e a proteção da nota.
- Coordenar com #92 (steer), #93 (proteção da nota) e #104 (idioma), que mexem no mesmo código de chat e têm outras threads donas.
- Aceite: usa o modelo baixado quando instalado e volta à instrução atual se o modelo faltar. MUST (vira SHOULD).

### 11. RF12 + log loss do FSRS · LOG-23 / #126
- Reproduzir os logs reais de revisão em ordem temporal e comparar o log loss do FSRS com uma previsão constante.
- Indicadores por área sobre uso real: retenção, recuperabilidade média, acerto no quiz do ENEM; painel pequeno seguindo o `DESIGN.md`.
- Aceite: log loss menor que o da previsão constante; indicadores exibidos. SHOULD (primeiro corte).

### 12. Benchmark local e pacote do plano B · LOG-24 / #127
- Medir no hardware mínimo o tempo das 3 derivadas (≤ 30 s; `geracao.py relatorio` já mede) e da resposta do tutor (≤ 10 s), registrando a máquina.
- Pacote com 20 questões base e derivadas pré-geradas offline por `qwen/qwen3-14b` ([ADR 0020](decisions/0020-the-demo-plan-b-pack-is-generated-offline-by-qwen3-14b.md)), importável no app para a demo sem geração ao vivo; checklist do ensaio da SR2.
- Aceite: relatório no hardware mínimo; demo roda pelo pacote. MUST para a demo.

## Ordem sugerida

1. RF01–RF04 já estão mesclados (Logbook #112–#115). Falta rotular, treinar com os dados reais e publicar o modelo ENEM.
2. Em paralelo: RF08 (só depende do RF01) e RF09 (independente), alinhados ao cronograma das Semanas 9–10 (prova de conceito e portão de continuidade).
3. RF06 e RF05 + RF07 após rotulagem e classificador (Semanas 12–16), depois RF10 e RF11.
4. RF12 e o plano B por último; Semana 17 é reserva.

**Ordem de cortes:** RF12 sai primeiro; RF06 e RF11 viram SHOULD. Se a Frente B parar na Semana 10, RF09 e RF11 viram SHOULD e o RF10 avalia só a instrução atual.

## Fora do escopo

Simulador, estimativa de domínio, Smart Review com modelo próprio, adaptação automática do quiz, sistema embarcado e MQTT. Bootstrap dataset, Airflow, API de inferência, Docker Compose único e dashboard técnico entraram no escopo em 2026-11-11, pela especificação da disciplina ([`requisitos.md`](requisitos.md)). A trilha de Interfaces Ubíquas (Seção 9 do PDF) não faz parte deste plano.
