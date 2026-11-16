# Trilha de ML — planejamento das tarefas restantes

Plano das tarefas de Machine Learning da revisão SR1 ([`docs/Logbook_Revisao_SR1.pdf`](Logbook_Revisao_SR1.pdf), contrato em [`specs/features/ml-track.md`](https://github.com/Logbook-Team/Logbook/blob/main/specs/features/ml-track.md), ambos no PR #112). O status vivo de cada tarefa fica nas issues (Linear ↔ GitHub); este arquivo descreve **o que cada uma deve ser** e em que ordem.

## Estado do código em 2026-11-08

| # | Tarefa | Linear | GitHub | PR / estado |
| --- | --- | --- | --- | --- |
| 1 | RF01 — importar o ENEM e recuperar pelo submodelo | LOG-13 | #116 | #112 — mesclado |
| 2 | RF02 — gerar 3 questões derivadas por questão base | LOG-14 | #117 | #113 — mesclado |
| 3 | RF03 — rotulagem cega e Kappa de Cohen | LOG-15 | #118 | #114 — rascunho, base `main` |
| 4 | RF04 — classificador vs baselines, CV agrupada, teste 2024 | LOG-16 | #119 | #115 — rascunho, sobre #114 |

Como rodar cada passo: `docs/README.md`. #112 e #113 foram mesclados em 2026-10-28. Mesclar #114 antes de redirecionar #115 para `main`. As metas experimentais (888 rótulos, κ ≥ 0,60 e desempenho no teste de 2024) precisam de evidência própria; a implementação dos comandos não comprova esses resultados.

## Entregas restantes

O #115 já contém a biblioteca do filtro RF06 (`PairFeatures`, `NewFilter` e `Check`) e seus testes. A integração no app e a avaliação com o modelo real continuam pendentes.

### 5. RF06 — filtro do classificador no app · LOG-17 / #120
- Embarcar o modelo exportado pelo RF04 (`validity-model.json`) e carregá-lo com `validity.LoadClassifier`; recusar modelo com lista de features diferente da build.
- Calcular as features na geração (mesmo modelo de embedding), guardar P(inválida) e a decisão em cada questão derivada.
- Sem modelo ou sem embeddings: manter as questões marcadas como "não filtradas", sem bloquear o quiz.
- Testes: reprovadas nunca chegam ao quiz nem aos flashcards; ausência do modelo degrada sem erro.
- Aceite: filtro antes do quiz e dos flashcards. MUST (vira SHOULD se o prazo apertar).

### Contrato RF06 ↔ RF05 (LOG-17 entrega, LOG-18 consome)

Definido de antemão para lfan (RF06) e tcq (RF05) trabalharem em paralelo sem combinar nada. Já está implementado na biblioteca incluída no #115, em `src/ml/validity/filter.go`:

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
- Textos e embeddings: `validity.PairFeatures`, já compartilhado pelo treino (`buildExamples` em `src/logbook-ml/classify.go`) e pelo filtro no #115, usa `ai.EmbedModel` em um lote por chamada.
- Falhas: sem classificador ou com o embedding indisponível, todos os pares saem `Unfiltered` com `err == nil`, para nunca bloquear o quiz. Só o cancelamento do contexto devolve erro (`ctx.Err()`).
- Uso no RF05: `Approved` e `Unfiltered` podem ir para o quiz e para a proposta de flashcards; `Rejected` nunca. O RF05 declara a interface no próprio pacote (`Check(...)`) e usa um fake até o RF06 entrar.
- Persistência: a migração do RF05 cria em cada questão derivada `p_invalid REAL NULL`, `filter_decision TEXT NOT NULL CHECK (filter_decision IN ('approved','rejected','unfiltered'))` e `filter_model TEXT NULL`. O RF06 não cria tabela.

### 6. RF05 + RF07 — quiz com questões do ENEM e flashcards no FSRS por área · LOG-18 / #121
- O desacoplamento do quiz (#109 / LOG-10) já foi mesclado em 2026-10-23. Consome o filtro do RF06 pelo contrato acima.
- RF05: para a nota aberta, recuperar questões do ENEM relacionadas, gerar as derivadas em job assíncrono (eventos Wails, cancelável) e servir as aprovadas como fonte de quiz independente dos flashcards.
- RF07: aprovadas viram flashcards **só após confirmação do usuário**, agendadas pelo FSRS existente; cada cartão guarda área e questão base para o histórico por área.
- Migração para questões derivadas persistidas; importação do dataset por seletor nativo de pasta; regenerar bindings.
- Aceite: quiz funcionando com questões do ENEM; histórico de revisões por área. MUST.

### 7. RF08 — avaliação do RAG · LOG-19 / #122
- Conjuntos versionados: 40 consultas do submodelo (texto de nota → questões do ENEM relevantes) e 20 perguntas do chat geral (→ trechos relevantes).
- `logbook-ml rag-eval`: Hit@8 e MRR para o recuperador do ENEM e para `rag.Service.Retrieve`.
- Planilhas de julgamento humano (sem LLM avaliador): fidelidade, precisão das citações, relevância 1–5 por dois avaliadores, e um agregador.
- Aceite: Hit@8 ≥ 0,80, MRR ≥ 0,50, fidelidade ≥ 0,80, citações ≥ 0,80, relevância média ≥ 4. MUST.

### 8. RF09 — preparo do SocraticChat e ajuste QLoRA · LOG-20 / #123
- `ml/socratic/` em Python: carregar `facat/Socratic`, inverter papéis (o modelo aprende a próxima pergunta do tutor), filtrar (≈ 4.214 conversas), split por conversa 90/5/5 com semente fixa.
- Teste de plausibilidade: 100 perguntas sorteadas avaliadas por humanos; precisa de ≥ 60% antes do treino (portão da Semana 10).
- Script de treino Qwen3-1.7B + QLoRA (GPU fora do CI), exportar GGUF + Modelfile do Ollama, documentar comando e hiperparâmetros.
- Aceite: plausibilidade aprovada; modelo no Ollama. MUST (SHOULD se a Frente B parar).

### 9. RF10 — avaliação do modelo socrático · LOG-21 / #124
- 60 cenários reais com questões de 2024, versionados.
- Comparar modelo ajustado vs Qwen3-1.7B com a instrução socrática atual (`internal/chat/modes.go`).
- Métrica principal: turno socrático válido (faz pergunta, não revela o gabarito, em português); McNemar exato p < 0,05; vazamento e português reportados à parte; nota pedagógica cega 1–5; tempo por resposta (≤ 10 s).
- Aceite: relatório nos 60 cenários. MUST (se a Frente B parar, avalia só a instrução atual).

### 10. RF11 — modo socrático com o modelo ajustado · LOG-22 / #125
- Modo socrático usa o modelo ajustado se estiver instalado; senão, o modelo escolhido com a instrução atual.
- Incluir o id do modelo na allowlist sem abrir para nomes arbitrários; manter o escopo da nota e a proteção da nota.
- Coordenar com #92 (steer), #93 (proteção da nota) e #104 (idioma), que mexem no mesmo código de chat e têm outras threads donas.
- Aceite: volta à instrução atual se o modelo faltar. MUST (vira SHOULD).

### 11. RF12 + log loss do FSRS · LOG-23 / #126
- Reproduzir os logs reais de revisão em ordem temporal e comparar o log loss do FSRS com uma previsão constante.
- Indicadores por área sobre uso real: retenção, recuperabilidade média, acerto no quiz do ENEM; painel pequeno seguindo o `DESIGN.md`.
- Aceite: log loss menor que o da previsão constante; indicadores exibidos. SHOULD (primeiro corte).

### 12. Benchmark local e pacote do plano B · LOG-24 / #127
- Medir no hardware mínimo o tempo das 3 derivadas (≤ 30 s; `derive-report` já mede) e da resposta do tutor (≤ 10 s), registrando a máquina.
- Pacote com 20 questões base e derivadas pré-geradas pelo `qwen3:1.7b`, importável no app para a demo sem geração ao vivo; checklist do ensaio da SR2.
- Aceite: relatório no hardware mínimo; demo roda pelo pacote. MUST para a demo.

## Ordem sugerida

1. #112 e #113 já foram mesclados. Concluir a revisão de #114 → mesclar #114 → redirecionar #115 para `main` → concluir a revisão e mesclar #115.
2. Em paralelo: RF08 (só depende do RF01) e RF09 (independente), alinhados ao cronograma das Semanas 9–10 (prova de conceito e portão de continuidade).
3. RF06 e RF05 + RF07 após rotulagem e classificador (Semanas 12–16), depois RF10 e RF11.
4. RF12 e o plano B por último; Semana 17 é reserva.

**Ordem de cortes:** RF12 sai primeiro; RF06 e RF11 viram SHOULD. Se a Frente B parar na Semana 10, RF09 e RF11 viram SHOULD e o RF10 avalia só a instrução atual.

## Fora do escopo

Simulador, estimativa de domínio, Smart Review com modelo próprio, adaptação automática do quiz, sistema embarcado e MQTT. Bootstrap dataset, Airflow, API de inferência, Docker Compose único e dashboard técnico entraram no escopo em 2026-11-11, pela especificação da disciplina ([`requisitos.md`](requisitos.md)). A trilha de Interfaces Ubíquas (Seção 9 do PDF) não faz parte deste plano.
