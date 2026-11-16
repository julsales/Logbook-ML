# Trilha de ML — memória do projeto

> **Registro histórico de 2026-11-08**, de quando a trilha ficava no Logbook. O estado e os números de PR abaixo são daquela data e de lá. Hoje: as decisões da trilha estão em [`decisions/`](decisions/README.md), o plano em [`plan.md`](plan.md), as exigências da disciplina em [`requisitos.md`](requisitos.md) e o que fica em cada repositório no [`docs/ml.md` do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/ml.md). Os motivos dos ajustes da revisão continuam valendo.

Contexto acumulado para quem (pessoa ou agente) continuar a trilha de ML sem precisar perguntar de novo.

## Projeto
- Logbook: app desktop local-first (Wails v2, Go, React/TS, SQLite, Ollama local). Dona: Julia (GitHub `julsales`). Grupo 5 – Projeto 6, CESAR School.
- A revisão SR1 (`docs/Logbook_Revisao_SR1.pdf`) define a trilha de ML: Frente A (questões derivadas do ENEM + classificador `questao_valida` + quiz/flashcards FSRS) e Frente B (modelo socrático QLoRA). Contrato: `docs/specs/ml-track.md`.

## Decisões da Julia (2026-10-20)
- Um PR por tarefa; o PDF não ganha PR próprio (entrou junto com o RF01).
- Implementar até a tarefa 4 (RF01–RF04); da 5 à 12 só planejamento (`docs/plan.md`) e issues no Linear e no GitHub.
- PRs e issues precisam aparecer no Linear.

## Estado
- Mesclados: #112 RF01 e #113 RF02 em 2026-10-28 (Linear LOG-13 e LOG-14, GitHub #116 e #117).
- Em review, como rascunhos: #114 RF03, com base em `main`, e #115 RF04, empilhado sobre #114 (Linear LOG-15 e LOG-16, GitHub #118 e #119). Mesclar #114 antes de redirecionar #115 para `main`. O código disponível não comprova, por si só, as metas experimentais de rotulagem e classificação.
- Planejados: LOG-17 a LOG-24 (GitHub #120 a #127), detalhados em `docs/plan.md`.
- Fora deste trabalho: issues #104 (idioma), #93 (proteção da nota contra injeção), #92 (steer mode), ainda abertas. O pré-requisito de desacoplamento do quiz (#109) foi mesclado em 2026-10-23.

## Convenções
- Linear: workspace `logbook-g5`, projeto Logbook (P-LOG-1), time Engineering (`LOG`). O sync de issues é Linear → GitHub: criar a issue **só no Linear** (criar nos dois duplica). Um PR só aparece no Linear se citar a chave; todo PR leva `Closes LOG-n · Closes #gh` no corpo.
- Os passos que usam o código do app rodam no Logbook por `go run ./cmd/logbook-ml <comando>`, num workspace separado (`data/workspace.sqlite3` daqui, fora do git), nunca no workspace real do aluno. O treino roda aqui em Python. Passo a passo em `docs/README.md`.
- Todo resultado indica se o dado é real ou sintético; 2024 é a única janela de teste e é usada uma vez; CV agrupada por questão base.
- A questão base vai ao modelo como documento delimitado, nunca nas instruções (proteção contra injeção).
- Classe positiva do classificador é "inválida" (o app usa para descartar).

## Motivos dos ajustes da revisão — 2026-11-08

- **#114 / RF03 — evitar uma aprovação falsa da concordância:** quando os dois avaliadores usavam a mesma categoria em todos os itens, o código retornava κ = 1 e aprovava a meta de κ ≥ 0,60. Nesse caso, a concordância esperada ao acaso é 1 e o denominador do Kappa é zero; a métrica é indefinida. Um piloto sintético de 60 itens reproduziu o problema. A correção (`0e30f23`) reporta `null`/`undefined`, mantém `meetsTarget: false` e preserva as métricas calculáveis dos demais critérios.
- **#115 / RF04 — preservar a comparação com baselines reais:** o ajuste de limiar voltado a recall também era aplicado às baselines. Com 60% de questões válidas e 40% inválidas, a baseline chamada majoritária podia escolher limiar 0,4 e prever todas como inválidas, a classe minoritária; a regra de similaridade também podia ser reduzida a prever tudo como inválido. Isso alterava o significado das baselines e distorcia o critério de superá-las. A correção (`0d8d7f4`) mantém suas decisões em limiar 0,5 e ajusta o limiar apenas dos classificadores.
- **#115 / RF04 — impedir relatórios de validação cruzada inválidos:** `-folds 0` causava divisão por zero; `-folds 1` e mais folds que questões base de desenvolvimento permitiam partições sem treino ou sem validação. O programa podia emitir métricas sem uma validação cruzada válida. A mesma correção rejeita essas entradas antes do treino e da gravação de modelo/relatório. O #115 recebeu também a correção do #114 para manter a dependência sincronizada (`e5c4bc2`).
- **#128 — evitar planejamento e diagnóstico baseados em estado antigo:** os documentos ainda listavam #112 e #113 como abertos, #109 como pré-requisito pendente e a falha antiga de cota de artefatos como limitação atual. Também tratavam a biblioteca RF06, já presente no #115, como inteiramente futura. A atualização (`b4ae372`) distingue o código existente da integração restante e das metas experimentais ainda não comprovadas.

As regressões do Kappa, das baselines e dos folds foram reproduzidas antes das correções e verificadas depois. A suíte Go completa, `go vet`, typecheck, 248 testes do frontend e build passaram localmente. Esses casos sintéticos validam as correções do software; não comprovam as 888 rotulagens humanas nem o desempenho no teste real de 2024.

## Limitações conhecidas
- A contagem real (393 questões), as 888 rotulagens humanas, as métricas reais e o treino precisam ser executados e registrados pelo grupo. Testes automatizados com dados sintéticos não comprovam essas metas.
- A revisão de 2026-11-08 encontrou os 12 checks de CI aprovados em cada PR aberto da trilha (#114, #115 e #128), nas execuções de 2026-11-03. A falha anterior por cota de artefatos é histórica; conferir as novas execuções após cada push.
