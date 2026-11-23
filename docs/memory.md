# Trilha de ML — convenções

Convenções que continuam valendo para quem (pessoa ou agente) trabalha na trilha. Até 2026-11-16 este arquivo era a memória do projeto quando a trilha ficava no Logbook; o estado daquela época, os números de PR e os motivos das revisões de 2026-11-08 estão no histórico do git. Hoje: as decisões estão em [`decisions/`](decisions/README.md), o plano em [`plan.md`](plan.md), as exigências da disciplina em [`requisitos.md`](requisitos.md) e o que fica em cada repositório no [`docs/ml.md` do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/ml.md).

- Os passos que usam o código do app rodam no clone do Logbook por `go run ./cmd/logbook-ml <comando>`, num workspace separado (`data/workspace.sqlite3` daqui, fora do git), nunca no workspace real do aluno. O treino roda aqui em Python. Passo a passo em [`README.md`](README.md).
- Todo resultado indica se o dado é real ou sintético. Testes com dados sintéticos validam o software, não as metas experimentais.
- 2024 é a única edição de teste e é usada uma vez, depois da escolha do modelo; a validação cruzada é agrupada por questão base.
- A classe positiva do classificador é "inválida", porque o app usa o classificador para descartar questões.
- As baselines não recebem o ajuste de limiar pelo recall; só os classificadores ajustam o limiar.
- Kappa indefinido (os dois avaliadores usam a mesma categoria em tudo) é reportado como indefinido e não aprova a meta.
- A questão base vai ao modelo como documento delimitado, nunca nas instruções (proteção contra injeção).
- Rótulos vêm só de dois avaliadores humanos, às cegas, com piloto antes do lote.
