# Ensaio da SR2 — plano B (semanas 18–19)

Checklist para ensaiar a demo da SR2 sem depender de geração ao vivo. Os comandos estão em [`README.md`](README.md#local-benchmark-and-demo-plan-b-log-24).

## Antes do ensaio

- [ ] Máquina de hardware mínimo definida e anotada (modelo, CPU, RAM, GPU/VRAM, sistema).
- [ ] Ollama instalado pelo app, com `qwen3:1.7b` e `nomic-embed-text` baixados. Testar com a rede desligada.
- [ ] `logbook-ml bench` (roda no Logbook) rodado nessa máquina; `data/bench.json` congelado em `data/evals/bench/<data>-<máquina>/`. Mediana das 3 derivadas ≤ 30 s e do tutor ≤ 10 s, ou desvio explicado.
- [ ] `python3 src/geracao/geracao.py planb` gerou as 20 notas, 5 por área. As derivadas do pacote em `data/plan-b/` foram geradas offline por `qwen/qwen3-14b` (o nome aparece em cada nota), porque o modelo mínimo não passou nas checagens do gerador: `qwen3:1.7b` aprovou cerca de 12% dos itens e `llama3.2:3b` aprovou 3 de 24 em 8 questões ([ADR 0020](decisions/0020-the-demo-plan-b-pack-is-generated-offline-by-qwen3-14b.md)). Revisar o texto das derivadas antes de mostrar.
- [ ] Workspace de demo limpo, criado só para a apresentação, com a pasta do plano B importada pelo seletor de pasta do app.

## Roteiro do ensaio

- [ ] Abrir o app offline e confirmar que as 20 notas aparecem.
- [ ] Mostrar uma questão base com as derivadas e o aviso de conteúdo sintético.
- [ ] Iniciar um quiz offline a partir de uma nota do pacote.
- [ ] Criar flashcards a partir dos pares `Q:`/`A:` e fazer uma revisão no FSRS.
- [ ] Abrir o chat da nota no modo socrático e cronometrar uma resposta. Se passar de 10 s, seguir pelo pacote sem esperar.
- [ ] Apresentar o relatório do benchmark: máquina, mediana e p90.

## Plano B durante a apresentação

- [ ] Se o Ollama não responder, seguir só com as notas do pacote, o quiz offline e os flashcards já criados.
- [ ] Ter o relatório do benchmark e capturas de tela da geração ao vivo como apoio.
- [ ] Cronometrar o ensaio completo e registrar o que falhou para corrigir antes da SR2.
