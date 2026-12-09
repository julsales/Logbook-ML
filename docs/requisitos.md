# Requisitos da trilha de ML: grupo e disciplina

A trilha de ML responde a duas fontes de requisitos, e as duas valem:

1. **Requisitos do grupo**: a proposta revisada da SR1 ([`Logbook_Revisao_SR1.pdf`](Logbook_Revisao_SR1.pdf)) e o contrato que o código segue, [`docs/specs/ml-track.md`](specs/ml-track.md) (RF01 a RF12, metas e critérios de aceite).
2. **Requisitos da disciplina**: a especificação oficial do projeto de ML, divulgada em 2026-11-10, resumida abaixo.

Quando as duas fontes divergem, a especificação da disciplina define o que é avaliado. As decisões tomadas sobre essas divergências estão em [Decisões](#decisões).

## Requisitos da disciplina

O projeto vale 60% da nota da segunda unidade. Pesos dos blocos:

| Bloco | Peso |
| --- | --- |
| Análise de Dados | 15% |
| Modelagem e Validação | 30% |
| MLOps (integração) | 25% |
| Comunicação (relatório) | 20% |

Requisitos técnicos, como estão na especificação:

- **Dados e análise:** leitura do bootstrap dataset; EDA em notebook; estatísticas descritivas; tratamento de dados (limpeza, normalização, encoding, valores ausentes) com justificativa das decisões.
- **Visualização:** no mínimo 5 visualizações, cada uma com interpretação.
- **Validação:** holdout; validação cruzada (k-fold ou stratified k-fold); Leave-One-Out quando aplicável; análise de estabilidade, de overfitting e underfitting e da capacidade de generalização. Otimização de hiperparâmetros com Grid Search, Random Search e/ou Optuna, documentando estratégia, parâmetros avaliados, resultados e justificativa.
- **Modelagem:** um baseline adequado (KNN, Regressão Linear, Regressão Logística ou Árvore de Decisão), com justificativa e métricas de validação; pelo menos três modelos distintos entre KNN, Árvore de Decisão, Random Forest, AdaBoost e MLP, comparados com métricas definidas antes. A comparação inclui visualizações (matriz de confusão, métricas de classificação, gráficos de erro) e análise crítica. Um modelo adicional fora da disciplina é permitido, validado antes com o professor.
- **MLflow:** parâmetros, métricas, artefatos, modelo salvo, e experimentos separados para baseline, comparação de modelos e otimização de hiperparâmetros.
- **Dashboard:** interativo e integrado à solução; consome os dados da infraestrutura de aquisição (MQTT e/ou API); mostra indicadores da aplicação, métricas, previsões do modelo e o funcionamento da solução em execução; deve incluir métricas da solução apresentada no Projeto 6.
- **Aquisição de dados e MQTT:** sistema embarcado físico ou simulado, publicação via MQTT (ou equivalente), recepção e persistência em armazenamento adequado.
- **Pipeline de dados:** Apache Airflow automatizando ingestão, preparação e disponibilização dos dados para treino; notebook com a EDA do bootstrap dataset e das etapas de preparação.
- **Integração e API:** o modelo validado integrado ao pipeline, consumindo dados novos automaticamente e gerando inferências, disponibilizadas por uma API.
- **Conteinerização:** Docker Compose com os principais serviços (banco, Airflow, MLflow, API, dashboard e demais), tudo subindo com um único comando.
- **Apresentação final:** demonstração da arquitetura integrada, com justificativa das decisões técnicas e discussão das limitações.
- **Relatório:** obrigatoriamente no template SBC anexo à especificação, sem mudar margens, fontes, espaçamento ou colunas. Fora do template, a nota de Comunicação é 0.
- **README:** nome e sobrenome dos membros com o usuário do GitHub de cada um, nome da solução, instruções detalhadas para compilar e executar, breve descrição com link para o Google Sites do projeto.
- **Estrutura de repositório sugerida** (ajustes permitidos): `data/`, `notebooks/`, `src/`, `embedded/`, `dags/`, `api/`, `app/`, `mlruns/`, `Dockerfile`, `docker-compose.yml`, `reports/`, `requirements.txt`, `README.md`.

Neste projeto, o **bootstrap dataset** é o conjunto inicial: as questões do ENEM importadas (`maritaca-ai/enem`) e as questões derivadas com os rótulos humanos de `questao_valida`.

## Decisões

As decisões tomadas onde a proposta do grupo e a especificação da disciplina divergem estão nos ADRs, um arquivo por decisão:

- [0005](decisions/0005-course-specification-for-the-ml-project.md): o que a disciplina exige entra no escopo (Airflow, API de inferência, Compose único, bootstrap dataset, dashboard técnico); sem sistema embarcado e sem MQTT; a comparação de modelos é feita com o classificador ENEM; a estrutura de pastas é a sugerida.
- [0004](decisions/0004-derived-questions-are-multiple-choice.md): questões derivadas em múltipla escolha de A a E.
- [0009](decisions/0009-only-training-lives-here-the-logbook-runs-the-models.md): a trilha sai do Logbook para este repositório, que guarda só o treino.
- [0028](decisions/0028-sqlite-is-the-database-no-postgres.md): SQLite é o banco; não há serviço Postgres no Compose.

A lista completa está em [`decisions/README.md`](decisions/README.md).

## O que já atende e o que falta

Estado em 2026-12-08, contando os PRs #74, #77, #79, #81, #85, #88, #90 e #92, que entram antes desta atualização. O levantamento anterior, de 2026-11-11 (commit 9b7d8a7), ficou para trás. O estado de cada RF está em [`plan.md`](plan.md).

| Bloco | Requisito | Situação | O que existe | O que falta |
| --- | --- | --- | --- | --- |
| Dados | Leitura do bootstrap dataset | Atende | [`src/enem/enem_dataset.py`](../src/enem/enem_dataset.py) monta [`data/enem/`](../data/enem/); os lotes de treino estão em [`data/input/`](../data/input/) e [`data/input-humano/`](../data/input-humano/) | Nada |
| Dados | EDA em notebook, estatísticas descritivas | Atende | [`notebooks/eda.ipynb`](../notebooks/eda.ipynb), com as saídas gravadas | Nada |
| Dados | Tratamento de dados justificado | Atende | Seção "Tratamento dos dados" do [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) | Repetir no relatório |
| Dados | 5 visualizações com interpretação | Atende | 9 gráficos no [`notebooks/eda.ipynb`](../notebooks/eda.ipynb), cada um com a leitura escrita | Nada |
| Modelagem | Holdout | Atende | Teste único nas questões de 2024 ([`src/enem/treino.py`](../src/enem/treino.py)) | Nada |
| Modelagem | k-fold | Atende | 5 folds agrupados por questão base (`folds_agrupados` em [`src/enem/treino.py`](../src/enem/treino.py)), sem vazamento | Explicar no relatório por que agrupado e não estratificado |
| Modelagem | Leave-One-Out | Atende | Leave-One-Group-Out por questão base no modelo escolhido (`logo` no relatório do treino, [`src/enem/treino.py`](../src/enem/treino.py)) | Justificar no relatório por que o LOO puro vaza |
| Modelagem | Estabilidade, overfitting, generalização | Em parte | Média e desvio por fold, CV contra teste 2024 e curvas treino contra validação ([`src/enem/treino.py`](../src/enem/treino.py), aba Treino do [`app/app.py`](../app/app.py)) | Análise escrita no relatório, depois de um treino que grave as curvas |
| Modelagem | Otimização de hiperparâmetros | Em parte | Grid Search em [`src/enem/treino.py`](../src/enem/treino.py); uma rodada por configuração no MLflow ([`src/mlflow/log_experimentos.py`](../src/mlflow/log_experimentos.py)); método em [`README.md`](README.md) | Resultados e justificativa no relatório |
| Modelagem | Baseline justificado | Atende | Classe majoritária, regra de similaridade e prior por área e lote ([`src/enem/treino.py`](../src/enem/treino.py)); Regressão Logística entre os modelos | Justificativa no relatório |
| Modelagem | Três modelos da lista | Atende | KNN, Árvore de Decisão e Random Forest, além de Regressão Logística, LightGBM e XGBoost ([`src/enem/treino.py`](../src/enem/treino.py)) | Nada |
| Modelagem | Visualizações da comparação | Em parte | Matriz de confusão e curva PR do modelo escolhido na aba Treino ([`app/app.py`](../app/app.py)) e como imagens no MLflow ([`src/mlflow/graficos.py`](../src/mlflow/graficos.py)) | Análise crítica no relatório. O resultado a discutir: o filtro não separa questões válidas de inválidas, e nenhuma configuração supera o prior por área no teste além do intervalo ([ADR 0027](decisions/0027-lote-py-labels-are-cleaned-against-the-inep-rubric-by-blind-review.md)) |
| MLOps | MLflow: parâmetros, métricas, artefatos, modelo | Atende | [`src/mlflow/log_run.py`](../src/mlflow/log_run.py), Registry com Staging e Production ([`src/mlflow/registry.py`](../src/mlflow/registry.py)) | Nada |
| MLOps | MLflow: experimentos separados | Atende | Baseline, comparação e hiperparâmetros ([`src/mlflow/log_experimentos.py`](../src/mlflow/log_experimentos.py)) | Nada |
| MLOps | Airflow | Atende | DAGs `treino_enem` e `inferencia_enem` em [`dags/`](../dags/); serviço `airflow` no Compose | Nada |
| MLOps | Persistência dos dados novos | Atende | A API grava as inferências em SQLite ([`api/service.py`](../api/service.py)); decisão no [ADR 0028](decisions/0028-sqlite-is-the-database-no-postgres.md) | Justificativa no relatório |
| MLOps | Inferência automática sobre dados novos | Atende | A DAG `inferencia_enem` lê `data/inference/inbox/` e chama a API ([`dags/`](../dags/)) | Nada |
| MLOps | API de inferência | Atende | [`api/main.py`](../api/main.py): `/predict`, `/best-of-n`, `/predictions`, `/health` e `/metrics` | Nada |
| MLOps | Dashboard integrado | Em parte | [`app/app.py`](../app/app.py) na porta 8501: inferências, saúde dos serviços e requisições, erros e latência da API | Parte das [métricas do Projeto 6](#métricas-do-projeto-6) |
| MLOps | Docker Compose único | Atende | [`docker-compose.yml`](../docker-compose.yml): pipeline, MLflow, dashboard, API e Airflow com um comando; sem serviço de banco, por decisão ([ADR 0028](decisions/0028-sqlite-is-the-database-no-postgres.md)). No Windows há um passo antes ([README](../README.md)) | Conferir em uma máquina com Windows |
| MLOps | Embarcado e MQTT | Fora | Decisão de 2026-11-11 ([ADR 0005](decisions/0005-course-specification-for-the-ml-project.md)), com a justificativa no [`README.md`](../README.md) | Nada |
| Comunicação | Relatório SBC | Em revisão | Relatório no template em `reports/relatorio-sbc/` (PR #96), com o PDF compilado; o template está em [`reports/sbc_template.pdf`](../reports/sbc_template.pdf) | Revisão do grupo; julgamento humano das respostas do RAG e nota cega do socrático, que o texto marca como não feitos |
| Comunicação | Apresentação final | Falta | Nada ainda no repositório | Preparar a demonstração, as decisões e as limitações |
| Comunicação | README | Atende | [`README.md`](../README.md) com as instruções, o nome da solução, os integrantes e o link do Google Sites | Nada |
| Comunicação | Estrutura de repositório | Atende | A estrutura sugerida (tabela abaixo) | Nada |

## Métricas do Projeto 6

Leitura adotada: o Projeto 6 é este projeto ("Grupo 5 – Projeto 6" na [proposta revisada](Logbook_Revisao_SR1.pdf)), então as métricas são as do Quadro 2 dela. Vale confirmar com o professor.

| Componente | Métrica | No dashboard | Onde está ou o que falta |
| --- | --- | --- | --- |
| RAG | Hit@8 e MRR | Sim | `data/rag-report.json`, com consultas geradas a partir de um item conhecido (ADR 0063 do Logbook). ENEM abaixo das metas (0,75 e 0,48). As notas do chat e as consultas estão versionadas no PR #98 |
| RAG | Fidelidade, precisão das citações, relevância | Não (pendente) | Julgamento humano das respostas |
| Geração | Taxa de derivadas válidas por modelo | Em parte | A aba Dados mostra a parte inválida dos lotes, por área, não por modelo com rótulos de pessoas |
| Geração | Formato e diversidade | Sim | `data/derive-report.json` |
| Rotulagem | Kappa de Cohen | Sim | `data/label-agreement.json`: 0,09 no piloto, abaixo de 0,60 |
| Classificador | F1, precisão, recall, PR-AUC, Brier | Sim, depois do treino | `data/validity-report.json`, gravado pelo pipeline |
| Aluno | Log loss do FSRS; retenção, recuperabilidade e acerto no quiz | Não | Calculados no app (Logbook) sobre o uso real; nada disso chega a este repositório |
| Socrático | Turnos válidos, vazamento, português | Depois do PR #37 | Avaliações em `data/evals/socratic/`, escolhidas na barra lateral |
| Socrático | Nota pedagógica cega | Não (pendente) | Duas pessoas preencherem a planilha cega |
| Socrático | Plausibilidade do SocraticChat | Não se aplica | O PR #37 troca o SocraticChat por conversas em português e substitui este critério pela nota cega |
| Execução local | Tempo das três derivadas e da resposta do tutor | Não | Rodar `logbook-ml bench` na máquina mínima (`data/bench.json`) |

## Estrutura do repositório

Desde 2026-11-11 a trilha segue a estrutura sugerida pela disciplina; desde 2026-11-16 ela é este repositório, separado do app (Logbook):

| Sugerido | Neste repositório |
| --- | --- |
| `data/` | `data/` |
| `notebooks/` | `notebooks/` |
| `src/` | `src/` (`enem/`, `socratic/`, `mlflow/`) |
| `embedded/` | não se aplica (sem embarcado) |
| `dags/` | `dags/` |
| `api/` | `api/` |
| `app/` | `app/` |
| `mlruns/` | `mlruns/` (fora do git) |
| `Dockerfile`, `docker-compose.yml` | `docker-compose.yml` na raiz; `src/Dockerfile` (treino e MLflow), `app/Dockerfile`, `src/socratic/Dockerfile` |
| `reports/` | `reports/` |
| `requirements.txt` | `requirements.txt` (o treino socrático, com GPU, tem o seu em `src/socratic/`) |
| `README.md` | `README.md` |

## Dependências

- Os rótulos de `lote-py` em `data/input-humano/` são pré-rótulos de assistente revisados, com decisão humana onde as revisões divergiram. Não são rótulos de duas pessoas, e o relatório precisa dizer isso (ADRs [0024](decisions/0024-lote-py-labels-are-the-assistant-pre-labels-accepted-in-bulk-after-review.md) e [0027](decisions/0027-lote-py-labels-are-cleaned-against-the-inep-rubric-by-blind-review.md)) e o treino com eles é `INPUT_DIR=data/input-humano`. O padrão, `data/input/`, ainda usa os rótulos silver do juiz de IA, que só testam o pipeline.
- As questões derivadas passam a ser múltipla escolha de A a E (decisão acima). Isso deve mudar os atributos do classificador, então a EDA dos atributos espera o protótipo de geração fechar.
- Os atributos usam embeddings do `nomic-embed-text` pelo Ollama. O Ollama não sobe com o Compose padrão: os lotes de `data/input/` trazem os atributos calculados e o treino só os lê. Um lote sem eles usa o perfil opcional `embeddings` do Compose (ADR 0021) ou o `classify-features` do Logbook; só a avaliação socrática chama o Ollama da máquina, pela rede do host.

## Ordem de trabalho

1. Atualizar o contrato e o plano com estas decisões.
2. Docker Compose único: os serviços já estão (o Ollama fica fora, na máquina); o banco é SQLite, sem Postgres ([ADR 0028](decisions/0028-sqlite-is-the-database-no-postgres.md)).
3. API de inferência em Python, carregando o classificador do Model Registry (`src/mlflow/models.py`, a mesma conta do app).
4. Airflow com a DAG de treino e a de inferência.
5. Random Forest e Leave-One-Group-Out; rodadas por configuração no MLflow.
6. Dashboard integrado: inferências, saúde dos serviços, matriz de confusão e curva PR.
7. Notebook de EDA (pode correr junto dos passos 2 a 4).
8. Treino real e análise, quando os rótulos chegarem.
9. Relatório SBC e README.

## Pendências

- Confirmar com o professor que as métricas do Projeto 6 são as do Quadro 2 da proposta.
- Confirmar com o professor se o modelo socrático conta como modelo adicional.
