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
- [0027](decisions/0027-sqlite-is-the-database-no-postgres.md): SQLite é o banco; não há serviço Postgres no Compose.

A lista completa está em [`decisions/README.md`](decisions/README.md).

## O que já atende e o que falta

Estado em 2026-12-08 (a partir do `main` em 0829e11). O levantamento anterior, de 2026-11-11 (commit 9b7d8a7), ficou para trás: Airflow, API e Compose já existem. O estado de cada RF está em [`plan.md`](plan.md).

| Bloco | Requisito | Situação | O que existe | O que falta |
| --- | --- | --- | --- | --- |
| Dados | Leitura do bootstrap dataset | Atende | `enem-import` grava questões e embeddings em `data/workspace.sqlite3`; `derive-sample` e `label-merge` gravam os JSONL em `data/` | Nada |
| Dados | EDA em notebook, estatísticas descritivas | Atende | `notebooks/eda.ipynb`, com as saídas gravadas (2026-12-08): questões por edição e área, letra da resposta, tamanhos, 9 gráficos | Conferir a leitura escrita de cada gráfico |
| Dados | Tratamento de dados justificado | Em parte | Limpeza no import, filtros do socrático em `socratic_data.py`, normalização (StandardScaler) em `src/enem/treino.py` | Justificativa escrita no notebook: ausências, normalização, por que não há encoding |
| Dados | 5 visualizações com interpretação | Em parte | 9 gráficos no `eda.ipynb` | Leitura escrita para cada gráfico |
| Modelagem | Holdout | Atende | Teste único nas questões de 2024; desenvolvimento em 2009–2017, 2022, 2023 e 2025 | Nada |
| Modelagem | k-fold | Atende | 5 folds agrupados por questão base (`folds_agrupados` em `src/enem/treino.py`), sem vazamento | Explicar por que agrupado e não estratificado |
| Modelagem | Leave-One-Out | Atende | Leave-One-Group-Out por questão base no modelo escolhido (`logo` no relatório) | Justificar no relatório por que o LOO puro vaza |
| Modelagem | Estabilidade, overfitting, generalização | Em parte | F1 médio e desvio por fold; comparação CV contra teste 2024 | Curvas treino contra validação (profundidade, k) e a análise escrita (em andamento) |
| Modelagem | Otimização de hiperparâmetros | Em parte | Grid Search em Python (scikit-learn): C, k, profundidade e, na Random Forest, árvores × profundidade | Documentar estratégia e resultados; ampliar a grade se necessário |
| Modelagem | Baseline justificado | Atende | Classe majoritária, regra de similaridade, Regressão Logística | Justificativa no relatório |
| Modelagem | Três modelos da lista | Atende | KNN, Árvore de Decisão e Random Forest (o app roda os três em Go) | Nada |
| Modelagem | Visualizações da comparação | Em parte | Métricas no relatório JSON | Matriz de confusão, curva PR e F1 por modelo (em andamento) |
| MLOps | MLflow: parâmetros, métricas, artefatos, modelo | Atende | `src/mlflow/`, Registry com Staging e Production | Nada |
| MLOps | MLflow: experimentos separados | Em parte | Uma rodada por treino, com o relatório inteiro | Uma rodada por configuração, em três experimentos |
| MLOps | Airflow | Atende | DAGs `treino_enem` e `inferencia_enem` em `dags/`; serviço `airflow` no Compose | Nada |
| MLOps | Persistência dos dados novos | Atende | A API grava as inferências em SQLite (`api/service.py`); decisão no [ADR 0027](decisions/0027-sqlite-is-the-database-no-postgres.md) | Justificativa no relatório e no README |
| MLOps | Inferência automática sobre dados novos | Atende | A DAG `inferencia_enem` lê `data/inference/inbox/` e chama a API | Nada |
| MLOps | API de inferência | Atende | `api/main.py`: `POST /predict`, `POST /best-of-n`, `GET /predictions`, `GET /health` | Nada |
| MLOps | Dashboard integrado | Em parte | Streamlit na porta 8501; lê as inferências e a saúde dos serviços pela API | Métricas do Projeto 6 (o que é, ainda não definido) |
| MLOps | Docker Compose único | Em parte | `docker-compose.yml` na raiz: MLflow, dashboard, API, Airflow, treino e testes; Ollama e GPU em perfis | Serviço de banco não existe, por decisão ([ADR 0027](decisions/0027-sqlite-is-the-database-no-postgres.md)); o fallback `${PWD:-/work}` ainda não foi testado no Windows |
| MLOps | Embarcado e MQTT | Fora | Decisão de 2026-11-11 | Justificativa no relatório |
| Comunicação | Relatório SBC | Em espera | Template no repositório, em `reports/sbc_template.pdf` (2026-12-08) | Escrever o relatório no template, depois que a entrega estiver pronta |
| Comunicação | README | Em parte | `README.md` tem as instruções e a seção Projeto, com placeholders | Nomes e @ dos membros, nome da solução, link do Google Sites |
| Comunicação | Estrutura de repositório | Atende | O repositório segue a estrutura sugerida (tabela abaixo) | Nada |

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

- A modelagem real depende dos rótulos humanos (`labelled.jsonl`, meta κ ≥ 0,60). Até lá, notebook e comparação rodam com dados de EXEMPLO, sempre marcados.
- As questões derivadas passam a ser múltipla escolha de A a E (decisão acima). Isso deve mudar os atributos do classificador, então a EDA dos atributos espera o protótipo de geração fechar.
- Os atributos usam embeddings do `nomic-embed-text` pelo Ollama. O Ollama não sobe com o Compose padrão: os lotes de `data/input/` trazem os atributos calculados e o treino só os lê. Um lote sem eles usa o perfil opcional `embeddings` do Compose (ADR 0021) ou o `classify-features` do Logbook; só a avaliação socrática chama o Ollama da máquina, pela rede do host.

## Ordem de trabalho

1. Atualizar o contrato e o plano com estas decisões.
2. Docker Compose único: os serviços já estão (o Ollama fica fora, na máquina); o banco é SQLite, sem Postgres ([ADR 0027](decisions/0027-sqlite-is-the-database-no-postgres.md)).
3. API de inferência em Python, carregando o classificador do Model Registry (`src/mlflow/models.py`, a mesma conta do app).
4. Airflow com a DAG de treino e a de inferência.
5. Random Forest e Leave-One-Group-Out; rodadas por configuração no MLflow.
6. Dashboard integrado: inferências, saúde dos serviços, matriz de confusão e curva PR.
7. Notebook de EDA (pode correr junto dos passos 2 a 4).
8. Treino real e análise, quando os rótulos chegarem.
9. Relatório SBC e README.

## Pendências

- Nome e sobrenome dos membros e usuários do GitHub.
- Nome da solução e link do Google Sites.
- O que é o Projeto 6, cujas métricas o dashboard deve mostrar.
- Confirmar com o professor se o modelo socrático conta como modelo adicional.
