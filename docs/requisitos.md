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

| Data | Decisão | Por quê |
| --- | --- | --- |
| 2026-11-11 | Sem sistema embarcado. | O projeto não tem embarcado. |
| 2026-11-11 | Sem MQTT. A aquisição de dados novos é pela API de inferência, com persistência em banco. | Sem embarcado, ninguém publica no broker. O MQTT foi feito para dispositivos pequenos e redes ruins; o Logbook é um app desktop que já fala HTTP. O relatório registra a escolha. |
| 2026-11-11 | Airflow, API de inferência, Docker Compose único, bootstrap dataset e dashboard técnico entram no escopo. | A especificação da disciplina exige. Até então o contrato do grupo os deixava fora. |
| 2026-11-11 | As questões derivadas são no formato do ENEM, múltipla escolha de A a E, e não pergunta e resposta como diz a proposta. | Desvio deliberado da proposta, decidido por Julia. O jeito de gerar as alternativas ainda está em protótipo. |
| 2026-11-11 | `ml/` segue a estrutura de pastas sugerida pela disciplina. | Pedido de Julia: a estrutura deve ser parecida com a do professor. |
| 2026-11-16 | A trilha de ML sai do Logbook para este repositório (Logbook-Team/Logbook-ML), com Docker Compose na raiz. | Julia conversou com o professor: o treino precisa ser reproduzível em Docker, separado do app. |
| 2026-11-11 | A comparação exigida (baseline e três modelos da lista) é feita com o classificador ENEM. | O modelo socrático é um ajuste fino de modelo de linguagem, não um dos modelos da lista. Ele só conta como modelo adicional se o professor aceitar. |

## O que já atende e o que falta

Levantamento no `main` em 2026-11-11 (commit 9b7d8a7).

| Bloco | Requisito | Situação | O que existe | O que falta |
| --- | --- | --- | --- | --- |
| Dados | Leitura do bootstrap dataset | Atende | `enem-import` grava questões e embeddings em `data/workspace.sqlite3`; `derive-sample` e `label-merge` gravam os JSONL em `data/` | Nada |
| Dados | EDA em notebook, estatísticas descritivas | Falta | Só o notebook do Registry (`notebooks/registro-de-modelos.ipynb`) | Notebook de EDA das questões ENEM, das derivadas e dos atributos do classificador |
| Dados | Tratamento de dados justificado | Em parte | Limpeza no import, filtros do socrático em `socratic_data.py`, normalização (StandardScaler) em `src/enem/treino.py` | Justificativa escrita no notebook: ausências, normalização, por que não há encoding categórico |
| Dados | 5 visualizações com interpretação | Em parte | O dashboard tem vários gráficos, sem texto de interpretação | 5 ou mais gráficos no notebook, cada um com sua leitura |
| Modelagem | Holdout | Atende | Teste único nas questões de 2024; desenvolvimento em 2009–2017, 2022, 2023 e 2025 | Nada |
| Modelagem | k-fold | Atende | 5 folds agrupados por questão base (`folds_agrupados` em `src/enem/treino.py`), sem vazamento | Explicar por que agrupado e não estratificado |
| Modelagem | Leave-One-Out | Atende | Leave-One-Group-Out por questão base no modelo escolhido (`logo` no relatório) | Justificar no relatório por que o LOO puro vaza |
| Modelagem | Estabilidade, overfitting, generalização | Em parte | F1 médio e desvio por fold; comparação CV contra teste 2024 | Curvas treino contra validação (profundidade, k) e a análise escrita |
| Modelagem | Otimização de hiperparâmetros | Em parte | Grid Search em Python (scikit-learn): C, k, profundidade e, na Random Forest, árvores × profundidade | Documentar estratégia e resultados; ampliar a grade se necessário |
| Modelagem | Baseline justificado | Atende | Classe majoritária, regra de similaridade, Regressão Logística | Justificativa no relatório |
| Modelagem | Três modelos da lista | Atende | KNN, Árvore de Decisão e Random Forest (o app roda os três em Go) | Nada |
| Modelagem | Visualizações da comparação | Falta | Métricas no relatório JSON | Matriz de confusão, curva PR, F1 por modelo |
| MLOps | MLflow: parâmetros, métricas, artefatos, modelo | Atende | `src/mlflow/`, Registry com Staging e Production | Nada |
| MLOps | MLflow: experimentos separados | Em parte | Uma rodada por treino, com o relatório inteiro | Uma rodada por configuração, em três experimentos |
| MLOps | Airflow | Falta | Os passos existem como comandos (`cmd/logbook-ml` no Logbook, `src/enem/train.sh` aqui) | DAG de treino e DAG de inferência |
| MLOps | Persistência dos dados novos | Falta | SQLite do app e JSONL | Banco (Postgres) para questões novas e inferências |
| MLOps | Inferência automática sobre dados novos | Falta | O filtro roda dentro do app desktop | Tarefa do Airflow que classifica as questões novas e grava o resultado |
| MLOps | API de inferência | Falta | Só `mlflow models serve`, opcional | API com `POST /predict` e `GET /predictions` |
| MLOps | Dashboard integrado | Em parte | Streamlit na porta 8501 com as métricas offline | Inferências lidas da API, saúde dos serviços, métricas do Projeto 6 |
| MLOps | Docker Compose único | Em parte | `docker-compose.yml` na raiz: MLflow, dashboard, Ollama, treino do ENEM, testes e treino socrático (GPU) | Entrar Postgres, Airflow e API |
| MLOps | Embarcado e MQTT | Fora | Decisão de 2026-11-11 | Justificativa no relatório |
| Comunicação | Relatório SBC | Falta | Só a proposta em PDF | Relatório no template anexo, em `reports/` |
| Comunicação | README | Em parte | `README.md` tem as instruções | Membros e usuários do GitHub, nome da solução, link do Google Sites |
| Comunicação | Estrutura de repositório | Atende | O repositório segue a estrutura sugerida (tabela abaixo) | Preencher `dags/`, `api/` e `reports/` |

## Estrutura do repositório

Desde 2026-11-11 a trilha segue a estrutura sugerida pela disciplina; desde 2026-11-16 ela é este repositório, separado do app (Logbook):

| Sugerido | Neste repositório |
| --- | --- |
| `data/` | `data/` |
| `notebooks/` | `notebooks/` |
| `src/` | `src/` (`ml/`, o módulo Go que o app importa; `logbook-ml/`, `enem/`, `socratic/`, `mlflow/`) |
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
- Os atributos usam embeddings do `nomic-embed-text` pelo Ollama: o Compose e a API precisam de um serviço Ollama.

## Ordem de trabalho

1. Atualizar o contrato e o plano com estas decisões.
2. Docker Compose único: MLflow em modo servidor, Ollama e dashboard já estão; falta Postgres.
3. API de inferência em Python, carregando o classificador do Model Registry (`src/mlflow/models.py`, a mesma conta do app).
4. Airflow com a DAG de treino e a de inferência.
5. Random Forest e Leave-One-Group-Out; rodadas por configuração no MLflow.
6. Dashboard integrado: inferências, saúde dos serviços, matriz de confusão e curva PR.
7. Notebook de EDA (pode correr junto dos passos 2 a 4).
8. Treino real e análise, quando os rótulos chegarem.
9. Relatório SBC e README.

## Pendências

- Template SBC anexo à especificação.
- Nome e sobrenome dos membros e usuários do GitHub.
- Nome da solução e link do Google Sites.
- O que é o Projeto 6, cujas métricas o dashboard deve mostrar.
- Confirmar com o professor se o modelo socrático conta como modelo adicional.
