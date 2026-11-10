# Dashboard

Lugar reservado para o dashboard dos resultados de ML. O conteúdo ainda está em definição.

A ideia inicial é uma página estática que lê os relatórios de `../evals/` e mostra:

- concordância entre anotadores (kappa de `questao_valida` e de cada critério);
- métricas do classificador `questao_valida` (F1, precisão, recall, PR-AUC, Brier) contra os baselines;
- comparação com e sem o modelo ENEM, e com e sem o modelo socrático;
- benchmark de latência na máquina mínima.
