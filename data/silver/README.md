# data/silver

Rótulos **silver**: o veredito do verificador (DeepSeek) usado como rótulo provisório, só para testar o pipeline (ADR 0014).

- Nunca entram em `data/labeling/` nem em `labelled.jsonl`, nem no treino final.
- Um modelo treinado aqui imita o verificador, não as pessoas que rotulam. O relatório sai com `labelSource: silver` e `finalResult: false`, e o MLflow ganha a tag `label_source=silver`.
- Gerado por `python3 src/enem/silver.py` (veja o docstring do arquivo para o passo a passo).
