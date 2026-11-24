# data/silver

Rótulos **silver**: o veredito do verificador (DeepSeek) usado como rótulo provisório, só para testar o pipeline (ADR 0014).

- Nunca entram em `data/labeling/` nem em `labelled.jsonl`, nem no treino final.
- Um modelo treinado aqui imita o verificador, não as pessoas que rotulam. O relatório sai com `labelSource: silver` e `finalResult: false`, e o MLflow ganha a tag `label_source=silver`.
- Gerado por `python3 src/enem/silver.py` (veja o docstring do arquivo para o passo a passo).

## Rótulos do juiz e treino com 42 atributos (`lote-14b-juiz`, `lote-py-juiz`, `lote-14b-py-juiz`)

O verificador antigo (DeepSeek) aprovava 87% dos itens e o classificador treinado com esses rótulos não aprendeu nada (ROC-AUC de CV 0,38 a 0,43). O juiz `tencent/hy4-flash` reaplica os quatro critérios das pessoas que rotulam (`consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`, esta última calculada julgando cada alternativa) e aprova só 62% do lote-14b e 85% do lote-py (já filtrado pelo DeepSeek). A regra `estrita` (soma comando completo, habilidade da área e ausência de cópia) fica gravada em `judgeRules`, mas o rótulo usa a regra `humana`. Nada disso é resultado: o modelo imita o juiz, não as pessoas.

Para repetir (a chave vem de `OPENCODE_KEY` ou `OPENROUTER_API_KEY`, no ambiente ou no `.env`, e nunca é impressa):

```
python3 src/enem/juiz.py rotular --modelo hy4-flash-free --provedor opencode \
    --itens data/silver/lote-14b/labelled-silver.jsonl --base data/silver/lote-14b/base-questions.jsonl \
    --saida data/silver/lote-14b-juiz
python3 src/enem/juiz.py atributos --atributos data/silver/lote-14b/features.jsonl \
    --rotulados data/silver/lote-14b-juiz/labelled-silver.jsonl --saida data/silver/lote-14b-juiz/features.jsonl
# lote-py: o mesmo, com os 8 atributos de embedding vindos do `logbook-ml classify-features`
python3 src/enem/atributos_lexicais.py --lote data/silver/lote-14b-juiz --lote data/silver/lote-py-juiz \
    --saida data/silver/lote-14b-py-juiz/features.jsonl --nomes data/silver/lote-14b-py-juiz/feature-names.txt
python3 src/enem/treino.py --features data/silver/lote-14b-py-juiz/features.jsonl \
    --nomes data/silver/lote-14b-py-juiz/feature-names.txt --label-source silver \
    --modelo data/silver/lote-14b-py-juiz/validity-model.json --relatorio data/silver/lote-14b-py-juiz/validity-report.json \
    --avaliacao data/silver/lote-14b-py-juiz/enem-eval.json
NOME=final-silver src/enem/avaliar_filtro.sh data/silver/lote-14b-py-juiz
```

Os rótulos commitados de `lote-14b-juiz` e `lote-py-juiz` vieram de `tencent/hy4-flash` pela OpenRouter; `hy4-flash-free` pela OpenCode Go deu o mesmo veredito em 24 de 24 itens de uma amostra, então é o caminho barato para repetir.

### Resultado no teste de 2024 (212 itens silver)

ROC-AUC 0,77 (IC95% 0,68 a 0,85); questões válidas servidas sobem de 68,4% para 88,8% (+20,4 pontos, IC95% +12,4 a +28,4), rejeitando 62%. Na validação cruzada agrupada por questão-base (589 itens de 2025, 5 dobras, média de 3 sorteios) o ROC-AUC é 0,74. Por área, matemática 0,90 e linguagens 0,76; natureza 0,66 e humanas 0,45 (sem sinal). O limiar é o da regra do projeto (recall de inválidas ≥ 0,8), por isso a rejeição é alta.

O modelo usa 8 atributos de embedding e 34 lexicais de `atributos_lexicais.py` (forma do comando, comprimento e sobreposição das alternativas, apoio da resposta no texto-base, área). Nenhum atributo vem do juiz, porque o rótulo vem dele. O app (Go) só calcula os 8 de embedding: para usar este modelo, os lexicais precisam ser portados para `internal/ml` com um teste de paridade (`paridade.py`).

### Aprendizados

- Cinco juízes recentes e baratos da OpenRouter foram comparados em 60 itens fixos (validade do JSON, estabilidade entre duas rodadas, kappa entre eles de 0,56 a 0,66). Não há gabarito humano, então "melhor" quis dizer válido, estável e consistente; o `hy4-flash` ganhou por pouco e pelo preço.
- A primeira versão do prompt pôs "comando cortado" dentro de `independente` (que para as pessoas é "se resolve sozinha") e reprovava 75 a 80% por isso; o comando completo passou a ser o critério `concorda_com_comando`.
- A regra estrita aprova só 38 dos 438 itens do lote-14b, porque ele foi gerado antes da correção de concordância do comando com as alternativas.
- Segundo juiz `glm-5.3-flash` (OpenCode): concorda 82% com o `hy4-flash` e é mais permissivo (77% de válidos no lote-14b). Rótulo por consenso dos dois ficou mais difícil de aprender (ROC-AUC de CV 0,70 contra 0,74), então ficou o `hy4-flash` sozinho.
- O lote-py sozinho não tem sinal (ROC-AUC de CV 0,52, p = 0,61): só 15% dos itens são inválidos depois do filtro do DeepSeek. Junto com o lote-14b, o ROC-AUC de CV cai de 0,75 (só 14b, com 8 atributos) para 0,68, e os atributos lexicais o levam a 0,74.
- Seis atributos lexicais a mais (primeira palavra comum, infinitivos, forma do comando) não melhoraram. Um atributo extra "um segundo modelo resolve a questão sem ver o gabarito" (`deepseek-v4.1-flash`, acerta o gabarito em 94%) levou o teste a 0,81, mas pede uma chamada de LLM por questão e o app não tem como calculá-lo, então ficou fora.

