# data/silver

Rótulos **silver**: o veredito do verificador (DeepSeek) usado como rótulo provisório, só para testar o pipeline (ADR 0014).

- Nunca entram em `data/labeling/` nem em `labelled.jsonl`, nem no treino final.
- Um modelo treinado aqui imita o verificador, não as pessoas que rotulam. O relatório sai com `labelSource: silver` e `finalResult: false`, e o MLflow ganha a tag `label_source=silver`.
- Gerado por `python3 src/enem/silver.py` (veja o docstring do arquivo para o passo a passo).

## Rótulos do juiz e treino com 42 atributos (`data/input/go-sem-filtro`, antes `lote-14b-juiz`; `data/input/python-filtrado`, antes `lote-py-juiz`; `lote-14b-py-juiz`)

O verificador antigo (DeepSeek) aprovava 87% dos itens e o classificador treinado com esses rótulos não aprendeu nada (ROC-AUC de CV 0,38 a 0,43). O juiz `tencent/hy4-flash` reaplica os quatro critérios das pessoas que rotulam (`consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`, esta última calculada julgando cada alternativa) e aprova só 62% do lote-14b (hoje `go-sem-filtro`) e 85% do lote-py (hoje `python-filtrado`, já filtrado pelo DeepSeek). O juiz também responde à concordância do comando, à habilidade da área, à cópia do texto-base e dá a nota de qualidade de 1 a 3. Desde o ADR 0019 o rótulo é a regra `completa`: os quatro critérios, mais comando completo, habilidade da área, sem cópia e nota 2 ou 3 (`estrita` é a mesma sem a nota; `humana`, só os quatro critérios; as três ficam gravadas em `judgeRules`). Com ela, só 38 das 438 questões do `go-sem-filtro` e 276 das 363 do `python-filtrado` são válidas (eram 270 e 310 pela regra `humana`). Nada disso é resultado: o modelo imita o juiz, não as pessoas.

**Os números da seção "Resultado" abaixo são de antes dessa mudança**: foram treinados com a regra `humana` (a pasta `lote-14b-py-juiz/` guarda essa rodada, congelada). Não são comparáveis com as execuções novas do pipeline, que usam a regra `completa`.

Para repetir (a chave vem de `OPENCODE_KEY` ou `OPENROUTER_API_KEY`, no ambiente ou no `.env`, e nunca é impressa):

As entradas do primeiro passo (`data/silver/lote-14b/`, rótulos do DeepSeek e atributos do Go) saíram do repositório na limpeza dos dados antigos; recupere-as do histórico do git (`git show <commit anterior à limpeza>:data/silver/lote-14b/labelled-silver.jsonl`) se precisar julgar de novo. Os lotes já julgados continuam em `data/input/`.

```
python3 src/enem/juiz.py rotular --modelo hy4-flash-free --provedor opencode \
    --itens data/silver/lote-14b/labelled-silver.jsonl --base data/silver/lote-14b/base-questions.jsonl \
    --saida data/input/go-sem-filtro
python3 src/enem/juiz.py atributos --atributos data/silver/lote-14b/features.jsonl \
    --rotulados data/input/go-sem-filtro/labelled-silver.jsonl --saida data/input/go-sem-filtro/features.jsonl
# trocar só a regra, sem chamar o juiz de novo (usa o judgements.jsonl que já está na pasta):
python3 src/enem/juiz.py reaplicar data/input/go-sem-filtro --regra completa
# lote-py: o mesmo, com os 8 atributos de embedding vindos do `logbook-ml classify-features`
python3 src/enem/atributos_lexicais.py --lote data/input/go-sem-filtro --lote data/input/python-filtrado \
    --saida data/silver/lote-14b-py-juiz/features.jsonl --nomes data/silver/lote-14b-py-juiz/feature-names.txt
python3 src/enem/treino.py --features data/silver/lote-14b-py-juiz/features.jsonl \
    --nomes data/silver/lote-14b-py-juiz/feature-names.txt --label-source silver \
    --modelo data/silver/lote-14b-py-juiz/validity-model.json --relatorio data/silver/lote-14b-py-juiz/validity-report.json \
    --avaliacao data/silver/lote-14b-py-juiz/enem-eval.json
NOME=final-silver src/enem/avaliar_filtro.sh data/silver/lote-14b-py-juiz
```

Os rótulos commitados de `go-sem-filtro` e `python-filtrado` (antes `lote-14b-juiz` e `lote-py-juiz`) vieram de `tencent/hy4-flash` pela OpenRouter; `hy4-flash-free` pela OpenCode Go deu o mesmo veredito em 24 de 24 itens de uma amostra, então é o caminho barato para repetir.

### Resultado (212 itens silver no teste de 2024, só relatado)

Famílias comparadas: regressão logística, KNN, árvore, floresta, LightGBM e XGBoost, mais a maioria e a regra de similaridade. A escolha é só pela validação cruzada agrupada por questão-base nos 589 itens de desenvolvimento (5 dobras, uma semente); o teste de 2024 não decide nada. Ganhou a regressão logística (C = 1), com ROC-AUC de CV 0,72. Os modelos de boosting ficaram um pouco abaixo (F1 de CV 0,46 contra 0,49) com esse tamanho de amostra.

No teste de 2024: ROC-AUC 0,77 (IC95% 0,68 a 0,85); questões válidas servidas sobem de 68,4% para 88,2% (+19,8 pontos, IC95% +11,7 a +28,0), rejeitando 64%. Por área, matemática 0,90, linguagens 0,76, natureza 0,66 e humanas 0,45 (sem sinal). O limiar é o da regra do projeto (recall de inválidas ≥ 0,8), por isso a rejeição é alta.

**Cuidado com a leitura.** Um baseline que não lê o texto e só conhece a taxa de inválidas de cada área em cada lote chega a ROC-AUC 0,68 na CV e 0,76 no teste. O modelo passa dele por 0,04 na CV e por 0,01 no teste, então boa parte do 0,77 é composição de área e lote (os dois lotes foram gerados por versões diferentes do gerador e têm taxas diferentes de inválidas). Por lote, no teste: lote-14b ROC-AUC 0,76 e ganho de +25,1 pontos; lote-py (gerador mais novo) ROC-AUC 0,64 (IC95% 0,43 a 0,85) e ganho de +5,0 pontos (IC95% −1,0 a +10,9), sem diferença clara de zero. O `validity-report.json` traz esse baseline e o diagnóstico `noSignalBeyondPrior`.

**Best-of-N (o uso no app).** Cada questão-base tem N candidatas (3 no lote-14b, 1,9 em média no lote-py); o classificador escolhe a de menor probabilidade de inválida e, se ela ainda passa do limiar, o app serve a questão original do ENEM. Nas 71 questões-base do teste: a escolhida é válida em 81,7% dos casos contra 72,6% de uma candidata sorteada (+9,1 pontos), com 38% de queda para a questão original; contando a original como válida, 94,4% do que o aluno vê é válido. Por lote: +14,2 pontos no lote-14b e +4,6 no lote-py. O arquivo `filtro-eval.json` guarda os ICs.

O modelo usa 8 atributos de embedding e 34 lexicais de `atributos_lexicais.py` (forma do comando, comprimento e sobreposição das alternativas, apoio da resposta no texto-base, área). Nenhum atributo vem do juiz, porque o rótulo vem dele. O app (Go) só calcula os 8 de embedding: para usar este modelo, os lexicais precisam ser portados para `internal/ml` com um teste de paridade (`paridade.py`).

### Aprendizados

- Cinco juízes recentes e baratos da OpenRouter foram comparados em 60 itens fixos (validade do JSON, estabilidade entre duas rodadas, kappa entre eles de 0,56 a 0,66). Não há gabarito humano, então "melhor" quis dizer válido, estável e consistente; o `hy4-flash` ganhou por pouco e pelo preço.
- A primeira versão do prompt pôs "comando cortado" dentro de `independente` (que para as pessoas é "se resolve sozinha") e reprovava 75 a 80% por isso; o comando completo passou a ser o critério `concorda_com_comando`.
- A regra estrita aprova só 38 dos 438 itens do lote-14b, porque ele foi gerado antes da correção de concordância do comando com as alternativas. Nos dois lotes a completa dá os mesmos números da estrita (38 e 276): a nota 1 só aparece em itens que já reprovam em algum critério, então a nota 2 ou 3 ainda não muda nenhum rótulo (veja o ADR 0019).
- Segundo juiz `glm-5.3-flash` (OpenCode): concorda 82% com o `hy4-flash` e é mais permissivo (77% de válidos no lote-14b). Rótulo por consenso dos dois ficou mais difícil de aprender (ROC-AUC de CV 0,70 contra 0,74), então ficou o `hy4-flash` sozinho.
- O lote-py sozinho não tem sinal (ROC-AUC de CV 0,52, p = 0,61): só 15% dos itens são inválidos depois do filtro do DeepSeek. Junto com o lote-14b e só com os 8 atributos de embedding, o ROC-AUC de CV cai de 0,75 (só 14b) para 0,68; com os lexicais volta a 0,72 a 0,74, conforme o sorteio das dobras.
- Seis atributos lexicais a mais (primeira palavra comum, infinitivos, forma do comando) não melhoraram. Um atributo extra "um segundo modelo resolve a questão sem ver o gabarito" (`deepseek-v4.1-flash`, acerta o gabarito em 94%) melhorou o ROC-AUC, mas a medida foi olhando o teste, que não deve decidir nada, e ele pede uma chamada de LLM por questão que o app não tem como calcular; ficou fora.
- LightGBM e XGBoost entraram na comparação por pedido do projeto; com 589 itens de desenvolvimento e 42 atributos não passaram da regressão logística na CV.

## Piloto do lote-py: pessoa A × juiz (`pilot-lote-py/`)

Os 60 itens do piloto com o veredito do `hy4-flash`, no formato da planilha de rotulagem, e a concordância com a pessoa A (`pilot-a.csv`): kappa de `questao_valida` 0,234 (concordância bruta 70%). Mede quanto o juiz se aproxima de uma pessoa; não substitui a pessoa B, cujo `pilot-b.csv` segue em `data/labeling/lote-py/`. Detalhes e comandos em [`pilot-lote-py/README.md`](pilot-lote-py/README.md).
