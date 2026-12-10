# Piloto do lote-py: pessoa A × juiz

Rótulos **silver** (ADR 0015): a planilha `pilot-juiz.csv` traz o veredito do juiz automático `tencent/hy4-flash` (regra `completa`, ADR 0019), não de uma pessoa. Ela não substitui a pessoa B (`data/labeling/lote-py/pilot-b.csv`).

## Arquivos

- `pilot-juiz.csv`: os 60 itens do piloto, na ordem e no formato do `data/labeling/lote-py/pilot-b.csv`, com as colunas de rótulo preenchidas pelo veredito já commitado em `data/input/python-filtrado/labelled-silver.jsonl`. Mapeamento: os quatro critérios vêm de `judgeCriteria`; `concorda_com_comando` de `judgeCommandAgrees`; `nao_copia_texto` é o inverso de `judgeCopiedText`; `mantem_a_area` vem de `judgeKeepsArea`; `qualidade` de `judgeQuality`.
- `planilha_do_juiz.py`: o script que gera a planilha. Usa o `pilot-b` só pela ordem e pelas colunas e descarta os rótulos dele; para com erro se faltar o veredito de algum item ou se a pergunta derivada for diferente. Não lê o `pilot-a`.
- `concordancia-a-x-juiz.txt`: a saída de `rotulagem.py concordancia` entre o `pilot-a.csv` e o `pilot-juiz.csv`.
- `checagens.txt`: o cruzamento com `judgements.jsonl` (60 de 60 iguais) e a concordância bruta e a taxa de "sim" de cada lado.

## Para repetir

```
python3 -I data/silver/pilot-lote-py/planilha_do_juiz.py data/labeling/lote-py/pilot-b.csv \
    data/input/python-filtrado/labelled-silver.jsonl data/silver/pilot-lote-py/pilot-juiz.csv
python3 src/geracao/rotulagem.py concordancia -a data/labeling/lote-py/pilot-a.csv -b data/silver/pilot-lote-py/pilot-juiz.csv
```

## Resultado (60 itens)

| | kappa | concordância bruta | A diz sim | juiz diz sim |
| --- | ---: | ---: | ---: | ---: |
| questao_valida (regra completa) | 0,234 | 70% | 43/60 | 45/60 |
| consistente_gabarito | 0,348 | 90% | 90% | 93% |
| mesmo_conteudo | −0,027 | 92% | 98% | 93% |
| independente | 0,000 | 98% | 98% | 100% |
| resposta_unica | −0,100 | 82% | 90% | 92% |
| concorda_com_comando | 0,100 | 85% | 92% | 90% |
| nao_copia_texto | 0,000 | 97% | 97% | 100% |
| mantem_a_area | 0,000 | 98% | 98% | 100% |
| qualidade (kappa ponderado) | 0,085 | 40% exata | 1/2/3: 12/4/44 | 1/2/3: 15/18/27 |

O kappa fica abaixo do alvo de 0,60 mesmo com concordância bruta alta, porque quase todo item recebe "sim" dos dois lados: com essa prevalência a concordância esperada ao acaso já é alta. Nas colunas em que o juiz disse "sim" em 100% dos itens, o kappa é 0 por definição. Na nota de qualidade, o juiz usa muito mais o 2 que a pessoa A. Isso mede quanto o juiz se aproxima de uma pessoa, não a concordância entre as duas pessoas.
