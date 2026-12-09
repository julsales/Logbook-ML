# Relatório final (template SBC)

`relatorio.tex` (com `resultados.tex` e `conclusao.tex`) é o texto e `relatorio.pdf` o compilado. O template é o
oficial da SBC (`sbc-template.sty`, `sbc.bst` e `caption2.sty`, de
<https://www.sbc.org.br/wp-content/uploads/2024/07/modelosparapublicaodeartigos.zip>), sem mudar margens, fontes,
espaçamento ou colunas.

## Compilar

Com o [Tectonic](https://tectonic-typesetting.github.io/) (ou `latexmk -pdf relatorio.tex`):

```bash
cd reports/relatorio-sbc && tectonic relatorio.tex
```

## De onde vêm os números

Os números de resultado vêm de `numeros.tex` e das `tabela-*.tex`, que o `figuras.py` gera a partir de
`resultados/`; não edite esses arquivos à mão. Duas exceções ficam no próprio `figuras.py`: `ADRS` (rodadas que só
existem registradas em ADR) e `MANUAIS` (valores de ADR e contagens do MLflow). Alguns detalhes descritivos da EDA e
dos outros componentes estão escritos no texto.

| Arquivo | O que faz |
| --- | --- |
| `coletar.py` | Estatísticas dos dados, dos rótulos, dos juízes, do RAG e do socrático → `resultados/dados.json` |
| `extrair.py` | Copia para `resultados/treino-*.json` uma rodada já feita do pipeline; não treina |
| `figuras.py` | `resultados/` → `figuras/`, `numeros.tex` e `tabela-*.tex` |

## Atualizar depois de um novo treino

1. Rode o pipeline com os rótulos revisados (`INPUT_DIR=data/input-humano`), com as variáveis da configuração
   (`ATRIBUTOS_JUIZ`, por exemplo).
2. Traga a rodada, usando o nome da configuração (`juiz-llama`, `juiz-qwen`, `painel` ou `juiz-qwen-aceite`):

```bash
python3 reports/relatorio-sbc/extrair.py --enem src/enem painel=data/.work/<rodada>
```

3. Refaça figuras e números (a imagem de treino do Compose já tem `matplotlib` e `numpy`) e compile:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp -v "$PWD/reports/relatorio-sbc:/r" -w /r logbook-ml-treino python3 figuras.py
```

4. Releia a Seção 6: o texto interpreta os valores, e uma mudança grande pede mudança de texto.

As rodadas salvas hoje foram feitas com o código do pull request #94, e a `juiz-qwen-aceite` com alterações dele que
ainda não tinham sido publicadas.

## Pendências marcadas no texto

As pendências ficam em comentários do LaTeX (linhas que começam com `% PENDENTE`) em `relatorio.tex` e `resultados.tex`; o
texto compilado diz só que o item ainda não foi feito.
