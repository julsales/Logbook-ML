# data/silver/juizes

Comparação de modelos juízes para os rótulos **silver** (ADR 0014). Só testa o pipeline: nada aqui é resultado do projeto nem se mistura com os rótulos humanos.

Gerado por `python3 src/enem/juiz.py julgar` (60 itens fixos de `data/silver/lote-14b`, intercalando área e o veredito do verificador antigo, 2 repetições, temperatura 0) e resumido por `python3 src/enem/juiz.py comparar`. Os candidatos vêm da lista ao vivo do OpenRouter (recentes, entrada até US$ 0,60 e saída até US$ 3 por milhão de tokens). Modelos Claude ficam de fora: rótulo nunca vem de Claude.

| juiz | US$ entrada/saída por 1M | falha | aprova (regra humana) | estabilidade | kappa médio com os outros |
|---|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1017` (verificador antigo, só referência) | 0,03 / 0,20 | 4% | 47% | 96% | 0,59 |
| `minimax/minimax-m3.1-flash` | 0,15 / 0,60 | 0% | 60% | 90% | 0,59 |
| `qwen/qwen3.8-flash` | 0,15 / 0,47 | 8% | 45% | só 1 rodada | 0,66 |
| **`tencent/hy4-flash`** (escolhido) | 0,035 / 0,14 | 2% | 45% | 88% | 0,60 |
| `thinkingmachines/inkling-2-mini` | 0,075 / 0,30 | 5% | 69% | 98% | 0,56 |

A regra **humana** aprova um item só quando os quatro critérios das pessoas valem (`consistente_gabarito`, `mesmo_conteudo`, `independente`, `resposta_unica`). A regra **estrita** soma comando completo com alternativas na mesma forma, habilidade da área e ausência de cópia do texto-base: aprova só 5 a 6% nos quatro juízes que concordam entre si, porque o lote 14b foi gerado antes da correção de concordância e a maioria dos comandos está cortada ("...o texto revela que"). As duas regras ficam gravadas em cada linha (`judgeRules`); o rótulo silver usa a humana.

Escolha de `tencent/hy4-flash`: JSON válido em 98% das chamadas, estabilidade de 88% entre duas rodadas, kappa médio mais alto entre os que fecharam as duas rodadas e o menor preço. As diferenças para MiniMax e Inkling são pequenas. Não há gabarito humano ainda: "melhor" aqui é o mais válido, estável e consistente com os outros, não o mais correto.

A primeira versão do prompt colocava "comando cortado" dentro de `independente`, que nas planilhas humanas só quer dizer "se resolve sozinha, sem citar a base"; reprovava 75 a 80% por esse critério. Foi corrigido antes desta rodada, e o Qwen não fechou a segunda repetição (lento), por isso a estabilidade dele não consta.
