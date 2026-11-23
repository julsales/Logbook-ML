# Questões derivadas, rodada de 2026-11-11 ("questões irmãs")

> Rodada congelada antes da migração para este repositório (2026-11-16). Os caminhos `ml/experiments/...` e os PRs citados são do Logbook daquela época; hoje os mesmos dados estão em `data/` aqui.

Primeiro lote de questões derivadas no formato ENEM (múltipla escolha A–E) para a rotulagem humana do RF03. Todo o conteúdo gerado é sintético (LLM), mesmo depois de rotulado.

## O que foi gerado

- **Bases:** `base-questions.jsonl`, 148 questões sorteadas por `derive-sample` (semente padrão) do dataset mesclado de `ml/experiments/enem/` (PR #161): 100 de desenvolvimento (2009–2017, 2022, 2023, 2025; 25 por área) e 48 de teste (2024; 12 por área).
- **Formato:** cada base gera 3 "questões irmãs". Elas mantêm o **texto-base original** da prova e trazem um comando novo, voltado a outra habilidade de leitura, com 5 alternativas e 1 gabarito. O código monta e embaralha as alternativas, então o gabarito sai correto por construção. As contas são feitas por uma calculadora no código, e o trecho que justifica o gabarito precisa existir no texto-base.
- **Geradores:**
  - `qwen3:14b`, que está no catálogo do app, rodando pelo OpenRouter (`qwen/qwen3-14b`) com 16 chamadas em paralelo: todas as 148 bases (444 itens). Arquivo: `geracao-qwen3-14b.jsonl`.
  - `qwen3:4b` local (Ollama, RTX 5060 Ti, 2 em paralelo): só 65 bases (195 itens). A geração local foi interrompida por ser lenta (~345 s por base). Arquivo: `geracao-qwen3-4b.jsonl`.
- **Verificador:** `deepseek/deepseek-v4.1-flash-1017` pelo OpenRouter. Ele vê o texto-base, o comando e as 5 alternativas e julga cada alternativa. Um item passa quando exatamente uma alternativa é correta e ela é o gabarito. Arquivos: `verificacao-qwen3-*.jsonl` e `vereditos-deepseek-14b.html` (relatório legível).
- **Itens aprovados** (formato do `derive-generate`, com `signals`): `derived-qwen3-14b.jsonl` (390) e `derived-qwen3-4b.jsonl` (157).
- **Planilhas cegas:** `ml/experiments/labeling/lote-14b/` (390 itens, piloto de 60) e `ml/experiments/labeling/lote-4b/` (157 itens), cada uma com um caderno de leitura `*-leitura.html`.

Os geradores usados nesta rodada foram o protótipo em `scripts/gerador-irmas.go.txt`, mais `scripts/verificar_api.py` e `scripts/montar_derivadas.py`. O mesmo método está no CLI pelo PR #160: `derive-generate -api qwen/qwen3-14b` seguido de `derive-verify`.

## Resultados (65 bases geradas pelos dois modelos, 195 itens cada)

| | qwen3:4b (local) | qwen3:14b (API) |
| --- | --- | --- |
| Formato válido | 65/65 | 65/65 |
| Aprovados pelo DeepSeek | 157 (81%) | 171 (88%) |
| Duas ou mais alternativas corretas | 17 | 5 |
| Gabarito marcado errado | 20 | 19 |
| Trecho citado encontrado no texto | 174 | 157 |
| Mediana por base | ~345 s (GPU local) | ~55 s (API; não comparável) |

Nas 148 bases do 14b: 444 itens, todos no formato; 390 aprovados pelo DeepSeek. A autoverificação do próprio 14b aprovou 317; os dois concordaram em 297, o DeepSeek resgatou 92 e reprovou 19.

## Como as decisões chegaram aqui

1. Pares pergunta/resposta (proposta original) → Julia achou incompletos e decidiu por múltipla escolha.
2. Múltipla escolha num passo → muitos gabaritos errados (18/27 certos com o 4b).
3. Etapas (pergunta + resposta, distratores, gabarito pelo código, calculadora) → melhor, mas viraram um "questionário" sobre o assunto, longe do ENEM.
4. Questões irmãs sobre o texto-base original → aprovado por Julia como formato ENEM.
5. Geração local lenta → `qwen3:14b` pelo OpenRouter (modelo do app) e DeepSeek como verificador externo.

Testes descartados: pesquisa na web (DuckDuckGo bloqueia robôs; as buscas dos sites educativos dependem de JavaScript; a API da Wikipédia trouxe páginas fora do assunto), modo de pensar desligado (piora muito e entra em loop) e gemma3:4b como juiz (errava contas e via várias corretas).

## Para que servem os itens

Os rótulos humanos (`questao_valida`) avaliam e treinam o classificador do RF04. Os vereditos do DeepSeek são sinais auxiliares (EDA e rótulos fracos) e não devem ser mostrados aos anotadores antes da rotulagem.
