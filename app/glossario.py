"""Glossário do dashboard: o que é cada métrica, parâmetro e conjunto de dados, em português simples.

Cada chave tem três campos: `titulo`, `o_que_e` (o que é e de onde vem) e `como_ler` (como ler o número e o
que seria bom ou ruim). O app chama `texto(chave)` embaixo de cada gráfico, tabela ou cartão, e `entrada`
levanta KeyError se a chave não existir: o teste (test_glossario.py) confere que toda chave usada pelo app
está aqui. Só biblioteca padrão, para testar sem o Streamlit.

Os textos foram conferidos com o código do treino (src/enem/treino.py, src/enem/avaliar_filtro.py,
src/pipeline/run.py). Quando um valor depende da execução (quantas questões, qual modelo ganhou), o texto
fala de forma geral e o número aparece no próprio gráfico.
"""

from __future__ import annotations

CAMPOS = ("titulo", "o_que_e", "como_ler")

GLOSSARIO: dict[str, dict[str, str]] = {
    # ------------------------------------------------------------ abertura de cada aba
    "aba_dados": {
        "titulo": "Dados",
        "o_que_e": "Esta aba mostra as questões usadas no treino: quantas são, de quais questões do ENEM elas "
                   "saíram e em que pontos o juiz de IA encontrou problemas. Também mostra o andamento das "
                   "planilhas que as pessoas preenchem à mão.",
        "como_ler": "Os gráficos somam todos os lotes como um conjunto só. Leia como um retrato do que existe para "
                    "treinar, não como uma comparação entre geradores.",
    },
    "aba_treino": {
        "titulo": "Treino",
        "o_que_e": "Esta aba conta como o modelo que barra questões ruins foi escolhido: quais dados ele lê, "
                   "com que réguas mínimas (baselines) ele foi comparado, quais tipos de modelo foram testados e "
                   "com que ajustes.",
        "como_ler": "Siga as seções na ordem: 1 mostra os dados, 2 compara modelos com as réguas mínimas, 3 mostra "
                    "quais atributos fazem diferença, 4 mostra os ajustes testados e 5 mostra o modelo que venceu e onde "
                    "ele foi registrado.",
    },
    "aba_juizes": {
        "titulo": "Juízes",
        "o_que_e": "Esta aba compara os juízes de IA que dão o veredito de cada questão gerada. O filtro do app usa o "
                   "veredito de um juiz local, de outra família que o gerador, como atributo do modelo (ADR 0029).",
        "como_ler": "Compare cada juiz com a linha de \"só a área\": um juiz só serve se passar dela no teste 2024 e "
                    "também na validação cruzada. Juízes de API e o juiz sem raciocínio aparecem só para estudo.",
    },
    "aba_ganho": {
        "titulo": "Ganho",
        "o_que_e": "Esta aba responde se o modelo ajuda o aluno: compara as questões que chegariam a ele com o "
                   "modelo filtrando e sem o modelo. Tudo é medido nas questões de 2024, que o treino nunca viu.",
        "como_ler": "Quanto maior a parte de questões válidas servidas com o modelo, comparada com sem ele, mais o "
                    "modelo ajuda. O intervalo de confiança diz o quanto esse ganho pode variar.",
    },
    "aba_producao": {
        "titulo": "Produção",
        "o_que_e": "Esta aba mostra o que está rodando agora: a execução do pipeline (a sequência automática de "
                   "passos que lê os dados, treina e publica o modelo), os serviços no ar e as respostas que a "
                   "API já deu.",
        "como_ler": "Se uma execução falhar, os números das outras abas continuam sendo os da última execução "
                    "completa: nada pela metade é publicado.",
    },
    "aba_socratic": {
        "titulo": "Modelo socrático",
        "o_que_e": "O tutor socrático ajuda o aluno fazendo perguntas em vez de dar a resposta pronta. Esta aba "
                   "compara o tutor com o modelo ajustado e sem ele, nos mesmos cenários do ENEM 2024.",
        "como_ler": "O modelo ajuda se ele faz mais turnos válidos (pergunta, não entrega a resposta e fala "
                    "português) e se a diferença passa no teste estatístico.",
    },
    "aba_rag": {
        "titulo": "RAG",
        "o_que_e": "RAG é a busca nas anotações do próprio aluno: antes de responder, o app procura os trechos "
                   "das anotações que tratam do assunto e responde com base neles.",
        "como_ler": "As métricas dizem se a busca acha o trecho certo e se as respostas são fiéis ao que as "
                    "anotações dizem.",
    },
    "aba_bench": {
        "titulo": "Desempenho local",
        "o_que_e": "Quanto tempo o modelo leva para responder na máquina de teste, rodando no próprio computador.",
        "como_ler": "Menos segundos é melhor. A meta vale para a mediana.",
    },
    "aba_planilhas": {
        "titulo": "Planilhas",
        "o_que_e": "Os arquivos crus que alimentam as outras abas, um de cada vez, para conferir e baixar.",
        "como_ler": "Use o filtro para achar uma questão pelo texto ou pelo código e o botão para baixar a "
                    "tabela em CSV (abre em qualquer planilha).",
    },
    # ------------------------------------------------------------ Dados
    "lote": {
        "titulo": "Lote",
        "o_que_e": "Uma leva de questões geradas pela IA de uma vez, guardada numa pasta de `data/input/`. Cada "
                   "lote traz as questões derivadas, as questões do ENEM de onde elas saíram e o veredito de cada "
                   "uma. O pipeline lê todos os lotes da pasta juntos.",
        "como_ler": "A tabela de lotes diz só quantas questões cada lote tem e quem as gerou e julgou. Os números "
                    "de um lote não servem para comparar com outro: cada lote mistura gerador, modelo, filtro "
                    "prévio e tamanho de amostra diferentes.",
    },
    "lotes_do_repositorio": {
        "titulo": "Os dois lotes do repositório",
        "o_que_e": "\"Gerador Go, sem filtro\" (pasta go-sem-filtro) foi feito pelo gerador em Go do app Logbook, com "
                   "o Qwen3 14B rodando no próprio computador, antes das correções de concordância entre comando e "
                   "alternativas e dos prompts por área; nenhuma derivada foi descartada antes do juiz, então "
                   "quase todas as cerca de 3 por questão-base ficaram. \"Gerador Python, filtrado pelo DeepSeek\" "
                   "(pasta python-filtrado) foi feito pelo gerador em Python deste repositório, com o mesmo Qwen3 14B "
                   "pela OpenRouter (um serviço que roda o modelo na nuvem), já com prompts por área e as correções, "
                   "e com as questões-base sorteadas por cota de área. Antes do juiz, um verificador (DeepSeek) "
                   "descartou as derivadas ruins: o gerador faz 3 por base, então as cerca de 576 viraram 363. Os dois "
                   "foram julgados pelo mesmo juiz de IA, e a regra completa define quem é inválida (veja \"Quando uma questão conta como inválida\").",
        "como_ler": "Os lotes são complementares, não concorrentes: quase não repetem questões-base e o treino usa os "
                    "dois juntos. Como eles diferem em gerador, lugar onde rodaram, filtro prévio e tamanho, uma "
                    "diferença na parte de inválidas entre eles não prova qual gerador é melhor; por isso o painel "
                    "não compara um com o outro.",
    },
    "questao_base": {
        "titulo": "Questão-base do ENEM",
        "o_que_e": "Uma questão real de uma prova do ENEM, com texto, alternativas e gabarito oficiais. É o ponto "
                   "de partida: a IA lê a questão-base e escreve questões novas a partir dela.",
        "como_ler": "Cada questão-base dá origem a várias derivadas. Por isso o treino separa os dados por "
                    "questão-base (veja validação cruzada agrupada).",
    },
    "questao_derivada": {
        "titulo": "Questão derivada",
        "o_que_e": "Uma questão nova que a IA escreveu a partir de uma questão-base: mesmo assunto, mas com outro "
                   "comando (a pergunta) e outras alternativas. É o que o app mostraria ao aluno.",
        "como_ler": "Mais derivadas dão mais exemplos para o modelo aprender, mas o que importa é quantas são "
                    "boas e quantas têm problema.",
    },
    "gerador": {
        "titulo": "Gerador",
        "o_que_e": "O modelo de linguagem (IA que escreve texto) que criou as questões derivadas do lote.",
        "como_ler": "É uma informação de origem, para saber de onde veio o lote. Não é uma nota.",
    },
    "juiz_ia": {
        "titulo": "Juiz de IA",
        "o_que_e": "Um modelo de linguagem que lê a questão-base e a derivada e responde a quatro perguntas de "
                   "sim ou não, os mesmos critérios das planilhas das pessoas. Ele resolve a questão sozinho, sem "
                   "confiar no gabarito que o gerador marcou. Também confere se o comando combina com as "
                   "alternativas, se as alternativas copiam o texto-base e, em exatas, se a questão ainda exige a "
                   "matéria, e dá uma nota de qualidade de 1 a 3.",
        "como_ler": "Cada critério reprovado aponta um tipo de defeito. O juiz é uma IA e também erra; quando "
                    "as planilhas das pessoas voltarem, o painel vai mostrar o quanto ele concorda com elas.",
    },
    "crit_consistente_gabarito": {
        "titulo": "Critério: gabarito consistente (consistente_gabarito)",
        "o_que_e": "A alternativa marcada como certa é mesmo a resposta correta do comando, de acordo com o texto, "
                   "e não contradiz a questão-base.",
        "como_ler": "Reprovar aqui é grave: o aluno seria corrigido com um gabarito errado.",
    },
    "crit_mesmo_conteudo": {
        "titulo": "Critério: mesmo conteúdo do original (mesmo_conteudo)",
        "o_que_e": "A derivada trata do mesmo assunto da questão-base: a mesma situação, o mesmo tema e uma "
                   "habilidade da mesma área.",
        "como_ler": "Reprovar aqui quer dizer que a IA fugiu do assunto. Exemplo: a base é sobre poluição de rios "
                    "e a derivada pergunta sobre a história da cidade.",
    },
    "crit_independente": {
        "titulo": "Critério: independente do original (independente)",
        "o_que_e": "A derivada se resolve sozinha, sem citar a questão-base (como \"na questão anterior\"). Ela "
                   "pode repetir o mesmo texto de apoio; isso não a torna dependente.",
        "como_ler": "Reprovar aqui quer dizer que o aluno não conseguiria responder sem ver a outra questão.",
    },
    "crit_resposta_unica": {
        "titulo": "Critério: uma só resposta certa (resposta_unica)",
        "o_que_e": "Das cinco alternativas, exatamente uma responde corretamente ao comando, e é a marcada. O juiz "
                   "julga cada alternativa separadamente para decidir.",
        "como_ler": "Reprovar aqui quer dizer que há duas respostas defensáveis ou nenhuma.",
    },
    # ------------------------------------------------------------ a regra que define a questão inválida
    "regra_do_rotulo_completa": {
        "titulo": "Quando uma questão conta como inválida",
        "o_que_e": "Uma questão é válida só se o juiz confirma tudo isto: o gabarito está certo e é a única "
                   "resposta certa, ela trata do mesmo conteúdo do original, se resolve sozinha, o comando é uma "
                   "frase completa que todas as alternativas completam, ela ainda exige a habilidade da área e não "
                   "copia o texto-base; e a nota de qualidade que o juiz dá (de 1 a 3) é 2 ou 3. Falhou em qualquer "
                   "ponto, ou nota 1, a questão é inválida. É a classe que o modelo aprende a barrar.",
        "como_ler": "Esta regra é mais exigente do que só os quatro critérios das planilhas das pessoas: por isso "
                    "há mais inválidas do que antes e os números de execuções antigas não são comparáveis com os "
                    "atuais.",
    },
    "regra_do_rotulo_estrita": {
        "titulo": "Quando uma questão conta como inválida",
        "o_que_e": "Uma questão é válida só se o juiz confirma os quatro critérios das planilhas das pessoas, o "
                   "comando completo, a habilidade da área e a ausência de cópia do texto-base. A nota de qualidade "
                   "não entra.",
        "como_ler": "Dá o mesmo resultado da regra completa quando nenhuma questão que passa nesses pontos tem "
                    "nota 1.",
    },
    "regra_do_rotulo_humana": {
        "titulo": "Quando uma questão conta como inválida",
        "o_que_e": "Uma questão é válida só se o juiz confirma os quatro critérios das planilhas das pessoas: "
                   "gabarito certo, mesmo conteúdo, resolve sozinha e uma só resposta certa. O resto do que o juiz "
                   "observa não entra.",
        "como_ler": "É a regra mais branda: deixa passar questões com comando cortado, cópia do texto-base ou "
                    "pouca exigência da área.",
    },
    "regra_do_rotulo_questaovalida": {
        "titulo": "Quando uma questão conta como inválida",
        "o_que_e": "Cada lote já traz o veredito pronto de cada questão (válida ou inválida) e o pipeline usa esse "
                   "veredito como está.",
        "como_ler": "Vale para lotes sem a avaliação detalhada do juiz, como as planilhas de pessoas que só têm os "
                    "quatro critérios.",
    },
    "regra_do_rotulo_mista": {
        "titulo": "Quando uma questão conta como inválida",
        "o_que_e": "Alguns lotes trazem a avaliação completa do juiz e outros só o veredito pronto de cada questão; "
                   "o pipeline usa a avaliação completa quando ela existe e o veredito pronto nos demais.",
        "como_ler": "Os lotes não seguem a mesma regra; leia os números com isso em mente.",
    },
    "questao_invalida": {
        "titulo": "Questão inválida",
        "o_que_e": "Uma questão derivada que falha em pelo menos um dos pontos que o juiz confere (os quatro "
                   "critérios, o comando, a cópia do texto-base, a habilidade da área) ou que recebe nota de qualidade "
                   "1. É o tipo de questão que o modelo aprende a reconhecer para não chegar ao aluno.",
        "como_ler": "A porcentagem é inválidas ÷ total. Mais baixa é melhor para quem gera; para o treino, o "
                    "importante é existirem exemplos suficientes dos dois tipos.",
    },
    "area": {
        "titulo": "Área",
        "o_que_e": "As quatro áreas do ENEM: Linguagens, Humanas, Natureza (ciências da natureza) e Matemática.",
        "como_ler": "Comparar áreas mostra onde a IA mais erra. Em exatas o erro típico é a conta; em texto, o "
                    "comando ou as alternativas.",
    },
    "comando_alternativas": {
        "titulo": "Comando e alternativas não combinam",
        "o_que_e": "O juiz checa se o comando (a pergunta) é uma frase completa e se as cinco alternativas "
                   "completam esse comando com a mesma forma gramatical. Exemplo de falha: o comando termina em "
                   "\"a causa foi\" e uma alternativa começa com um verbo no infinitivo.",
        "como_ler": "A barra é a parte das questões da área em que o juiz achou esse problema. Mais baixa é melhor.",
    },
    "mantem_area": {
        "titulo": "Mantém a habilidade da área",
        "o_que_e": "Em Matemática e Natureza o juiz também checa se a questão ainda exige cálculo ou um conceito "
                   "da matéria, e não só ler o texto.",
        "como_ler": "\"Perderam a habilidade\" conta as questões que viraram só interpretação de texto. Menos é "
                    "melhor.",
    },
    "divisao_dev_teste": {
        "titulo": "Divisão desenvolvimento / teste",
        "o_que_e": "As questões são separadas pelo ano da prova da questão-base. As de 2024 ficam guardadas para o "
                   "teste final; as das outras edições (2025 entre elas) formam o desenvolvimento, onde o modelo "
                   "aprende e é escolhido.",
        "como_ler": "O teste 2024 só é usado depois da escolha, uma única vez, para medir. Ele nunca decide nada: "
                    "assim o resultado do teste é honesto, como uma prova que o aluno não viu antes.",
    },
    "formato_valido": {
        "titulo": "Formato válido",
        "o_que_e": "A parte das gerações em que a IA devolveu a questão no formato pedido (comando, cinco "
                   "alternativas e gabarito), sem faltar nenhum pedaço. Vem do relatório da geração.",
        "como_ler": "A meta é 95% ou mais. Abaixo disso, muitas gerações são perdidas antes mesmo de julgar o conteúdo.",
    },
    "validas_pessoas": {
        "titulo": "Questões válidas segundo as pessoas",
        "o_que_e": "A parte das questões que as pessoas, nas planilhas, marcaram como válidas, separada por área e "
                   "pelo modelo que gerou.",
        "como_ler": "Maior é melhor. Serve para ver qual gerador escreve melhor em cada área.",
    },
    "rotulagem_humana": {
        "titulo": "Rotulagem humana",
        "o_que_e": "Duas pessoas leem as mesmas questões derivadas e respondem aos quatro critérios numa "
                   "planilha cada uma (a pessoa 1 na `a`, a pessoa 2 na `b`), sem ver a resposta da outra. "
                   "Começam por um piloto pequeno para alinhar o entendimento.",
        "como_ler": "\"Andamento\" é a parte das linhas com os quatro critérios respondidos. Com as duas planilhas "
                    "completas, dá para medir a concordância entre as pessoas (kappa).",
    },
    "kappa": {
        "titulo": "Kappa de Cohen (κ)",
        "o_que_e": "Mede o quanto duas avaliações concordam além do que concordariam por sorte. Exemplo: se quase "
                   "todas as questões são válidas, duas pessoas chutando \"válida\" concordariam quase sempre; o "
                   "kappa desconta essa concordância de graça.",
        "como_ler": "1 = concordam sempre; 0 = concordam só o que o acaso daria; abaixo de 0 = pior que o acaso. A "
                    "meta do projeto é 0,60 ou mais. \"indef.\" aparece quando não dá para calcular (por exemplo, "
                    "quando todo mundo deu a mesma resposta em tudo).",
    },
    # ------------------------------------------------------------ Treino
    "atributos": {
        "titulo": "Atributos (34 + 8)",
        "o_que_e": "Os números que o modelo lê de cada questão; ele não lê o texto diretamente. São 8 atributos de "
                   "embedding e tamanho (um embedding transforma o texto em números para medir o quanto dois "
                   "textos se parecem): 6 medem semelhanças de texto entre partes da questão (comando, resposta "
                   "marcada, alternativas e a questão-base) e 2 medem o tamanho da pergunta e da resposta. Os outros 34 são lexicais, "
                   "contados direto nas palavras: como o comando termina, se tem negação (\"exceto\"), o tamanho "
                   "e a repetição das alternativas, o quanto a resposta copia o texto, a posição do gabarito e a área.",
        "como_ler": "Mais atributos não quer dizer modelo melhor. Eles só descrevem a questão; quem decide o que "
                    "importa é o treino.",
    },
    "dobras": {
        "titulo": "Dobras (folds)",
        "o_que_e": "Na validação cruzada, os dados de desenvolvimento são divididos em partes iguais chamadas "
                   "dobras. O modelo treina com todas menos uma e é avaliado na que ficou de fora; isso se repete "
                   "até cada dobra ter sido a de fora uma vez.",
        "como_ler": "Com 5 dobras, cada configuração é treinada e avaliada 5 vezes. A nota final é a média.",
    },
    "cv_agrupada": {
        "titulo": "Validação cruzada agrupada por questão-base",
        "o_que_e": "A validação cruzada (CV) avalia o modelo em dados que ele não viu no treino, trocando a parte "
                   "de fora a cada rodada (veja dobras). \"Agrupada\" quer dizer que todas as derivadas de uma "
                   "mesma questão-base ficam juntas na mesma dobra.",
        "como_ler": "Sem agrupar, o modelo poderia ver uma irmã da questão no treino e acertar por parecença, e a "
                    "nota sairia inflada. É com a CV agrupada do desenvolvimento que o modelo é escolhido.",
    },
    "logo": {
        "titulo": "Leave-one-group-out (LOGO)",
        "o_que_e": "Outra forma de validar: deixa uma questão-base inteira de fora por vez, treina com todas as "
                   "outras e mede na que ficou de fora. É feita no desenvolvimento, com a melhor configuração de "
                   "cada família.",
        "como_ler": "É uma conferência extra. Se o F1 do LOGO for parecido com o da CV agrupada, a estimativa é "
                    "estável; se for bem diferente, o resultado depende muito de quais questões caem juntas.",
    },
    "cv_aninhada": {
        "titulo": "CV aninhada (nested CV)",
        "o_que_e": "Uma validação dentro da outra. Em cada dobra de fora, a escolha dos ajustes e do limiar é "
                   "feita só com os dados de dentro (outras 3 dobras internas), e a dobra de fora só mede.",
        "como_ler": "Ela mede o processo inteiro de escolher, sem a vantagem de ter escolhido olhando os mesmos "
                    "dados. Costuma dar um F1 um pouco menor que o da CV comum; se der muito menor, a escolha "
                    "estava se aproveitando do acaso.",
    },
    "desvio": {
        "titulo": "± desvio",
        "o_que_e": "O desvio-padrão do F1 entre as dobras da validação cruzada: o quanto a nota muda de uma dobra "
                   "para outra.",
        "como_ler": "Desvio pequeno = resultado estável. Se dois modelos diferem menos que o desvio, a diferença "
                    "entre eles pode ser só acaso.",
    },
    "baseline": {
        "titulo": "Baseline",
        "o_que_e": "Uma régua mínima: um \"modelo\" muito simples, que quase não aprende nada, colocado na "
                   "comparação para saber se o modelo de verdade vale o esforço.",
        "como_ler": "Um modelo só vale se tirar nota maior que os baselines. Se empatar, ele não aprendeu nada útil "
                    "das questões.",
    },
    "baseline_majoritaria": {
        "titulo": "Baseline: classe majoritária",
        "o_que_e": "Dá a todas as questões a mesma chance de serem inválidas: a proporção de inválidas que havia no "
                   "treino. Não olha a questão.",
        "como_ler": "Com o limiar de 0,5, ele nunca barra nada (ou barra tudo), então o F1 dele costuma ser 0 ou "
                    "baixo. É o piso absoluto.",
    },
    "baseline_similaridade": {
        "titulo": "Baseline: regra de similaridade",
        "o_que_e": "Uma regra de um atributo só: marca como inválida a questão cuja resposta marcada tem pouca "
                   "semelhança de texto com a alternativa correta (um dos atributos de embedding). O ponto de corte (\"cut\") é o que deu o melhor F1 no treino.",
        "como_ler": "É uma régua mais exigente que a majoritária: um modelo que não passa dela não está usando os "
                    "outros atributos.",
    },
    "grupos_de_atributos": {
        "titulo": "Grupos de atributos",
        "o_que_e": "O mesmo modelo escolhido, treinado de novo três vezes: só com os 8 atributos de embedding, só com os "
                   "34 lexicais e com os 42 juntos. Cada barra é o ROC-AUC fora do treino, medido na validação cruzada "
                   "(que nunca separa questões da mesma questão-base) e no teste de 2024. É só um relatório: o modelo "
                   "exportado continua sendo o de 42 atributos.",
        "como_ler": "Compare as barras de cada grupo com 0,5 (chute) e com a dos 42 juntos. Se os lexicais sozinhos "
                    "chegam perto dos 42, os embeddings não estão acrescentando nada. Os embeddings pedem o Ollama e "
                    "horas de cálculo numa máquina fraca; os lexicais saem do texto na hora.",
    },
    "auc_por_lote": {
        "titulo": "ROC-AUC dentro de cada lote",
        "o_que_e": "A mesma comparação, mas olhando só as questões de um lote por vez, com as previsões do modelo "
                   "treinado com todos os lotes. Dentro de um lote só conta a ordem entre as questões dele, então "
                   "reconhecer de qual lote a questão veio (cada gerador deixa uma marca no texto) não ajuda.",
        "como_ler": "Perto de 0,5 = nenhum sinal real dentro do lote. Um lote com poucas inválidas dá números "
                    "instáveis: veja a coluna de inválidas antes de confiar. Um lote sem as duas classes no teste "
                    "aparece como \"—\".",
    },
    "baseline_area_lote": {
        "titulo": "Baseline: área × lote",
        "o_que_e": "Um baseline que também não lê a questão: prevê a chance de inválida só pela área e pelo lote de "
                   "onde ela veio, usando a taxa de inválidas que cada combinação tinha no treino. Ele aparece no "
                   "diagnóstico do relatório do treino.",
        "como_ler": "Existe porque lotes diferentes têm taxas diferentes de inválidas. Se o modelo não ganha deste "
                    "baseline (em ROC-AUC, por uma margem pequena), ele pode estar só reconhecendo de que lote a "
                    "questão veio, e não o defeito dela.",
    },
    "familias": {
        "titulo": "Famílias de modelo",
        "o_que_e": "Os tipos de modelo testados. Cada família aprende de um jeito; dentro de cada uma, várias "
                   "configurações (hiperparâmetros) são testadas e a melhor representa a família.",
        "como_ler": "A tabela mostra a melhor configuração de cada família. ◆ marca a família exportada para o app.",
    },
    "regressao_logistica": {
        "titulo": "Regressão logística",
        "o_que_e": "Dá um peso a cada atributo e soma: a soma vira a chance de a questão ser inválida. É o modelo "
                   "mais simples e fácil de explicar.",
        "como_ler": "Se ela empata com modelos mais complexos, é um bom sinal de que não precisamos deles.",
    },
    "knn": {
        "titulo": "KNN (k vizinhos mais próximos)",
        "o_que_e": "Procura, no treino, as k questões com atributos mais parecidos com a questão nova e vê quantas "
                   "delas eram inválidas.",
        "como_ler": "Funciona bem quando questões parecidas têm o mesmo veredito.",
    },
    "arvore": {
        "titulo": "Árvore de decisão",
        "o_que_e": "Uma sequência de perguntas de sim ou não sobre os atributos (por exemplo, \"a resposta se "
                   "parece pouco com a certa?\"), até chegar a um veredito.",
        "como_ler": "Fácil de ler, mas uma árvore só costuma errar mais que as combinações de árvores abaixo.",
    },
    "floresta": {
        "titulo": "Floresta aleatória (random forest)",
        "o_que_e": "Muitas árvores de decisão, cada uma treinada com uma parte sorteada dos dados; o veredito é a "
                   "média delas.",
        "como_ler": "Costuma ser mais estável que uma árvore só, porque os erros de uma árvore se compensam com os "
                    "das outras.",
    },
    "lightgbm": {
        "titulo": "LightGBM",
        "o_que_e": "Gradient boosting: monta árvores pequenas em sequência, e cada nova árvore tenta corrigir os "
                   "erros das anteriores. LightGBM é uma biblioteca rápida que faz isso.",
        "como_ler": "Costuma ser forte em tabelas de atributos como esta, mas com poucos dados pode decorar o treino.",
    },
    "xgboost": {
        "titulo": "XGBoost",
        "o_que_e": "Outra biblioteca de gradient boosting (árvores em sequência, cada uma corrigindo as "
                   "anteriores), com detalhes de construção diferentes dos do LightGBM.",
        "como_ler": "Leia como o LightGBM: se os dois empatam, o ganho vem do método, não da biblioteca.",
    },
    "f1": {
        "titulo": "F1 da classe inválida",
        "o_que_e": "Uma nota de 0 a 1 que junta precisão e recall das questões inválidas (é a média harmônica das "
                   "duas). Ela cai tanto se o modelo deixa passar inválidas quanto se barra válidas à toa.",
        "como_ler": "Maior é melhor; 1 seria perfeito. É a métrica usada para escolher o modelo.",
    },
    "precisao": {
        "titulo": "Precisão",
        "o_que_e": "Das questões que o modelo barrou, a parte que era mesmo inválida.",
        "como_ler": "Maior é melhor. Precisão baixa = o modelo joga fora muitas questões boas. Exemplo: barrou 10 e "
                    "8 eram inválidas, precisão 0,80.",
    },
    "recall": {
        "titulo": "Recall (sensibilidade)",
        "o_que_e": "Das questões inválidas que existiam, a parte que o modelo pegou.",
        "como_ler": "Maior é melhor. A meta do filtro é 0,80: pegar pelo menos 8 de cada 10 inválidas. Exemplo: "
                    "havia 20 inválidas e ele pegou 16, recall 0,80.",
    },
    "pr_auc": {
        "titulo": "PR-AUC",
        "o_que_e": "Resume precisão e recall em todos os limiares possíveis, numa nota de 0 a 1 (a área embaixo da "
                   "curva precisão × recall).",
        "como_ler": "Maior é melhor. Um modelo que chuta tem PR-AUC perto da proporção de inválidas; acima disso, "
                    "ele separa as classes.",
    },
    "matriz_de_confusao": {
        "titulo": "Matriz de confusão",
        "o_que_e": "Conta os acertos e os erros do modelo escolhido, no limiar dele: das questões inválidas, quantas "
                   "ele barrou (verdadeiros positivos) e quantas deixou passar (falsos negativos); das válidas, "
                   "quantas liberou (verdadeiros negativos) e quantas barrou à toa (falsos positivos).",
        "como_ler": "A linha de cima é o que é válido (liberadas = verdadeiros negativos; barradas = falsos "
                    "positivos) e a linha de baixo é o que é inválido (barradas = verdadeiros positivos, onde "
                    "quanto mais forte, maior o recall; liberadas = falsos negativos, questão ruim chegando ao aluno).",
    },
    "curva_pr": {
        "titulo": "Curva precisão × recall",
        "o_que_e": "Mostra o que acontece com a precisão quando o limiar do modelo muda e o recall sobe. Cada ponto "
                   "da curva é um limiar. Os baselines só dizem sim ou não, então aparecem como um ponto cada. A "
                   "linha tracejada é o que um chute acertaria: a proporção de inválidas no teste.",
        "como_ler": "Quanto mais a curva fica no canto superior direito, melhor. Se a curva do modelo passa acima dos "
                    "pontos dos baselines e da linha do chute, ele separa as classes; perto da linha, não.",
    },
    "treino_x_validacao": {
        "titulo": "Treino × validação (sobreajuste)",
        "o_que_e": "Compara a nota do modelo nas questões em que ele treinou com a nota nas questões de fora do "
                   "fold, que ele nunca viu, para cada valor de um hiperparâmetro (por exemplo, a profundidade da "
                   "árvore).",
        "como_ler": "Treino alto e validação baixa é sobreajuste: o modelo decorou o treino. Duas notas baixas "
                    "indicam um modelo simples demais. O melhor ponto é onde a nota de validação é mais alta, não "
                    "onde a do treino é.",
    },
    "roc_auc": {
        "titulo": "ROC-AUC",
        "o_que_e": "A chance de o modelo dar uma nota de \"inválida\" maior a uma questão inválida do que a uma "
                   "válida, sorteando uma de cada. Não depende do limiar.",
        "como_ler": "0,5 = igual a chutar; 1 = separa perfeitamente. O treino avisa quando ela fica perto de 0,5 "
                    "(o modelo não tem sinal).",
    },
    "brier": {
        "titulo": "Brier",
        "o_que_e": "O erro médio, ao quadrado, entre a chance que o modelo deu e o que aconteceu (0 ou 1).",
        "como_ler": "Menor é melhor; 0 seria perfeito. Mede se as chances do modelo são confiáveis, e não só se "
                    "ele acerta o lado.",
    },
    "limiar": {
        "titulo": "Limiar (threshold)",
        "o_que_e": "O ponto de corte da chance de inválida: acima dele a questão é barrada. É escolhido na validação "
                   "cruzada como o de melhor F1 entre os que mantêm o recall em pelo menos 0,80. Os baselines usam "
                   "0,5 fixo.",
        "como_ler": "Limiar baixo barra mais (pega mais inválidas, mas joga fora mais válidas); limiar alto barra "
                    "menos.",
    },
    "teste_2024": {
        "titulo": "Teste 2024",
        "o_que_e": "A nota nas questões derivadas de 2024, que ficaram guardadas durante todo o treino.",
        "como_ler": "É a melhor estimativa de como o modelo vai se sair com questões novas. Só serve de relatório: "
                    "não escolhe modelo nem ajuste.",
    },
    "hiperparametro": {
        "titulo": "Hiperparâmetro",
        "o_que_e": "Um ajuste do modelo escolhido antes do treino, como o tamanho de uma árvore. A busca testa "
                   "várias combinações (a grade) e fica com a de maior F1 na validação cruzada.",
        "como_ler": "No gráfico, cada ponto é uma combinação testada; a barrinha em volta é o desvio entre as "
                    "dobras. O losango é a escolhida.",
    },
    "hp_c": {
        "titulo": "C (regressão logística)",
        "o_que_e": "Controla o quanto o modelo pode seguir os dados de treino. C pequeno (como 0,01) deixa o modelo "
                   "mais simples e cauteloso; C grande (como 10) deixa ele se ajustar mais.",
        "como_ler": "C grande demais pode decorar o treino e errar em questões novas; pequeno demais pode não "
                    "aprender o bastante.",
    },
    "hp_k": {
        "titulo": "k (KNN)",
        "o_que_e": "Quantas questões parecidas o KNN consulta para decidir.",
        "como_ler": "k pequeno segue casos isolados (mais ruído); k grande suaviza, mas pode apagar diferenças reais.",
    },
    "hp_profundidade": {
        "titulo": "Profundidade máxima (max_depth / depth)",
        "o_que_e": "Quantas perguntas em sequência uma árvore pode fazer até dar o veredito. Vale para a árvore, a "
                   "floresta e o boosting.",
        "como_ler": "Árvores mais fundas criam regras mais detalhadas, com mais risco de decorar o treino.",
    },
    "hp_min_folha": {
        "titulo": "Mínimo por folha (min_leaf)",
        "o_que_e": "O menor número de questões que cada ponto final da árvore precisa ter.",
        "como_ler": "Um mínimo maior impede regras feitas para uma ou duas questões isoladas.",
    },
    "hp_n_arvores": {
        "titulo": "Número de árvores (n_estimators)",
        "o_que_e": "Quantas árvores a floresta junta, ou quantas rodadas de correção o boosting faz.",
        "como_ler": "Mais árvores costumam estabilizar o resultado, até um ponto em que param de ajudar e só "
                    "deixam o treino mais lento.",
    },
    "hp_taxa_aprendizado": {
        "titulo": "Taxa de aprendizado (learning_rate)",
        "o_que_e": "No LightGBM e no XGBoost, o tamanho do passo de cada nova árvore ao corrigir as anteriores.",
        "como_ler": "Passos pequenos (como 0,05) aprendem devagar e com mais cuidado; por isso pedem mais árvores.",
    },
    "configuracoes": {
        "titulo": "Configurações testadas",
        "o_que_e": "Quantas combinações de hiperparâmetros a busca testou naquela família.",
        "como_ler": "Os baselines têm uma configuração só, porque não têm o que ajustar.",
    },
    "modelo_escolhido": {
        "titulo": "Modelo escolhido",
        "o_que_e": "A família e a configuração com o maior F1 médio na validação cruzada agrupada do "
                   "desenvolvimento, entre os modelos que não são baseline. É ele que vai para o app.",
        "como_ler": "A escolha nunca olha o teste 2024. Depois de escolhido, o teste diz se ele bate os baselines "
                    "e se atinge o recall de 0,80.",
    },
    "model_registry": {
        "titulo": "Versão e estágio no Model Registry",
        "o_que_e": "O Model Registry do MLflow guarda cada modelo treinado com um número de versão. O pipeline "
                   "tenta pôr a versão nova em Staging (aprovada para teste) se ela bater os baselines e tiver "
                   "recall de pelo menos 0,80 no teste 2024; Production é decisão de uma pessoa.",
        "como_ler": "\"None\" quer dizer que a versão foi registrada, mas não passou na regra para Staging.",
    },
    "mlflow": {
        "titulo": "MLflow",
        "o_que_e": "Uma ferramenta que guarda o histórico de cada treino: parâmetros, métricas e arquivos de cada "
                   "rodada. Há experimentos separados para os baselines, a comparação de modelos e a busca de "
                   "hiperparâmetros.",
        "como_ler": "Uma rodada por baseline, por modelo e por configuração testada. Abra o MLflow para ver os "
                    "detalhes de cada uma.",
    },
    "tabela_metas": {
        "titulo": "Tabela de metas",
        "o_que_e": "Cada linha é uma meta prometida na especificação do projeto, com o valor medido, a meta e o "
                   "arquivo de onde o número veio.",
        "como_ler": "\"atingiu\" e \"não atingiu\" comparam o valor com a meta; \"informativo\" é um número sem "
                    "meta; \"sem dados\" quer dizer que essa avaliação ainda não rodou.",
    },
    # ------------------------------------------------------------ Ganho
    "com_sem_modelo": {
        "titulo": "Com e sem o modelo",
        "o_que_e": "Sem o modelo, o aluno receberia todas as questões derivadas do teste 2024. Com o modelo, só as "
                   "que ficam abaixo do limiar. O gráfico mostra a parte de inválidas entre as que chegam ao aluno.",
        "como_ler": "A barra \"com o modelo\" deve ficar mais baixa que a \"sem o modelo\". Quanto maior a "
                    "diferença, mais o filtro protege o aluno.",
    },
    "validas_mantidas": {
        "titulo": "Válidas mantidas",
        "o_que_e": "Das questões válidas, a parte que o modelo deixou passar.",
        "como_ler": "Maior é melhor: perto de 100% quer dizer que o filtro quase não joga fora questão boa.",
    },
    "invalidas_bloqueadas": {
        "titulo": "Inválidas bloqueadas",
        "o_que_e": "Das questões inválidas, a parte que o modelo barrou. É o recall, no teste 2024.",
        "como_ler": "Maior é melhor. A meta do filtro é pelo menos 80%.",
    },
    "best_of_n": {
        "titulo": "Best-of-N",
        "o_que_e": "Como o app usa o modelo: para cada questão-base, gera N candidatas; o modelo dá a cada uma a "
                   "chance de ser inválida e o app serve a de menor chance.",
        "como_ler": "Compare \"candidata escolhida\" com \"candidata sorteada\": a diferença é o que o modelo "
                    "acrescenta ao escolher.",
    },
    "sorteio": {
        "titulo": "Candidata sorteada",
        "o_que_e": "O que o app faria sem o modelo: pegar uma das N candidatas ao acaso. O número é a chance de essa "
                   "candidata ser válida, em média sobre as questões-base.",
        "como_ler": "É a referência. A candidata escolhida pelo modelo deve ficar acima dela.",
    },
    "fallback": {
        "titulo": "Fallback à questão original",
        "o_que_e": "Se até a melhor candidata passa do limiar (o modelo acha que todas são ruins), o app serve a "
                   "própria questão do ENEM, que conta como válida. \"Usa a original\" é a parte das questões-base "
                   "em que isso aconteceu.",
        "como_ler": "\"Com a original como reserva\" é a parte de questões válidas servidas contando esse recurso. "
                    "Um fallback alto protege o aluno, mas quer dizer que poucas questões novas são aproveitadas.",
    },
    "ganho_pp": {
        "titulo": "Ganho em pontos percentuais (p.p.)",
        "o_que_e": "A diferença entre duas porcentagens, em pontos. Aqui: válidas com a candidata escolhida menos "
                   "válidas com a sorteada.",
        "como_ler": "Exemplo: de 70% para 80% é um ganho de +10 p.p. (e não de 10%). Positivo = o modelo ajuda.",
    },
    "ic95": {
        "titulo": "Intervalo de confiança de 95% (IC 95%)",
        "o_que_e": "A faixa onde o ganho verdadeiro provavelmente está. É calculada sorteando questões-base inteiras "
                   "com reposição, mil vezes, e vendo como o ganho varia (bootstrap).",
        "como_ler": "Se o intervalo inteiro está acima de zero, o ganho é consistente. Se ele cruza o zero, não dá "
                    "para dizer que o modelo ajuda com estes dados.",
    },
    # ------------------------------------------------------------ Produção
    "execucao": {
        "titulo": "Execução",
        "o_que_e": "Uma rodada completa do pipeline, identificada por um código e pela hora em que começou. Cada "
                   "execução trabalha numa pasta separada e só troca os resultados no fim, se tudo deu certo.",
        "como_ler": "Enquanto uma execução roda, as abas mostram a anterior. Se ela falhar, nada muda nas abas.",
    },
    "passos_pipeline": {
        "titulo": "Passos do pipeline",
        "o_que_e": "dados (confere os lotes) → atributos (calcula os 34 + 8 números de cada questão) → treino "
                   "(baselines, famílias, validação e teste) → filtro (com e sem o modelo e Best-of-N) → mlflow "
                   "(grava as rodadas) → registro (Model Registry) → publicar (troca os resultados) → inferencia "
                   "(manda as questões de teste para a API, quando ela existe).",
        "como_ler": "✓ = passo terminou bem; ✗ = falhou (o motivo aparece ao lado). Os segundos mostram onde o "
                    "tempo foi gasto.",
    },
    "api": {
        "titulo": "API de inferência",
        "o_que_e": "Um serviço que recebe os atributos de uma questão e devolve a chance de ela ser inválida, usando "
                   "o modelo exportado. Cada resposta fica gravada.",
        "como_ler": "\"no ar\" quer dizer que ela respondeu à checagem de saúde agora.",
    },
    "monitoramento_api": {
        "titulo": "Funcionamento da API",
        "o_que_e": "Quantas chamadas a API de inferência recebeu, quantas deram erro e quanto tempo levaram, "
                   "contadas desde que ela subiu (GET /metrics). Os cartões olham só as rotas de inferência; a "
                   "tabela mostra todas. Reiniciar a API zera os números.",
        "como_ler": "Erro é resposta com status 400 ou maior: 422 é pedido com atributos errados, 503 é API sem "
                    "modelo, 500 é falha do código. p50 é o tempo típico e p95 é o tempo que só 5% das chamadas "
                    "passam. Um p95 muito acima do p50 indica chamadas lentas de vez em quando.",
    },
    "inferencia": {
        "titulo": "Inferência",
        "o_que_e": "Usar o modelo já treinado para dar o veredito de uma questão nova. Cada inferência aqui é uma "
                   "questão que passou pela API.",
        "como_ler": "O total mostra quantas questões a API já avaliou.",
    },
    "p_invalida": {
        "titulo": "P(inválida)",
        "o_que_e": "A chance, de 0 a 1, que o modelo dá de a questão ser inválida.",
        "como_ler": "Acima do limiar, a questão é barrada. No histograma, um bom modelo junta as questões perto de "
                    "0 e perto de 1; muita coisa no meio quer dizer que ele está em dúvida.",
    },
    "bloqueadas": {
        "titulo": "Bloqueadas",
        "o_que_e": "A parte das inferências em que P(inválida) ficou acima do limiar, ou seja, que o app não "
                   "serviria.",
        "como_ler": "Compare com a proporção de inválidas dos dados: bloquear muito mais que isso quer dizer que o "
                    "filtro está jogando fora questões boas.",
    },
    "versao_modelo": {
        "titulo": "Modelo (origem e versão)",
        "o_que_e": "De onde a API carregou o modelo (um arquivo ou o Model Registry) e qual versão.",
        "como_ler": "Serve para conferir que a API usa o mesmo modelo que o treino escolheu.",
    },
    # ------------------------------------------------------------ abas opcionais
    "turno_socratico": {
        "titulo": "Turno socrático válido",
        "o_que_e": "Uma resposta do tutor que faz uma pergunta ao aluno, não entrega a resposta e está em português. "
                   "As outras barras mostram cada condição separada.",
        "como_ler": "Maior é melhor em todas, menos em \"vaza a resposta\", em que menor é melhor.",
    },
    "mcnemar": {
        "titulo": "Teste de McNemar e pares discordantes",
        "o_que_e": "Um teste estatístico para comparar duas versões nos mesmos cenários. Ele só olha os pares "
                   "discordantes: cenários em que só o tutor com o modelo foi válido, ou só o sem o modelo.",
        "como_ler": "p é a chance de uma diferença assim aparecer só por acaso. Abaixo de 0,05, a favor do modelo, a "
                    "melhora é considerada real.",
    },
    "plausibilidade": {
        "titulo": "Plausibilidade",
        "o_que_e": "A parte das perguntas do conjunto de conversas socráticas que pareceram plausíveis (perguntas "
                   "que um bom professor faria), numa amostra julgada à mão.",
        "como_ler": "A meta é 60% ou mais.",
    },
    "nota_cega": {
        "titulo": "Nota pedagógica cega",
        "o_que_e": "Uma pessoa dá nota de 1 a 5 às duas respostas de cada cenário sem saber qual veio do modelo; "
                   "uma chave separada desfaz a mistura depois.",
        "como_ler": "Maior é melhor. A meta é o modelo não ficar abaixo da versão sem ele.",
    },
    "hit_at_8": {
        "titulo": "Hit@8",
        "o_que_e": "A parte das buscas em que o item certo (a questão do ENEM ou o trecho das anotações) aparece "
                   "entre os 8 primeiros resultados. Nas consultas geradas a partir da fonte, o certo é o item de "
                   "onde a consulta saiu.",
        "como_ler": "Maior é melhor; a meta é 80%.",
    },
    "mrr": {
        "titulo": "MRR",
        "o_que_e": "Mede em que posição o trecho certo aparece: vale 1 se ele vem em primeiro, 1/2 em segundo, 1/3 "
                   "em terceiro, e assim por diante; o número é a média.",
        "como_ler": "Maior é melhor; a meta é 0,50 (em média, o trecho certo entre os dois primeiros).",
    },
    "julgamento_rag": {
        "titulo": "Julgamento humano das respostas",
        "o_que_e": "Pessoas leem as respostas: fidelidade é a parte que só diz o que as anotações dizem; precisão "
                   "das citações é a parte das citações que apontam para o trecho certo; relevância é uma nota de "
                   "1 a 5.",
        "como_ler": "Maior é melhor. As metas são 80% para fidelidade e citações e média 4 para relevância.",
    },
    "mediana_p90": {
        "titulo": "Mediana e p90",
        "o_que_e": "A mediana é o tempo do meio: metade das respostas foi mais rápida que isso. O p90 é o tempo que "
                   "90% das respostas não passaram.",
        "como_ler": "Menor é melhor. A mediana mostra o caso comum; o p90 mostra as respostas lentas.",
    },
}


def entrada(chave: str) -> dict[str, str]:
    """A entrada do glossário; levanta KeyError se a chave não existir."""
    return GLOSSARIO[chave]


def texto(chave: str) -> str:
    """O texto em Markdown que o app mostra: título, o que é e como ler."""
    e = entrada(chave)
    return f"**{e['titulo']}.** {e['o_que_e']}\n\n*Como ler:* {e['como_ler']}"


def abertura(chave: str) -> str:
    """O parágrafo curto do topo de uma aba."""
    e = entrada(chave)
    return f"{e['o_que_e']} {e['como_ler']}"
