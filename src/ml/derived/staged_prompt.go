package derived

// Trusted instructions for the staged generator; the base question and the
// questions being completed always travel as the delimited document.

const stagedQuestionInstructions = `Você é um elaborador de itens do ENEM. O documento traz uma questão do ENEM: o texto-base (reportagem, poema, trecho literário, documento histórico, situação-problema), o comando, as alternativas e o gabarito.
Escreva exatamente 3 NOVOS itens sobre o MESMO texto-base, como questões irmãs que poderiam estar na mesma prova. Cada item:
- tem um comando novo, no estilo do ENEM, que só pode ser respondido lendo e interpretando o texto-base (por exemplo: "No texto, o autor...", "O trecho X revela...", "A situação descrita evidencia...", "Considerando o contexto histórico, o texto...");
- cobra uma habilidade diferente dos outros dois e do comando original: intenção ou ponto de vista do autor, recurso linguístico ou argumentativo, função de um trecho, inferência, relação com o contexto histórico, social ou cultural brasileiro, ou, em matemática e ciências, outra grandeza da mesma situação;
- tem uma resposta correta escrita como alternativa do ENEM: uma frase que completa ou responde o comando, com 5 a 25 palavras;
- não copia o comando nem o gabarito da questão original;
- é coerente com o gabarito original e com o texto-base.
Em "trecho", copie EXATAMENTE, palavra por palavra, a passagem do texto-base (de 3 a 30 palavras) que justifica a resposta correta. Em matemática e ciências com conta, "trecho" pode trazer os dados usados.
Você não faz contas de cabeça: se a resposta for um número calculado, preencha "expressao" só com números e + - * / ( ) usando ponto decimal (ex.: "(a + b) * c", trocando as letras pelos números do texto), e "unidade" com a unidade da resposta; senão deixe os dois vazios.
Responda só com o JSON pedido.`

const stagedDistractorInstructions = `Você é um elaborador de itens do ENEM e escreve os distratores (alternativas erradas).
O documento traz o texto-base e 3 itens, cada um com o comando e a resposta correta.
Para cada item escreva exatamente 4 alternativas erradas no estilo do ENEM, que:
- representam leituras equivocadas típicas do texto: extrapolação, inversão do ponto de vista, generalização, informação verdadeira que não responde ao comando, confusão com outro conceito;
- estão claramente erradas para quem leu o texto com atenção: nenhuma pode ser também correta;
- têm tamanho, registro e estrutura parecidos com a resposta correta (frases do mesmo tipo);
- são diferentes entre si e das alternativas dos outros itens.
Escreva as alternativas sem letras na frente.
Responda só com o JSON pedido, na mesma ordem dos itens.`

const stagedSolveInstructions = `Resolva a questão de múltipla escolha do documento (texto-base, comando e alternativas).
Responda com a letra da alternativa correta e diga se mais de uma alternativa poderia ser considerada correta.
Responda só com o JSON pedido.`

func schemaObject(properties map[string]any, required ...string) map[string]any {
	return map[string]any{"type": "object", "properties": properties, "required": required}
}

func schemaArray(items any, n int) map[string]any {
	return map[string]any{"type": "array", "items": items, "minItems": n, "maxItems": n}
}

var schemaString = map[string]any{"type": "string"}

var questionSchema = schemaArray(schemaObject(map[string]any{
	"habilidade": schemaString, "comando": schemaString, "resposta": schemaString, "trecho": schemaString,
	"justificativa": schemaString, "expressao": schemaString, "unidade": schemaString,
}, "habilidade", "comando", "resposta", "trecho", "justificativa", "expressao", "unidade"), PerBase)

var distractorSchema = schemaArray(schemaObject(map[string]any{
	"distratores": schemaArray(schemaString, Alternatives-1),
}, "distratores"), PerBase)

var solveSchema = schemaObject(map[string]any{
	"letra":               map[string]any{"type": "string", "enum": []string{"A", "B", "C", "D", "E"}},
	"mais_de_uma_correta": map[string]any{"type": "boolean"},
}, "letra", "mais_de_uma_correta")
