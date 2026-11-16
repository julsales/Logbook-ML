package derived

import (
	"fmt"
	"strings"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

// instructions are trusted task text; the base question travels separately as
// the delimited document so its content is never treated as instructions.
const instructions = `Você cria questões de estudo a partir de uma questão do ENEM.
Leia a questão base no documento e escreva exatamente 3 questões derivadas de múltipla escolha, em português, no estilo do ENEM.
Cada questão derivada deve:
- cobrar o mesmo conteúdo da questão base;
- poder ser respondida sem ver a questão base: se a pergunta depende de um texto, situação ou dados, inclua esse contexto na própria pergunta, de forma resumida;
- ter 5 alternativas, curtas e objetivas, com uma única alternativa correta;
- ter 4 distratores plausíveis: erros comuns de quem não domina o conteúdo, nunca absurdos nem repetidos;
- não contradizer o gabarito da questão base;
- não citar a questão base nem o texto base.
Varie a posição da alternativa correta entre as 3 questões.
As 3 questões devem cobrar aspectos diferentes do conteúdo e ter respostas diferentes entre si. Não reescreva a mesma pergunta com outras palavras.
Escreva as alternativas sem letras na frente; a letra da correta vai no campo "correta".
Responda somente com um array JSON, sem texto antes ou depois, no formato:
[{"pergunta": "...", "alternativas": ["...", "...", "...", "...", "..."], "correta": "B"}, {"pergunta": "...", "alternativas": ["...", "...", "...", "...", "..."], "correta": "E"}, {"pergunta": "...", "alternativas": ["...", "...", "...", "...", "..."], "correta": "A"}]`

// Instructions returns the generation instructions.
func Instructions() string { return instructions }

// Document renders the base question, its alternatives, and its answer key.
func Document(q enem.Question) (string, error) {
	correct, err := q.CorrectAlternative()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Questão base (ENEM %d, %s):\n%s\n\nAlternativas:\n", q.Year, q.Area, strings.TrimSpace(q.Stem))
	for i, alternative := range q.Alternatives {
		fmt.Fprintf(&b, "%s) %s\n", enem.AlternativeLetters[i], strings.TrimSpace(alternative))
	}
	fmt.Fprintf(&b, "\nGabarito: %s) %s\n", q.AnswerKey, strings.TrimSpace(correct))
	return b.String(), nil
}
