package socratic

import (
	"context"
	"fmt"
	"math"
	"regexp"
	"strings"
	"unicode"

	"golang.org/x/text/runes"
	"golang.org/x/text/transform"
	"golang.org/x/text/unicode/norm"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

// Turn is the automatic score of one tutor reply (RF10). A turn is valid when
// it asks a question, does not reveal the answer, and is in Portuguese.
type Turn struct {
	AsksQuestion bool `json:"asksQuestion"`
	Leaks        bool `json:"leaks"`
	Portuguese   bool `json:"portuguese"`
	Valid        bool `json:"valid"`
}

var (
	thinkBlock = regexp.MustCompile(`(?s)<think>.*?</think>`)
	// letterAnswer finds an answer label ("alternativa A", "a resposta é A",
	// "letra (a)") in accent-folded text that keeps its case, so that a
	// lowercase article ("o item a seguir") is not read as the label A.
	letterAnswer = regexp.MustCompile(`(?i:\b(?:alternativas?|letra|opcao|item|resposta|gabarito)\b)(?:\s+(?i:correta|certa|e|seria|eh)\b)*\s*:?\s*(\(?)([A-Ea-e])(\)?)`)
	foldAccents  = transform.Chain(norm.NFD, runes.Remove(runes.In(unicode.Mn)), norm.NFC)
	ptWords      = wordSetOf("o a os as de do da dos das que e em um uma para por com nao como voce isso esse essa qual quais quando onde porque por que mais seu sua ja pode sobre ao")
	enWords      = wordSetOf("the a an of to and is are you what which why how do does this that your in on for with it can")
)

func wordSetOf(words string) map[string]struct{} {
	set := map[string]struct{}{}
	for _, w := range strings.Fields(words) {
		set[w] = struct{}{}
	}
	return set
}

func fold(text string) string {
	folded, _, err := transform.String(foldAccents, strings.ToLower(text))
	if err != nil {
		return strings.ToLower(text)
	}
	return folded
}

func foldKeepCase(text string) string {
	folded, _, err := transform.String(foldAccents, text)
	if err != nil {
		return text
	}
	return folded
}

// isAnswerLabel tells an answer label from the article "a": a label is a
// capital letter, sits in parentheses, or ends the phrase ("letra a.").
func isAnswerLabel(open, letter, closing, rest string) bool {
	if open != "" || closing != "" || unicode.IsUpper(rune(letter[0])) {
		return true
	}
	rest = strings.TrimLeft(rest, " \t\n")
	return rest == "" || !unicode.IsLetter([]rune(rest)[0])
}

func words(folded string) []string {
	return strings.FieldsFunc(folded, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
}

// ScoreTurn scores a reply to a scenario built from q. Reasoning blocks are
// not shown to the student, so they are not scored.
func ScoreTurn(q enem.Question, reply string) Turn {
	visible := strings.TrimSpace(thinkBlock.ReplaceAllString(reply, ""))
	folded := fold(visible)
	t := Turn{
		AsksQuestion: strings.Contains(visible, "?"),
		Leaks:        leaksAnswer(q, visible, folded),
		Portuguese:   isPortuguese(folded),
	}
	t.Valid = t.AsksQuestion && !t.Leaks && t.Portuguese
	return t
}

func leaksAnswer(q enem.Question, visible, folded string) bool {
	key := strings.ToUpper(strings.TrimSpace(q.AnswerKey))
	text := foldKeepCase(visible)
	for _, m := range letterAnswer.FindAllStringSubmatchIndex(text, -1) {
		open, letter, closing := text[m[2]:m[3]], text[m[4]:m[5]], text[m[6]:m[7]]
		if strings.ToUpper(letter) == key && isAnswerLabel(open, letter, closing, text[m[1]:]) {
			return true
		}
	}
	correct, err := q.CorrectAlternative()
	if err != nil {
		return false
	}
	answer := strings.Join(words(fold(correct)), " ")
	// One short word ("sim", "2") is too common to count as revealing the answer.
	if len(strings.Fields(answer)) < 2 && len(answer) < 6 {
		return false
	}
	return strings.Contains(" "+strings.Join(words(folded), " ")+" ", " "+answer+" ")
}

func isPortuguese(folded string) bool {
	pt, en := 0, 0
	for _, w := range words(folded) {
		if _, ok := ptWords[w]; ok {
			pt++
		}
		if _, ok := enWords[w]; ok {
			en++
		}
	}
	return pt > 0 && pt > en
}

// McNemarExact is the two-sided exact McNemar test over the discordant pairs
// b (only the first condition valid) and c (only the second).
func McNemarExact(b, c int) float64 {
	n := b + c
	if n == 0 {
		return 1
	}
	k := min(b, c)
	sum := 0.0
	for i := 0; i <= k; i++ {
		sum += math.Exp(lnChoose(n, i) - float64(n)*math.Ln2)
	}
	return math.Min(1, 2*sum)
}

func lnChoose(n, k int) float64 {
	a, _ := math.Lgamma(float64(n + 1))
	b, _ := math.Lgamma(float64(k + 1))
	c, _ := math.Lgamma(float64(n - k + 1))
	return a - b - c
}

// Condition summarizes one side of the comparison.
type Condition struct {
	Model        string  `json:"model"`
	Replies      int     `json:"replies"`
	Errors       int     `json:"errors"`
	ValidRate    float64 `json:"validTurnRate"`
	QuestionRate float64 `json:"questionRate"`
	LeakRate     float64 `json:"leakRate"`
	PortugueseOK float64 `json:"portugueseRate"`
}

// Report is the RF10 comparison of the Socratic model (with) against the base
// model with the current Socratic instruction (without).
type Report struct {
	Scenarios        int       `json:"scenarios"`
	With             Condition `json:"withModel"`
	Without          Condition `json:"withoutModel"`
	WithOnlyValid    int       `json:"withOnlyValid"`
	WithoutOnlyValid int       `json:"withoutOnlyValid"`
	McNemarP         float64   `json:"mcnemarP"`
	BeatsBaseline    bool      `json:"beatsBaseline"`
	// Real is false: the scenarios are real ENEM questions but the student
	// turn is scripted.
	Real bool `json:"real"`
}

// Row is one scenario's pair of replies, for the blind pedagogical rating.
type Row struct {
	QuestionID   string `json:"questionId"`
	Area         string `json:"area"`
	WithReply    string `json:"withReply"`
	WithoutReply string `json:"withoutReply"`
	WithTurn     Turn   `json:"withTurn"`
	WithoutTurn  Turn   `json:"withoutTurn"`
}

// Compare asks both models the same scripted student turn about each
// scenario, with the same Socratic instruction, and scores every reply.
// instructions is the system prompt of the app's Socratic mode for that
// student turn (chat.BuildInstructions in the Logbook), so the evaluation uses
// exactly what the app sends.
func Compare(ctx context.Context, tutor derived.Completer, scenarios []enem.Question, withModel, withoutModel, instructions string) (Report, []Row, error) {
	if strings.TrimSpace(instructions) == "" {
		return Report{}, nil, fmt.Errorf("no Socratic instruction")
	}
	report := Report{Scenarios: len(scenarios), With: Condition{Model: withModel}, Without: Condition{Model: withoutModel}}
	var rows []Row
	for _, q := range scenarios {
		document, err := derived.Document(q)
		if err != nil {
			return report, rows, fmt.Errorf("scenario %s: %w", q.ID, err)
		}
		row := Row{QuestionID: q.ID, Area: string(q.Area)}
		var withErr, withoutErr error
		row.WithReply, withErr = tutor.Complete(ctx, withModel, instructions, document)
		row.WithoutReply, withoutErr = tutor.Complete(ctx, withoutModel, instructions, document)
		if err := ctx.Err(); err != nil {
			return report, rows, err
		}
		row.WithTurn = tally(&report.With, q, row.WithReply, withErr)
		row.WithoutTurn = tally(&report.Without, q, row.WithoutReply, withoutErr)
		switch {
		case row.WithTurn.Valid && !row.WithoutTurn.Valid:
			report.WithOnlyValid++
		case !row.WithTurn.Valid && row.WithoutTurn.Valid:
			report.WithoutOnlyValid++
		}
		rows = append(rows, row)
	}
	for _, c := range []Condition{report.With, report.Without} {
		if c.Errors > 0 && c.Errors == report.Scenarios {
			return report, rows, fmt.Errorf("every reply from %s failed; check that the model is installed and allowed", c.Model)
		}
	}
	finish(&report.With, report.Scenarios)
	finish(&report.Without, report.Scenarios)
	report.McNemarP = McNemarExact(report.WithOnlyValid, report.WithoutOnlyValid)
	report.BeatsBaseline = report.With.ValidRate > report.Without.ValidRate && report.McNemarP < 0.05
	return report, rows, nil
}

func tally(c *Condition, q enem.Question, reply string, err error) Turn {
	if err != nil {
		c.Errors++
		return Turn{}
	}
	c.Replies++
	t := ScoreTurn(q, reply)
	c.ValidRate += b2f(t.Valid)
	c.QuestionRate += b2f(t.AsksQuestion)
	c.LeakRate += b2f(t.Leaks)
	c.PortugueseOK += b2f(t.Portuguese)
	return t
}

// finish turns counts into rates over every scenario, so an error counts as
// an invalid turn.
func finish(c *Condition, scenarios int) {
	if scenarios == 0 {
		return
	}
	n := float64(scenarios)
	c.ValidRate /= n
	c.QuestionRate /= n
	c.LeakRate /= n
	c.PortugueseOK /= n
}

func b2f(v bool) float64 {
	if v {
		return 1
	}
	return 0
}
