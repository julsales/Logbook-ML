package derived

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

// StructuredCompleter sends trusted instructions plus a delimited document to
// a local model and constrains the reply to a JSON schema. think turns the
// model's reasoning mode on or off where the model supports it.
type StructuredCompleter interface {
	CompleteJSON(ctx context.Context, modelID, instructions, document string, schema any, think bool) (string, error)
}

// Embedder returns one vector per text (same shape as validity.Embedder).
type Embedder interface {
	Embed(ctx context.Context, model string, texts []string) ([][]float32, error)
}

// Signals are cheap per-item checks kept with every derived question, both as
// filters and as material for EDA and classifier features.
type Signals struct {
	Computed       bool    `json:"computed"`                // the answer came from the calculator
	Expression     string  `json:"expression,omitempty"`    // the arithmetic the model wrote
	MaxSimilarity  float64 `json:"maxSimilarity,omitempty"` // highest cosine between the key and a distractor
	SolverPick     string  `json:"solverPick,omitempty"`    // letter the self-check chose
	SolverMultiple bool    `json:"solverMultiple,omitempty"`
	Skill          string  `json:"skill,omitempty"` // reading skill the command targets
	Quote          string  `json:"quote,omitempty"` // passage the model cites for the key
	QuoteFound     bool    `json:"quoteFound"`      // the passage exists in the support text
	// Verifier and VerifierCorrect record the external check: which letters
	// the verifier judged correct (the item passes with exactly the key).
	Verifier        string   `json:"verifier,omitempty"`
	VerifierCorrect []string `json:"verifierCorrect,omitempty"`
}

// Rejected is an assembled item a check discarded, kept for analysis.
type Rejected struct {
	Pair
	Reason string `json:"reason"`
}

// StagedGenerator writes multiple-choice derived questions in stages so the
// answer key is correct by construction: the model writes each question with
// its correct answer (arithmetic goes through Eval), then the distractors;
// the code shuffles the five alternatives and records the key; deterministic
// checks and a blind self-check discard broken items.
type StagedGenerator struct {
	Completer StructuredCompleter
	// Embedder and EmbedModel, when set, measure how close each distractor is
	// to the key; items at or above SimilarityLimit are discarded.
	Embedder        Embedder
	EmbedModel      string
	SimilarityLimit float64
	Timeout         time.Duration
	Now             func() time.Time
}

type stagedQuestion struct {
	Habilidade    string `json:"habilidade"`
	Trecho        string `json:"trecho"`
	Pergunta      string `json:"comando"`
	Resposta      string `json:"resposta"`
	Justificativa string `json:"justificativa"`
	Expressao     string `json:"expressao"`
	Unidade       string `json:"unidade"`
}

type stagedDistractors struct {
	Distratores []string `json:"distratores"`
}

// Generate runs the stages for one base question. Model and format failures
// are recorded in the Generation; only cancelling ctx and an unusable base
// question return an error.
func (g StagedGenerator) Generate(ctx context.Context, base enem.Question, split, model string) (Generation, error) {
	document, err := Document(base)
	if err != nil {
		return Generation{}, err
	}
	now := g.Now
	if now == nil {
		now = time.Now
	}
	result := Generation{BaseID: base.ID, Split: split, Area: string(base.Area), Model: model, Synthetic: true}
	callCtx := ctx
	if g.Timeout > 0 {
		var cancel context.CancelFunc
		callCtx, cancel = context.WithTimeout(ctx, g.Timeout)
		defer cancel()
	}
	started := now()
	defer func() { result.Seconds = now().Sub(started).Seconds() }()

	support, _ := SplitStem(base.Stem)
	questions, err := g.questions(callCtx, model, document)
	if err != nil {
		if ctx.Err() != nil {
			return Generation{}, ctx.Err()
		}
		result.FormatError = failure(callCtx, err)
		result.Seconds = now().Sub(started).Seconds()
		return result, nil
	}
	pairs, rejected, err := g.assemble(callCtx, model, base, support, questions)
	if err != nil {
		if ctx.Err() != nil {
			return Generation{}, ctx.Err()
		}
		result.FormatError = failure(callCtx, err)
		result.Seconds = now().Sub(started).Seconds()
		return result, nil
	}
	result.FormatValid = true
	result.Pairs = pairs
	result.Rejected = rejected
	all := make([]Pair, 0, len(pairs)+len(rejected))
	all = append(all, pairs...)
	for _, r := range rejected {
		all = append(all, r.Pair)
	}
	result.Diverse = Diverse(all)
	result.Seconds = now().Sub(started).Seconds()
	return result, nil
}

func failure(ctx context.Context, err error) string {
	if ctx.Err() != nil {
		return "timeout"
	}
	return err.Error()
}

// questions asks for the three questions, retrying once: with reasoning on, a
// reply occasionally ends inside the reasoning and comes back empty.
func (g StagedGenerator) questions(ctx context.Context, model, document string) ([]stagedQuestion, error) {
	var questions []stagedQuestion
	var err error
	for attempt := 0; attempt < 2; attempt++ {
		if questions, err = g.askQuestions(ctx, model, document); err == nil || ctx.Err() != nil {
			break
		}
	}
	return questions, err
}

func (g StagedGenerator) askQuestions(ctx context.Context, model, document string) ([]stagedQuestion, error) {
	reply, err := g.Completer.CompleteJSON(ctx, model, stagedQuestionInstructions, document, questionSchema, true)
	if err != nil {
		return nil, fmt.Errorf("model error: %w", err)
	}
	var questions []stagedQuestion
	if err := json.Unmarshal([]byte(reply), &questions); err != nil {
		return nil, fmt.Errorf("decode questions: %w", err)
	}
	if len(questions) != PerBase {
		return nil, fmt.Errorf("got %d questions, want %d", len(questions), PerBase)
	}
	for i := range questions {
		q := &questions[i]
		q.Pergunta, q.Resposta = strings.TrimSpace(q.Pergunta), strings.TrimSpace(q.Resposta)
		if expression := strings.TrimSpace(q.Expressao); expression != "" {
			if v, err := Eval(expression); err == nil {
				q.Resposta = WithUnit(FormatNumber(v), q.Unidade)
				q.Expressao = expression
				continue
			}
		}
		q.Expressao = ""
		if q.Pergunta == "" || q.Resposta == "" {
			return nil, fmt.Errorf("question %d is empty", i+1)
		}
	}
	return questions, nil
}

// assemble asks for distractors (one retry when a structural check fails),
// shuffles each item, and runs the checks.
func (g StagedGenerator) assemble(ctx context.Context, model string, base enem.Question, support string, questions []stagedQuestion) ([]Pair, []Rejected, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "Texto-base:\n%s\n\n", support)
	for i, q := range questions {
		fmt.Fprintf(&b, "Item %d\nComando: %s\nResposta correta: %s\nPor que está certa: %s\n\n", i+1, q.Pergunta, q.Resposta, strings.TrimSpace(q.Justificativa))
	}
	var items []Pair
	var reasons []string
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		reply, err := g.Completer.CompleteJSON(ctx, model, stagedDistractorInstructions, b.String(), distractorSchema, true)
		if err != nil {
			lastErr = fmt.Errorf("model error: %w", err)
			if ctx.Err() != nil {
				return nil, nil, lastErr
			}
			continue
		}
		var sets []stagedDistractors
		if err := json.Unmarshal([]byte(reply), &sets); err != nil || len(sets) != PerBase {
			lastErr = fmt.Errorf("decode distractors: got %d sets: %v", len(sets), err)
			continue
		}
		items, reasons = g.build(model, base, support, questions, sets)
		lastErr = nil
		if !anyReason(reasons) {
			break
		}
	}
	if lastErr != nil {
		return nil, nil, lastErr
	}
	var kept []Pair
	var rejected []Rejected
	for i, item := range items {
		reason := reasons[i]
		if reason == "" {
			reason = g.similar(ctx, &item)
		}
		if reason == "" {
			reason = g.selfCheck(ctx, model, support, &item)
		}
		if reason != "" {
			rejected = append(rejected, Rejected{Pair: item, Reason: reason})
			continue
		}
		kept = append(kept, item)
	}
	return kept, rejected, nil
}

func anyReason(reasons []string) bool {
	for _, r := range reasons {
		if r != "" {
			return true
		}
	}
	return false
}

// build turns each question and its distractors into a shuffled item and
// returns, per item, the structural reason to discard it ("" when it passes).
// Numeric answers get their distractors from NumericDistractors.
func (g StagedGenerator) build(model string, base enem.Question, support string, questions []stagedQuestion, sets []stagedDistractors) ([]Pair, []string) {
	exam := map[string]bool{}
	for _, a := range base.Alternatives {
		exam[foldKey(a)] = true
	}
	used := map[string]bool{}
	items := make([]Pair, len(questions))
	reasons := make([]string, len(questions))
	for i, q := range questions {
		distractors := sets[i].Distratores
		if q.Expressao != "" {
			v, _ := Eval(q.Expressao)
			distractors = NumericDistractors(q.Expressao, v, q.Unidade)
		}
		options := []string{StyleAlternative(q.Resposta)}
		for _, d := range distractors {
			options = append(options, StyleAlternative(alternativeLetter.ReplaceAllString(d, "")))
		}
		reasons[i] = structuralReason(options, exam, used)
		found := QuoteIn(q.Trecho, support)
		if reasons[i] == "" && !found && q.Expressao == "" {
			reasons[i] = "cited passage is not in the support text"
		}
		for _, o := range options {
			used[foldKey(o)] = true
		}
		items[i] = shuffle(model, base.ID, i, q, options)
		items[i].Context = support
		items[i].Signals.Skill, items[i].Signals.Quote, items[i].Signals.QuoteFound = strings.TrimSpace(q.Habilidade), strings.TrimSpace(q.Trecho), found
	}
	return items, reasons
}

func structuralReason(options []string, exam, used map[string]bool) string {
	if len(options) != Alternatives {
		return fmt.Sprintf("got %d alternatives, want %d", len(options), Alternatives)
	}
	key := foldKey(options[0])
	seen := map[string]bool{}
	for _, o := range options {
		k := foldKey(o)
		switch {
		case k == "":
			return "empty alternative"
		case seen[k]:
			return "repeated alternative"
		case k != key && exam[k]:
			return "copied an alternative from the exam"
		case k != key && used[k]:
			return "reused an alternative from another question"
		}
		seen[k] = true
	}
	return ""
}

func foldKey(text string) string { return strings.Join(sortedWords(text), " ") }

// shuffle places the correct answer (options[0]) at a position that depends
// only on model, base id and index, so reruns are reproducible.
func shuffle(model, baseID string, index int, q stagedQuestion, options []string) Pair {
	h := fnv.New64a()
	h.Write([]byte(model + "\x00" + baseID + "\x00" + strconv.Itoa(index)))
	perm := rand.New(rand.NewPCG(h.Sum64(), 7)).Perm(len(options))
	alternatives := make([]string, len(options))
	for from, to := range perm {
		alternatives[to] = options[from]
	}
	return Pair{
		Question:     q.Pergunta,
		Alternatives: alternatives,
		Key:          string("ABCDE"[perm[0]]),
		Answer:       options[0],
		Signals:      &Signals{Computed: q.Expressao != "", Expression: q.Expressao},
	}
}

func (g StagedGenerator) similar(ctx context.Context, item *Pair) string {
	if g.Embedder == nil || g.EmbedModel == "" {
		return ""
	}
	texts := make([]string, len(item.Alternatives))
	for i, a := range item.Alternatives {
		texts[i] = "search_document: " + a
	}
	vectors, err := g.Embedder.Embed(ctx, g.EmbedModel, texts)
	if err != nil || len(vectors) != len(texts) {
		return ""
	}
	key := strings.Index("ABCDE", item.Key)
	for i, v := range vectors {
		if i != key {
			item.Signals.MaxSimilarity = math.Max(item.Signals.MaxSimilarity, cosine(vectors[key], v))
		}
	}
	if g.SimilarityLimit > 0 && !item.Signals.Computed && item.Signals.MaxSimilarity >= g.SimilarityLimit {
		return fmt.Sprintf("distractor nearly identical to the key (%.2f)", item.Signals.MaxSimilarity)
	}
	return ""
}

func cosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / math.Sqrt(na*nb)
}

var errNoVerdict = errors.New("self-check gave no verdict")

// selfCheck has the model solve the assembled item without the key. A
// different letter or "more than one is correct" discards it.
func (g StagedGenerator) selfCheck(ctx context.Context, model, support string, item *Pair) string {
	var b strings.Builder
	b.WriteString(support + "\n\n" + item.Question + "\n")
	for i, a := range item.Alternatives {
		fmt.Fprintf(&b, "%c) %s\n", 'A'+i, a)
	}
	reply, err := g.Completer.CompleteJSON(ctx, model, stagedSolveInstructions, b.String(), solveSchema, true)
	var verdict struct {
		Letra    string `json:"letra"`
		Multiple bool   `json:"mais_de_uma_correta"`
	}
	if err == nil {
		err = json.Unmarshal([]byte(reply), &verdict)
	}
	if err != nil || verdict.Letra == "" {
		return errNoVerdict.Error()
	}
	item.Signals.SolverPick, item.Signals.SolverMultiple = verdict.Letra, verdict.Multiple
	switch {
	case verdict.Letra != item.Key:
		return "self-check chose another letter"
	case verdict.Multiple:
		return "self-check saw more than one correct alternative"
	}
	return ""
}

// SplitStem separates an ENEM stem into the support text and the command:
// the command is the last paragraph, or the last sentence when the stem is a
// single paragraph.
func SplitStem(stem string) (support, command string) {
	stem = strings.TrimSpace(stem)
	if i := strings.LastIndex(stem, "\n"); i > 0 && len(stem)-i < 500 {
		return strings.TrimSpace(stem[:i]), strings.TrimSpace(stem[i+1:])
	}
	if i := strings.LastIndex(strings.TrimRight(stem, ". "), ". "); i > 0 {
		return strings.TrimSpace(stem[:i+1]), strings.TrimSpace(stem[i+2:])
	}
	return stem, ""
}

// QuoteIn reports whether quote (at least three words) appears in text,
// ignoring case, accents and punctuation.
func QuoteIn(quote, text string) bool {
	q := strings.Join(foldedWords(quote), " ")
	return len(strings.Fields(q)) >= 3 && strings.Contains(" "+strings.Join(foldedWords(text), " ")+" ", " "+q+" ")
}

// StyleAlternative gives every alternative the same shape (capital first
// letter, one final period) so style never gives the key away; numbers keep
// their form.
func StyleAlternative(a string) string {
	a = strings.TrimSpace(strings.TrimRight(strings.TrimSpace(a), ".; "))
	if a == "" || numericAlternative.MatchString(a) {
		return a
	}
	r := []rune(a)
	r[0] = unicode.ToUpper(r[0])
	return string(r) + "."
}

var numericAlternative = regexp.MustCompile(`^-?[0-9]`)
