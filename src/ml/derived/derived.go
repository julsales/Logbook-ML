// Package derived generates, checks, and summarizes the three derived
// questions a local LLM writes from each ENEM base question (ML track Front A,
// RF02 in specs/features/ml-track.md).
package derived

// PerBase is how many derived questions each base question must produce.
const PerBase = 3

// Alternatives is how many options a derived multiple-choice question has, as in the ENEM.
const Alternatives = 5

// Pair is one derived multiple-choice question: the question, its five
// alternatives (A–E, without letter labels), the letter of the correct one,
// and Answer, the correct alternative's text. Downstream code that only needs
// a question and its answer (features, quiz, flashcards) reads Answer.
type Pair struct {
	Question     string   `json:"question"`
	Alternatives []string `json:"alternatives,omitempty"`
	Key          string   `json:"key,omitempty"`
	Answer       string   `json:"answer"`
	Signals      *Signals `json:"signals,omitempty"`
	// Context is the support text the question is about (the original ENEM
	// text for staged questions); shown above the question.
	Context string `json:"context,omitempty"`
}

// Generation is one model's attempt at deriving questions from a base question.
// Pairs are kept only when the output had a valid format.
type Generation struct {
	BaseID string `json:"baseId"`
	Split  string `json:"split"`
	Area   string `json:"area"`
	Model  string `json:"model"`
	Pairs  []Pair `json:"pairs,omitempty"`
	// Rejected holds assembled items a check discarded (staged generator only).
	Rejected    []Rejected `json:"rejected,omitempty"`
	FormatValid bool       `json:"formatValid"`
	FormatError string     `json:"formatError,omitempty"`
	Diverse     bool       `json:"diverse"`
	Seconds     float64    `json:"seconds"`
	Synthetic   bool       `json:"synthetic"`
}

// Key identifies a generation so interrupted runs can resume.
func (g Generation) Key() string {
	return g.Model + "\x00" + g.BaseID
}
