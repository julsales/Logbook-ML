// Package validity is the questao_valida classifier of the ML track (RF04):
// features from the retrieval submodel's embeddings, Logistic Regression,
// KNN, and Decision Tree models, two baselines, grouped cross-validation,
// and the metrics in specs/features/ml-track.md. The positive class is
// "invalid", because the app uses the classifier to discard questions.
package validity

import (
	"context"
	"fmt"
	"strings"
	"unicode"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/vec"
)

// Embedder is the slice of the Ollama client feature extraction needs.
type Embedder interface {
	Embed(ctx context.Context, model string, texts []string) ([][]float32, error)
}

// PairFeatures embeds every distinct text of base and its derived pairs in
// one call and returns one feature vector per pair, in order. Training and
// the app filter both score through it, so their features match.
func PairFeatures(ctx context.Context, embedder Embedder, base enem.Question, pairs []derived.Pair) ([][]float64, error) {
	correct, err := base.CorrectAlternative()
	if err != nil {
		return nil, err
	}
	var wrong []string
	for i, alternative := range base.Alternatives {
		if enem.AlternativeLetters[i] != base.AnswerKey {
			wrong = append(wrong, alternative)
		}
	}
	basePair := base.Stem + "\n" + correct
	texts := append([]string{base.Stem, correct, basePair}, wrong...)
	for _, p := range pairs {
		texts = append(texts, p.Question, p.Answer, p.Question+"\n"+p.Answer)
	}
	vectors, err := embedUnique(ctx, embedder, texts)
	if err != nil {
		return nil, err
	}
	features := make([][]float64, len(pairs))
	for i, p := range pairs {
		t := Texts{
			Question: vectors[p.Question], Answer: vectors[p.Answer], Pair: vectors[p.Question+"\n"+p.Answer],
			Stem: vectors[base.Stem], Correct: vectors[correct], BasePair: vectors[basePair],
			QuestionText: p.Question, AnswerText: p.Answer,
		}
		for _, w := range wrong {
			t.Wrong = append(t.Wrong, vectors[w])
		}
		features[i] = Features(t)
	}
	return features, nil
}

func embedUnique(ctx context.Context, embedder Embedder, texts []string) (map[string][]float32, error) {
	vectors := make(map[string][]float32, len(texts))
	var unique []string
	for _, text := range texts {
		if _, seen := vectors[text]; !seen {
			vectors[text] = nil
			unique = append(unique, text)
		}
	}
	embedded, err := embedder.Embed(ctx, vec.EmbedModel, unique)
	if err != nil {
		return nil, fmt.Errorf("embed: %w", err)
	}
	if len(embedded) != len(unique) {
		return nil, fmt.Errorf("embedder returned %d vectors, want %d", len(embedded), len(unique))
	}
	for i, text := range unique {
		vectors[text] = embedded[i]
	}
	return vectors, nil
}

// FeatureNames documents the feature vector order.
var FeatureNames = []string{
	"cos_question_stem",          // derived question vs base stem: same content
	"cos_answer_correct",         // derived answer vs correct alternative: consistency with the key
	"cos_answer_best_wrong",      // derived answer vs closest wrong alternative: contradiction risk
	"margin_correct_minus_wrong", // positive when the answer sits closer to the key than to any distractor
	"cos_pair_base",              // question+answer vs stem+correct alternative
	"cos_question_answer",        // a question that restates its own answer is not standalone
	"log_question_words",
	"log_answer_words",
}

// Texts are the embeddings one derived question is scored from.
type Texts struct {
	Question     []float32
	Answer       []float32
	Pair         []float32
	Stem         []float32
	Correct      []float32
	BasePair     []float32
	Wrong        [][]float32
	QuestionText string
	AnswerText   string
}

// Features turns embeddings and texts into the feature vector.
func Features(t Texts) []float64 {
	bestWrong := -1.0
	for _, wrong := range t.Wrong {
		bestWrong = max(bestWrong, vec.Cosine(t.Answer, wrong))
	}
	if len(t.Wrong) == 0 {
		bestWrong = 0
	}
	correct := vec.Cosine(t.Answer, t.Correct)
	return []float64{
		vec.Cosine(t.Question, t.Stem),
		correct,
		bestWrong,
		correct - bestWrong,
		vec.Cosine(t.Pair, t.BasePair),
		vec.Cosine(t.Question, t.Answer),
		logWords(t.QuestionText),
		logWords(t.AnswerText),
	}
}

func logWords(text string) float64 {
	n := len(strings.FieldsFunc(text, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }))
	return ln1p(float64(n))
}
