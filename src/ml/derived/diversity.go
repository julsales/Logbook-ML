package derived

import (
	"regexp"
	"sort"
	"strings"
	"unicode"

	"golang.org/x/text/runes"
	"golang.org/x/text/transform"
	"golang.org/x/text/unicode/norm"
)

// NearDuplicateThreshold is the word-set Jaccard similarity at or above which
// two derived questions, or two of their answers, count as near-duplicates.
const NearDuplicateThreshold = 0.8

// Diverse reports whether no two pairs in the triple are near-duplicates:
// neither their questions nor their answers may reach NearDuplicateThreshold.
// Answer is the correct alternative's text. Repeated answers catch triples
// that only rephrase one question. An answer's
// leading alternative letter ("B) ...") is ignored, and empty answers are not
// compared.
func Diverse(pairs []Pair) bool {
	questions := make([]map[string]struct{}, len(pairs))
	answers := make([]map[string]struct{}, len(pairs))
	for i, pair := range pairs {
		questions[i] = wordSet(pair.Question)
		answers[i] = wordSet(alternativeLetter.ReplaceAllString(pair.Answer, ""))
	}
	for i := 0; i < len(pairs); i++ {
		for j := i + 1; j < len(pairs); j++ {
			if Jaccard(questions[i], questions[j]) >= NearDuplicateThreshold {
				return false
			}
			if len(answers[i]) > 0 && len(answers[j]) > 0 && Jaccard(answers[i], answers[j]) >= NearDuplicateThreshold {
				return false
			}
		}
	}
	return true
}

// alternativeLetter matches an ENEM alternative label at the start of an answer.
var alternativeLetter = regexp.MustCompile(`^\s*[A-Ea-e]\s*[).:-]\s+`)

// Jaccard is |a∩b| / |a∪b|; two empty sets are identical.
func Jaccard(a, b map[string]struct{}) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 1
	}
	intersection := 0
	for word := range a {
		if _, ok := b[word]; ok {
			intersection++
		}
	}
	return float64(intersection) / float64(len(a)+len(b)-intersection)
}

var foldAccents = transform.Chain(norm.NFD, runes.Remove(runes.In(unicode.Mn)), norm.NFC)

// sortedWords returns the folded words of text in a stable order, so two
// alternatives that differ only in case, accents or punctuation compare equal.
func sortedWords(text string) []string {
	set := wordSet(text)
	words := make([]string, 0, len(set))
	for word := range set {
		words = append(words, word)
	}
	sort.Strings(words)
	return words
}

func wordSet(text string) map[string]struct{} {
	folded, _, err := transform.String(foldAccents, strings.ToLower(text))
	if err != nil {
		folded = strings.ToLower(text)
	}
	words := strings.FieldsFunc(folded, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	set := make(map[string]struct{}, len(words))
	for _, word := range words {
		set[word] = struct{}{}
	}
	return set
}

// foldedWords returns text's words in order, lower-cased and without accents.
func foldedWords(text string) []string {
	folded, _, err := transform.String(foldAccents, strings.ToLower(text))
	if err != nil {
		folded = strings.ToLower(text)
	}
	return strings.FieldsFunc(folded, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
}
