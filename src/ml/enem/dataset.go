package enem

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
)

// maxRecordBytes bounds one JSONL line so a malformed file cannot exhaust memory.
const maxRecordBytes = 1 << 20

// ErrNoQuestions means a dataset file held no usable text-only questions.
var ErrNoQuestions = errors.New("dataset has no text-only questions")

// rawRecord mirrors the maritaca-ai/enem row shape. The dataset follows the
// gpt-4-enem layout: IU marks questions that need image understanding. ledor
// only says the question also appears in the screen-reader edition (most
// 2022–2023 rows carry it, and ids are unique per edition), so it is not a
// reason to skip. Extra or missing fields are tolerated.
type rawRecord struct {
	ID           string          `json:"id"`
	Exam         json.RawMessage `json:"exam"`
	Area         string          `json:"area"`
	Question     string          `json:"question"`
	Alternatives []string        `json:"alternatives"`
	Label        string          `json:"label"`
	Figures      []any           `json:"figures"`
	IU           bool            `json:"IU"`
}

// ParseStats reports what ParseJSONL kept and why it skipped records.
type ParseStats struct {
	Read         int
	Kept         int
	SkippedImage int
	Invalid      int
}

var (
	imagePlaceholder = regexp.MustCompile(`\[\[\s*placeholder\s*\]\]|!\[`)
	trailingNumber   = regexp.MustCompile(`(\d+)\D*$`)
)

// ParseJSONL reads one dataset file and returns its text-only questions.
// defaultYear is used when a record does not name its exam edition.
func ParseJSONL(r io.Reader, defaultYear int) ([]Question, ParseStats, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), maxRecordBytes)

	var stats ParseStats
	var questions []Question
	line := 0
	for scanner.Scan() {
		line++
		text := strings.TrimSpace(scanner.Text())
		if text == "" {
			continue
		}
		stats.Read++
		var record rawRecord
		if err := json.Unmarshal([]byte(text), &record); err != nil {
			return nil, stats, fmt.Errorf("line %d: %w", line, err)
		}
		question, skip := classify(record, defaultYear)
		switch skip {
		case skipNone:
			stats.Kept++
			questions = append(questions, question)
		case skipImage:
			stats.SkippedImage++
		default:
			stats.Invalid++
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, stats, fmt.Errorf("read dataset: %w", err)
	}
	if len(questions) == 0 {
		return nil, stats, ErrNoQuestions
	}
	return questions, stats, nil
}

type skipReason int

const (
	skipNone skipReason = iota
	skipImage
	skipInvalid
)

func hasImagePlaceholder(record rawRecord) bool {
	if imagePlaceholder.MatchString(record.Question) {
		return true
	}
	for _, alternative := range record.Alternatives {
		if imagePlaceholder.MatchString(alternative) {
			return true
		}
	}
	return false
}

func classify(record rawRecord, defaultYear int) (Question, skipReason) {
	if record.IU || len(record.Figures) > 0 || hasImagePlaceholder(record) {
		return Question{}, skipImage
	}

	question := Question{
		ID:           strings.TrimSpace(record.ID),
		Year:         examYear(record.Exam, defaultYear),
		Number:       questionNumber(record.ID),
		Stem:         strings.TrimSpace(record.Question),
		Alternatives: trimAll(record.Alternatives),
		AnswerKey:    strings.ToUpper(strings.TrimSpace(record.Label)),
	}
	area, ok := ParseArea(record.Area)
	if !ok {
		area, ok = AreaForNumber(question.Number)
	}
	if !ok || question.ID == "" || question.Stem == "" || question.Year == 0 {
		return Question{}, skipInvalid
	}
	question.Area = area
	if len(question.Alternatives) != len(AlternativeLetters) {
		return Question{}, skipInvalid
	}
	if _, err := question.CorrectAlternative(); err != nil {
		return Question{}, skipInvalid
	}
	question.ID = fmt.Sprintf("%d-%s", question.Year, question.ID)
	return question, skipNone
}

func examYear(raw json.RawMessage, fallback int) int {
	text := strings.Trim(strings.TrimSpace(string(raw)), `"`)
	if year, err := strconv.Atoi(text); err == nil && year >= 1998 && year <= 2100 {
		return year
	}
	return fallback
}

func questionNumber(id string) int {
	match := trailingNumber.FindStringSubmatch(id)
	if match == nil {
		return 0
	}
	number, err := strconv.Atoi(match[1])
	if err != nil {
		return 0
	}
	return number
}

func trimAll(values []string) []string {
	out := make([]string, 0, len(values))
	for _, value := range values {
		out = append(out, strings.TrimSpace(value))
	}
	return out
}
