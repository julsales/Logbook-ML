package enem

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"time"

	"github.com/Logbook-Team/logbook-ml/src/ml/vec"
)

type repository struct {
	db *sql.DB
}

func newRepository(db *sql.DB) *repository {
	return &repository{db: db}
}

// upsertQuestions stores questions in one transaction. Re-importing the same
// edition updates rows in place and drops embeddings whose text changed.
func (r *repository) upsertQuestions(questions []Question) error {
	tx, err := r.db.Begin()
	if err != nil {
		return fmt.Errorf("begin enem import: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	now := time.Now().UTC().Format(time.RFC3339Nano)
	for _, q := range questions {
		alternatives, err := json.Marshal(q.Alternatives)
		if err != nil {
			return fmt.Errorf("encode alternatives: %w", err)
		}
		result, err := tx.Exec(
			`INSERT INTO enem_questions (id, year, number, area, stem, alternatives_json, answer_key, created_at, updated_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
			 ON CONFLICT(id) DO UPDATE SET
			   year = excluded.year, number = excluded.number, area = excluded.area,
			   stem = excluded.stem, alternatives_json = excluded.alternatives_json,
			   answer_key = excluded.answer_key, updated_at = excluded.updated_at
			 WHERE enem_questions.stem <> excluded.stem
			    OR enem_questions.alternatives_json <> excluded.alternatives_json
			    OR enem_questions.answer_key <> excluded.answer_key
			    OR enem_questions.area <> excluded.area`,
			q.ID, q.Year, q.Number, string(q.Area), q.Stem, string(alternatives), q.AnswerKey, now, now,
		)
		if err != nil {
			return fmt.Errorf("upsert enem question: %w", err)
		}
		if changed, _ := result.RowsAffected(); changed > 0 {
			if _, err := tx.Exec(`DELETE FROM enem_embeddings WHERE question_id = ?`, q.ID); err != nil {
				return fmt.Errorf("invalidate enem embedding: %w", err)
			}
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit enem import: %w", err)
	}
	return nil
}

const questionColumns = `q.id, q.year, q.number, q.area, q.stem, q.alternatives_json, q.answer_key`

func scanQuestion(scanner interface{ Scan(...any) error }, extra ...any) (Question, error) {
	var q Question
	var area, alternatives string
	dest := append([]any{&q.ID, &q.Year, &q.Number, &area, &q.Stem, &alternatives, &q.AnswerKey}, extra...)
	if err := scanner.Scan(dest...); err != nil {
		return Question{}, err
	}
	q.Area = Area(area)
	if err := json.Unmarshal([]byte(alternatives), &q.Alternatives); err != nil {
		return Question{}, fmt.Errorf("decode alternatives for %s: %w", q.ID, err)
	}
	return q, nil
}

// pendingQuestion is a question to embed plus the updated_at it was read at,
// so a vector computed from stale text is not saved over a newer import.
type pendingQuestion struct {
	Question Question
	Version  string
}

func (r *repository) questionsMissingEmbedding(modelID string) ([]pendingQuestion, error) {
	rows, err := r.db.Query(
		`SELECT `+questionColumns+`, q.updated_at
		 FROM enem_questions q
		 LEFT JOIN enem_embeddings e ON e.question_id = q.id AND e.model_id = ?
		 WHERE e.question_id IS NULL
		 ORDER BY q.year, q.number, q.id`,
		modelID,
	)
	if err != nil {
		return nil, fmt.Errorf("list enem questions missing embeddings: %w", err)
	}
	defer rows.Close()

	var out []pendingQuestion
	for rows.Next() {
		var version string
		q, err := scanQuestion(rows, &version)
		if err != nil {
			return nil, fmt.Errorf("scan enem question: %w", err)
		}
		out = append(out, pendingQuestion{Question: q, Version: version})
	}
	return out, rows.Err()
}

// upsertEmbedding stores vector only while the question still has the text it
// was computed from (same updated_at); it reports whether the row was written.
func (r *repository) upsertEmbedding(pending pendingQuestion, modelID string, vector []float32) (bool, error) {
	now := time.Now().UTC().Format(time.RFC3339Nano)
	result, err := r.db.Exec(
		`INSERT INTO enem_embeddings (question_id, model_id, vector, dims, updated_at)
		 SELECT ?, ?, ?, ?, ?
		 WHERE EXISTS (SELECT 1 FROM enem_questions WHERE id = ? AND updated_at = ?)
		 ON CONFLICT(question_id) DO UPDATE SET
		   model_id = excluded.model_id, vector = excluded.vector,
		   dims = excluded.dims, updated_at = excluded.updated_at`,
		pending.Question.ID, modelID, vec.Encode(vector), len(vector), now,
		pending.Question.ID, pending.Version,
	)
	if err != nil {
		return false, fmt.Errorf("upsert enem embedding: %w", err)
	}
	written, err := result.RowsAffected()
	if err != nil {
		return false, fmt.Errorf("upsert enem embedding: %w", err)
	}
	return written > 0, nil
}

type embeddedQuestion struct {
	Question Question
	Vector   []float32
}

// filterClause renders filter as extra AND conditions on the q alias.
func filterClause(filter Filter) (string, []any) {
	var clause string
	var args []any
	if len(filter.Years) > 0 {
		clause += ` AND q.year IN (` + placeholders(len(filter.Years)) + `)`
		for _, year := range filter.Years {
			args = append(args, year)
		}
	}
	if filter.Area != "" {
		clause += ` AND q.area = ?`
		args = append(args, string(filter.Area))
	}
	return clause, args
}

func (r *repository) listQuestions(filter Filter) ([]Question, error) {
	clause, args := filterClause(filter)
	rows, err := r.db.Query(`SELECT `+questionColumns+` FROM enem_questions q WHERE 1 = 1`+clause+` ORDER BY q.year, q.number, q.id`, args...)
	if err != nil {
		return nil, fmt.Errorf("list enem questions: %w", err)
	}
	defer rows.Close()

	var out []Question
	for rows.Next() {
		q, err := scanQuestion(rows)
		if err != nil {
			return nil, fmt.Errorf("scan enem question: %w", err)
		}
		out = append(out, q)
	}
	return out, rows.Err()
}

func (r *repository) embeddedQuestions(modelID string, filter Filter) ([]embeddedQuestion, error) {
	clause, filterArgs := filterClause(filter)
	query := `SELECT ` + questionColumns + `, e.vector
		 FROM enem_questions q
		 JOIN enem_embeddings e ON e.question_id = q.id
		 WHERE e.model_id = ?` + clause
	args := append([]any{modelID}, filterArgs...)
	rows, err := r.db.Query(query, args...)
	if err != nil {
		return nil, fmt.Errorf("list embedded enem questions: %w", err)
	}
	defer rows.Close()

	var out []embeddedQuestion
	for rows.Next() {
		var blob []byte
		q, err := scanQuestion(rows, &blob)
		if err != nil {
			return nil, fmt.Errorf("scan embedded enem question: %w", err)
		}
		out = append(out, embeddedQuestion{Question: q, Vector: vec.Decode(blob)})
	}
	return out, rows.Err()
}

// AreaCount is how many stored questions an edition has in one area.
type AreaCount struct {
	Year  int  `json:"year"`
	Area  Area `json:"area"`
	Count int  `json:"count"`
}

func (r *repository) countByYearArea() ([]AreaCount, error) {
	rows, err := r.db.Query(`SELECT year, area, COUNT(*) FROM enem_questions GROUP BY year, area ORDER BY year, area`)
	if err != nil {
		return nil, fmt.Errorf("count enem questions: %w", err)
	}
	defer rows.Close()

	var out []AreaCount
	for rows.Next() {
		var c AreaCount
		var area string
		if err := rows.Scan(&c.Year, &area, &c.Count); err != nil {
			return nil, fmt.Errorf("scan enem count: %w", err)
		}
		c.Area = Area(area)
		out = append(out, c)
	}
	return out, rows.Err()
}

func placeholders(n int) string {
	if n <= 0 {
		return ""
	}
	out := make([]byte, 0, n*2-1)
	for i := 0; i < n; i++ {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, '?')
	}
	return string(out)
}
