package enem

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/Logbook-Team/Logbook-ML/src/ml/vec"
)

const (
	DefaultRetrieveLimit = 8
	MaxRetrieveLimit     = 50
	embedBatchSize       = 32
)

// Embedder turns texts into vectors for a validated model id.
type Embedder interface {
	Embed(ctx context.Context, modelID string, texts []string) ([][]float32, error)
}

// Database returns the SQLite database of the open workspace, or nil when no
// workspace is open. The tables are the ones in schema.sql (in the app they
// come from the Logbook migrations).
type Database func() (*sql.DB, error)

// Filter narrows retrieval to editions and/or one area. Zero means no filter.
type Filter struct {
	Years []int
	Area  Area
}

// Hit is one retrieved ENEM question with its cosine similarity.
type Hit struct {
	Question Question `json:"question"`
	Score    float64  `json:"score"`
}

// ImportResult summarizes an import across dataset files.
type ImportResult struct {
	Files     int        `json:"files"`
	Questions int        `json:"questions"`
	Stats     ParseStats `json:"stats"`
}

type Service struct {
	database Database
	embedder Embedder
	logger   *slog.Logger
}

func NewService(database Database, embedder Embedder, logger *slog.Logger) *Service {
	return &Service{database: database, embedder: embedder, logger: logger}
}

// ImportFiles parses maritaca-ai/enem JSONL files and stores their text-only
// questions. A file named after its edition (for example 2023.jsonl) supplies
// the year for records that omit it.
func (s *Service) ImportFiles(paths []string) (ImportResult, error) {
	repo, err := s.repository()
	if err != nil {
		return ImportResult{}, err
	}
	var result ImportResult
	for _, path := range paths {
		questions, stats, err := parseFile(path)
		if err != nil {
			return result, err
		}
		if err := repo.upsertQuestions(questions); err != nil {
			return result, err
		}
		result.Files++
		result.Questions += len(questions)
		result.Stats = addStats(result.Stats, stats)
	}
	s.log("enem import finished", "files", result.Files, "questions", result.Questions)
	return result, nil
}

// ImportQuestions stores already parsed questions, such as those inside the
// downloaded ENEM model, and returns how many were stored.
func (s *Service) ImportQuestions(questions []Question) (int, error) {
	repo, err := s.repository()
	if err != nil {
		return 0, err
	}
	if err := repo.upsertQuestions(questions); err != nil {
		return 0, err
	}
	s.log("enem questions stored", "questions", len(questions))
	return len(questions), nil
}

// ImportDir imports every *.jsonl file directly inside dir.
func (s *Service) ImportDir(dir string) (ImportResult, error) {
	paths, err := datasetFiles(dir)
	if err != nil {
		return ImportResult{}, err
	}
	return s.ImportFiles(paths)
}

// ParseDir parses every *.jsonl file directly inside dir without storing
// anything, for packing the questions into the ENEM model.
func ParseDir(dir string) ([]Question, ParseStats, error) {
	paths, err := datasetFiles(dir)
	if err != nil {
		return nil, ParseStats{}, err
	}
	var all []Question
	var stats ParseStats
	for _, path := range paths {
		questions, fileStats, err := parseFile(path)
		if err != nil {
			return nil, stats, err
		}
		all = append(all, questions...)
		stats = addStats(stats, fileStats)
	}
	return all, stats, nil
}

func datasetFiles(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read dataset dir: %w", err)
	}
	var paths []string
	for _, entry := range entries {
		if entry.Type().IsRegular() && strings.EqualFold(filepath.Ext(entry.Name()), ".jsonl") {
			paths = append(paths, filepath.Join(dir, entry.Name()))
		}
	}
	if len(paths) == 0 {
		return nil, fmt.Errorf("no .jsonl files in %s", dir)
	}
	sort.Strings(paths)
	return paths, nil
}

// EmbedMissing embeds every stored question that has no vector for the
// configured embedding model and returns how many were embedded.
func (s *Service) EmbedMissing(ctx context.Context) (int, error) {
	if s.embedder == nil {
		return 0, fmt.Errorf("embedder not configured")
	}
	repo, err := s.repository()
	if err != nil {
		return 0, err
	}
	pending, err := repo.questionsMissingEmbedding(vec.EmbedModel)
	if err != nil {
		return 0, err
	}
	embedded := 0
	for start := 0; start < len(pending); start += embedBatchSize {
		if err := ctx.Err(); err != nil {
			return embedded, err
		}
		batch := pending[start:min(start+embedBatchSize, len(pending))]
		texts := make([]string, len(batch))
		for i, pending := range batch {
			texts[i] = pending.Question.EmbeddingText()
		}
		vectors, err := s.embedder.Embed(ctx, vec.EmbedModel, texts)
		if err != nil {
			return embedded, fmt.Errorf("embed enem questions: %w", err)
		}
		if len(vectors) != len(batch) {
			return embedded, fmt.Errorf("embedder returned %d vectors, want %d", len(vectors), len(batch))
		}
		for i, pending := range batch {
			written, err := repo.upsertEmbedding(pending, vec.EmbedModel, vectors[i])
			if err != nil {
				return embedded, err
			}
			if written {
				embedded++
			}
		}
	}
	s.log("enem embed finished", "embedded", embedded)
	return embedded, nil
}

// Retrieve returns the ENEM questions most similar to query, best first.
func (s *Service) Retrieve(ctx context.Context, query string, limit int, filter Filter) ([]Hit, error) {
	return s.retrieve(ctx, query, clampLimit(limit), filter)
}

// RetrieveRanking shares production scoring, without the UI result cap.
func (s *Service) RetrieveRanking(ctx context.Context, query string, filter Filter) ([]Hit, error) {
	return s.retrieve(ctx, query, 0, filter)
}

func (s *Service) retrieve(ctx context.Context, query string, limit int, filter Filter) ([]Hit, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return []Hit{}, nil
	}
	if s.embedder == nil {
		return nil, fmt.Errorf("embedder not configured")
	}
	repo, err := s.repository()
	if err != nil {
		return nil, err
	}
	vectors, err := s.embedder.Embed(ctx, vec.EmbedModel, []string{query})
	if err != nil {
		return nil, fmt.Errorf("embed query: %w", err)
	}
	if len(vectors) == 0 {
		return nil, fmt.Errorf("embed query: empty result")
	}
	candidates, err := repo.embeddedQuestions(vec.EmbedModel, filter)
	if err != nil {
		return nil, err
	}
	return rank(vectors[0], candidates, limit), nil
}

// List returns stored questions matching filter, ordered by edition and number.
func (s *Service) List(filter Filter) ([]Question, error) {
	repo, err := s.repository()
	if err != nil {
		return nil, err
	}
	return repo.listQuestions(filter)
}

// Counts returns stored questions per edition and area.
func (s *Service) Counts() ([]AreaCount, error) {
	repo, err := s.repository()
	if err != nil {
		return nil, err
	}
	return repo.countByYearArea()
}

func rank(queryVector []float32, candidates []embeddedQuestion, limit int) []Hit {
	hits := make([]Hit, 0, len(candidates))
	for _, candidate := range candidates {
		hits = append(hits, Hit{Question: candidate.Question, Score: vec.Cosine(queryVector, candidate.Vector)})
	}
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].Score == hits[j].Score {
			return hits[i].Question.ID < hits[j].Question.ID
		}
		return hits[i].Score > hits[j].Score
	})
	if limit > 0 && len(hits) > limit {
		hits = hits[:limit]
	}
	return hits
}

func clampLimit(limit int) int {
	if limit <= 0 {
		return DefaultRetrieveLimit
	}
	return min(limit, MaxRetrieveLimit)
}

func parseFile(path string) ([]Question, ParseStats, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, ParseStats{}, fmt.Errorf("stat dataset file: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, ParseStats{}, fmt.Errorf("dataset file %s: %w", filepath.Base(path), fs.ErrInvalid)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, ParseStats{}, fmt.Errorf("open dataset file: %w", err)
	}
	defer file.Close()

	questions, stats, err := ParseJSONL(file, yearFromFileName(path))
	if err != nil {
		if errors.Is(err, ErrNoQuestions) {
			return nil, stats, fmt.Errorf("%s: %w", filepath.Base(path), err)
		}
		return nil, stats, fmt.Errorf("parse %s: %w", filepath.Base(path), err)
	}
	return questions, stats, nil
}

func yearFromFileName(path string) int {
	match := trailingNumber.FindStringSubmatch(strings.TrimSuffix(filepath.Base(path), filepath.Ext(path)))
	if match == nil {
		return 0
	}
	year, err := strconv.Atoi(match[1])
	if err != nil || year < 1998 || year > 2100 {
		return 0
	}
	return year
}

func addStats(a, b ParseStats) ParseStats {
	return ParseStats{
		Read:         a.Read + b.Read,
		Kept:         a.Kept + b.Kept,
		SkippedImage: a.SkippedImage + b.SkippedImage,
		Invalid:      a.Invalid + b.Invalid,
	}
}

func (s *Service) repository() (*repository, error) {
	db, err := s.database()
	if err != nil {
		return nil, err
	}
	if db == nil {
		return nil, fmt.Errorf("workspace not open")
	}
	return newRepository(db), nil
}

func (s *Service) log(msg string, args ...any) {
	if s.logger != nil {
		s.logger.Info(msg, args...)
	}
}
