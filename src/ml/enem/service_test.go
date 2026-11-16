package enem

import (
	"context"
	"hash/fnv"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"database/sql"
	_ "embed"

	_ "modernc.org/sqlite"
)

//go:embed schema.sql
var schemaSQL string

// testDB opens a fresh SQLite database with the tables of schema.sql.
func testDB(t *testing.T) Database {
	t.Helper()
	db, err := sql.Open("sqlite", filepath.Join(t.TempDir(), "workspace.sqlite3")+"?_pragma=foreign_keys(1)")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if _, err := db.Exec(schemaSQL); err != nil {
		t.Fatal(err)
	}
	return func() (*sql.DB, error) { return db, nil }
}

// bagOfWordsEmbedder hashes lowercase words into a fixed vector so texts that
// share vocabulary are similar, which keeps retrieval tests meaningful offline.
type bagOfWordsEmbedder struct{ calls int }

func (e *bagOfWordsEmbedder) Embed(_ context.Context, _ string, texts []string) ([][]float32, error) {
	e.calls++
	out := make([][]float32, len(texts))
	for i, text := range texts {
		vector := make([]float32, 64)
		for _, word := range strings.Fields(strings.ToLower(text)) {
			h := fnv.New32a()
			_, _ = h.Write([]byte(strings.Trim(word, ".,?!():")))
			vector[h.Sum32()%64]++
		}
		out[i] = vector
	}
	return out, nil
}

func record(id, question, label string) string {
	return `{"id":"` + id + `","question":"` + question + `","alternatives":["a","b","c","d","e"],"label":"` + label + `"}`
}

func writeDataset(t *testing.T, dir, name string, lines ...string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func newService(t *testing.T) (*Service, *bagOfWordsEmbedder, Database) {
	t.Helper()
	db := testDB(t)
	embedder := &bagOfWordsEmbedder{}
	return NewService(db, embedder, nil), embedder, db
}

func TestImportDirStoresQuestionsWithYearFromFileName(t *testing.T) {
	service, _, _ := newService(t)
	dir := t.TempDir()
	writeDataset(t, dir, "2023.jsonl",
		record("questao_10", "fotossíntese nas plantas", "A"),
		record("questao_100", "célula e mitocôndria", "B"),
	)
	writeDataset(t, dir, "2024.jsonl", record("questao_140", "função quadrática", "C"))
	writeDataset(t, dir, "notes.txt", "ignored")

	result, err := service.ImportDir(dir)
	if err != nil {
		t.Fatalf("ImportDir() error = %v", err)
	}
	if result.Files != 2 || result.Questions != 3 {
		t.Fatalf("result = %+v, want 2 files and 3 questions", result)
	}
	counts, err := service.Counts()
	if err != nil {
		t.Fatalf("Counts() error = %v", err)
	}
	want := []AreaCount{{2023, AreaLinguagens, 1}, {2023, AreaNatureza, 1}, {2024, AreaMatematica, 1}}
	if len(counts) != len(want) {
		t.Fatalf("counts = %+v, want %+v", counts, want)
	}
	for i := range want {
		if counts[i] != want[i] {
			t.Fatalf("counts[%d] = %+v, want %+v", i, counts[i], want[i])
		}
	}
}

func TestReimportIsIdempotentAndOnlyReembedsChangedQuestions(t *testing.T) {
	service, embedder, _ := newService(t)
	dir := t.TempDir()
	path := writeDataset(t, dir, "2023.jsonl", record("questao_10", "texto original", "A"), record("questao_11", "outro texto", "B"))

	if _, err := service.ImportFiles([]string{path}); err != nil {
		t.Fatal(err)
	}
	if n, err := service.EmbedMissing(context.Background()); err != nil || n != 2 {
		t.Fatalf("EmbedMissing() = %d, %v; want 2", n, err)
	}
	if _, err := service.ImportFiles([]string{path}); err != nil {
		t.Fatal(err)
	}
	if n, err := service.EmbedMissing(context.Background()); err != nil || n != 0 {
		t.Fatalf("EmbedMissing() after identical reimport = %d, %v; want 0", n, err)
	}

	writeDataset(t, dir, "2023.jsonl", record("questao_10", "texto corrigido", "A"), record("questao_11", "outro texto", "B"))
	if _, err := service.ImportFiles([]string{path}); err != nil {
		t.Fatal(err)
	}
	if n, err := service.EmbedMissing(context.Background()); err != nil || n != 1 {
		t.Fatalf("EmbedMissing() after edit = %d, %v; want 1", n, err)
	}
	if embedder.calls != 2 {
		t.Fatalf("embedder calls = %d, want 2", embedder.calls)
	}
}

func TestRetrieveRanksBySimilarityAndHonorsFilters(t *testing.T) {
	service, _, _ := newService(t)
	dir := t.TempDir()
	writeDataset(t, dir, "2023.jsonl",
		record("questao_95", "fotossíntese clorofila luz plantas", "A"),
		record("questao_140", "equação do segundo grau raízes", "B"),
	)
	writeDataset(t, dir, "2024.jsonl", record("questao_96", "fotossíntese luz energia plantas", "C"))
	if _, err := service.ImportDir(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := service.EmbedMissing(context.Background()); err != nil {
		t.Fatal(err)
	}

	hits, err := service.Retrieve(context.Background(), "como as plantas fazem fotossíntese com luz", 2, Filter{})
	if err != nil {
		t.Fatalf("Retrieve() error = %v", err)
	}
	if len(hits) != 2 {
		t.Fatalf("len(hits) = %d, want 2", len(hits))
	}
	for _, hit := range hits {
		if hit.Question.Area != AreaNatureza {
			t.Fatalf("hit %s area = %s, want natureza", hit.Question.ID, hit.Question.Area)
		}
	}
	if hits[0].Score < hits[1].Score {
		t.Fatalf("hits not sorted by score: %+v", hits)
	}

	hits, err = service.Retrieve(context.Background(), "fotossíntese", 8, Filter{Years: []int{2022, 2023}})
	if err != nil {
		t.Fatal(err)
	}
	for _, hit := range hits {
		if hit.Question.Year == 2024 {
			t.Fatalf("year filter leaked a 2024 question: %+v", hit)
		}
	}

	hits, err = service.Retrieve(context.Background(), "fotossíntese", 8, Filter{Area: AreaMatematica})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].Question.ID != "2023-questao_140" {
		t.Fatalf("area filter hits = %+v, want only the matemática question", hits)
	}
}

func TestRetrieveEmptyQueryReturnsNoHits(t *testing.T) {
	service, embedder, _ := newService(t)
	hits, err := service.Retrieve(context.Background(), "   ", 8, Filter{})
	if err != nil || len(hits) != 0 || embedder.calls != 0 {
		t.Fatalf("Retrieve(blank) = %v, %v, calls=%d; want empty without embedding", hits, err, embedder.calls)
	}
}

func TestImportRejectsSymlinkedDatasetFile(t *testing.T) {
	service, _, _ := newService(t)
	dir := t.TempDir()
	target := writeDataset(t, dir, "real.jsonl", record("questao_1", "x", "A"))
	link := filepath.Join(dir, "2023.jsonl")
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := service.ImportFiles([]string{link}); err == nil {
		t.Fatal("ImportFiles(symlink) error = nil, want rejection")
	}
}

func TestListAppliesFilterInExamOrder(t *testing.T) {
	service, _, _ := newService(t)
	dir := t.TempDir()
	writeDataset(t, dir, "2023.jsonl", record("questao_140", "b", "A"), record("questao_10", "a", "A"))
	writeDataset(t, dir, "2024.jsonl", record("questao_11", "c", "A"))
	if _, err := service.ImportDir(dir); err != nil {
		t.Fatal(err)
	}
	got, err := service.List(Filter{Years: []int{2023}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Number != 10 || got[1].Number != 140 {
		t.Fatalf("List(2023) = %+v", got)
	}
}

// reimportingEmbedder re-imports corrected text while the first embed call is
// in flight, like a second import overlapping a running EmbedMissing.
type reimportingEmbedder struct {
	bagOfWordsEmbedder
	during func()
}

func (e *reimportingEmbedder) Embed(ctx context.Context, model string, texts []string) ([][]float32, error) {
	if e.during != nil {
		during := e.during
		e.during = nil
		during()
	}
	return e.bagOfWordsEmbedder.Embed(ctx, model, texts)
}

func TestEmbedMissingDropsVectorsForTextChangedMidEmbed(t *testing.T) {
	embedder := &reimportingEmbedder{}
	service := NewService(testDB(t), embedder, nil)
	dir := t.TempDir()
	path := writeDataset(t, dir, "2023.jsonl", record("questao_10", "texto original", "A"))
	if _, err := service.ImportFiles([]string{path}); err != nil {
		t.Fatal(err)
	}
	embedder.during = func() {
		writeDataset(t, dir, "2023.jsonl", record("questao_10", "texto corrigido", "A"))
		if _, err := service.ImportFiles([]string{path}); err != nil {
			t.Fatal(err)
		}
	}

	if n, err := service.EmbedMissing(context.Background()); err != nil || n != 0 {
		t.Fatalf("EmbedMissing() during reimport = %d, %v; want 0 (stale vector dropped)", n, err)
	}
	if n, err := service.EmbedMissing(context.Background()); err != nil || n != 1 {
		t.Fatalf("EmbedMissing() after reimport = %d, %v; want 1", n, err)
	}
}

func TestImportQuestionsStoresParsedQuestionsForRetrieval(t *testing.T) {
	service, _, _ := newService(t)
	questions := []Question{
		{ID: "2023-100", Year: 2023, Number: 100, Area: AreaNatureza, Stem: "fotossíntese nas plantas", Alternatives: []string{"a", "b", "c", "d", "e"}, AnswerKey: "A"},
		{ID: "2024-140", Year: 2024, Number: 140, Area: AreaMatematica, Stem: "função quadrática", Alternatives: []string{"a", "b", "c", "d", "e"}, AnswerKey: "C"},
	}
	stored, err := service.ImportQuestions(questions)
	if err != nil || stored != 2 {
		t.Fatalf("ImportQuestions() = %d, %v", stored, err)
	}
	if _, err := service.EmbedMissing(context.Background()); err != nil {
		t.Fatal(err)
	}
	hits, err := service.Retrieve(context.Background(), "fotossíntese", 1, Filter{Years: []int{2023}})
	if err != nil || len(hits) != 1 || hits[0].Question.ID != "2023-100" {
		t.Fatalf("Retrieve() = %+v, %v", hits, err)
	}
}
