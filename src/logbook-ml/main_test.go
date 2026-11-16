package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunRejectsUnknownAndMissingCommands(t *testing.T) {
	if err := run(nil, &bytes.Buffer{}); !errors.Is(err, errUsage) {
		t.Fatalf("run(nil) error = %v, want usage", err)
	}
	if err := run([]string{"nope"}, &bytes.Buffer{}); !errors.Is(err, errUsage) {
		t.Fatalf("run(nope) error = %v, want usage", err)
	}
}

func TestENEMImportStoresQuestionsInExperimentWorkspace(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "data")
	if err := os.MkdirAll(data, 0o700); err != nil {
		t.Fatal(err)
	}
	line := `{"id":"questao_140","question":"Quanto é 2+2?","alternatives":["1","2","3","4","5"],"label":"D"}`
	if err := os.WriteFile(filepath.Join(data, "2024.jsonl"), []byte(line), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	err := run([]string{"enem-import", "-workspace", filepath.Join(dir, "ws", "w.sqlite3"), "-dir", data, "-skip-embed"}, &out)
	if err != nil {
		t.Fatalf("enem-import error = %v", err)
	}
	if !strings.Contains(out.String(), "2024 matematica  1") || !strings.Contains(out.String(), "stored: 1 questions") {
		t.Fatalf("output = %q", out.String())
	}
}

func TestParseFilter(t *testing.T) {
	filter, err := parseFilter("2022, 2023", "Matemática")
	if err != nil || len(filter.Years) != 2 || filter.Area != "matematica" {
		t.Fatalf("parseFilter = %+v, %v", filter, err)
	}
	if _, err := parseFilter("", "artes"); err == nil {
		t.Fatal("parseFilter(artes) error = nil")
	}
}

func TestDeriveSampleRejectsOverlappingEditions(t *testing.T) {
	dir := t.TempDir()
	err := run([]string{"derive-sample", "-workspace", filepath.Join(dir, "w.sqlite3"), "-dev-years", "2023,2024", "-test-years", "2024"}, &bytes.Buffer{})
	if err == nil || !strings.Contains(err.Error(), "overlap") {
		t.Fatalf("derive-sample overlap error = %v", err)
	}
}

func TestDeriveReportPrintsPerModelTable(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "derived.jsonl")
	lines := `{"baseId":"a","model":"qwen3:4b","formatValid":true,"diverse":true,"seconds":12,"synthetic":true}
{"baseId":"b","model":"qwen3:4b","formatValid":false,"seconds":20,"synthetic":true}
`
	if err := os.WriteFile(in, []byte(lines), 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := run([]string{"derive-report", "-in", in}, &out); err != nil {
		t.Fatalf("derive-report error = %v", err)
	}
	if !strings.Contains(out.String(), "qwen3:4b") || !strings.Contains(out.String(), "50.0%✗") || !strings.Contains(out.String(), "synthetic") {
		t.Fatalf("output = %q", out.String())
	}
}

func TestDeriveGenerateRejectsUnknownModel(t *testing.T) {
	if err := run([]string{"derive-generate", "-models", "evil://x"}, &bytes.Buffer{}); err == nil {
		t.Fatal("derive-generate(bad model) error = nil")
	}
}

func TestDeriveSampleRejectsNegativeCounts(t *testing.T) {
	for _, flag := range []string{"-dev", "-test"} {
		dir := t.TempDir()
		err := run([]string{"derive-sample", "-workspace", filepath.Join(dir, "w.sqlite3"), flag, "-1"}, &bytes.Buffer{})
		if err == nil || !strings.Contains(err.Error(), "negative") {
			t.Fatalf("derive-sample %s -1 error = %v", flag, err)
		}
	}
}

func TestDeriveSampleFailsWithoutReplacingWhenASplitIsShort(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "data")
	if err := os.MkdirAll(data, 0o700); err != nil {
		t.Fatal(err)
	}
	line := `{"id":"questao_140","question":"Quanto é 2+2?","alternatives":["1","2","3","4","5"],"label":"D"}`
	if err := os.WriteFile(filepath.Join(data, "2023.jsonl"), []byte(line), 0o600); err != nil {
		t.Fatal(err)
	}
	ws := filepath.Join(dir, "ws", "w.sqlite3")
	if err := run([]string{"enem-import", "-workspace", ws, "-dir", data, "-skip-embed"}, &bytes.Buffer{}); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "base.jsonl")
	if err := os.WriteFile(out, []byte("previous complete sample\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	err := run([]string{"derive-sample", "-workspace", ws, "-out", out, "-dev", "1", "-test", "1"}, &bytes.Buffer{})
	if err == nil || !strings.Contains(err.Error(), "test") {
		t.Fatalf("derive-sample with no 2024 questions error = %v", err)
	}
	if got, _ := os.ReadFile(out); string(got) != "previous complete sample\n" {
		t.Fatalf("existing sample replaced: %q", got)
	}
}

func TestParseModelsDropsRepeats(t *testing.T) {
	got, err := parseModels("qwen3:4b, qwen3:4b,qwen3:1.7b")
	if err != nil || strings.Join(got, ",") != "qwen3:4b,qwen3:1.7b" {
		t.Fatalf("parseModels = %v, %v", got, err)
	}
}

func TestTrimUnfinishedTailKeepsCompleteRecords(t *testing.T) {
	path := filepath.Join(t.TempDir(), "derived.jsonl")
	if err := os.WriteFile(path, []byte("{\"model\":\"a\"}\n{\"model\":\"b\""), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := trimUnfinishedTail(path); err != nil {
		t.Fatal(err)
	}
	got, err := readJSONL[struct{ Model string }](path, true)
	if err != nil || len(got) != 1 || got[0].Model != "a" {
		t.Fatalf("after trim = %+v, %v", got, err)
	}
	if err := trimUnfinishedTail(filepath.Join(t.TempDir(), "missing.jsonl")); err != nil {
		t.Fatalf("trim(missing) = %v", err)
	}
}

func TestReadJSONLStillRejectsMalformedMiddleRecords(t *testing.T) {
	path := filepath.Join(t.TempDir(), "derived.jsonl")
	if err := os.WriteFile(path, []byte("{\"model\":\"a\"\n{\"model\":\"b\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := trimUnfinishedTail(path); err != nil {
		t.Fatal(err)
	}
	if _, err := readJSONL[struct{ Model string }](path, true); err == nil {
		t.Fatal("readJSONL(malformed middle) error = nil")
	}
}

func TestRetrieveDefaultsToDevelopmentEditions(t *testing.T) {
	filter, err := parseFilter(defaultDevYears, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, year := range filter.Years {
		if year == 2024 {
			t.Fatalf("default retrieval years %v include the 2024 test edition", filter.Years)
		}
	}
	want := map[int]bool{2009: true, 2017: true, 2022: true, 2023: true, 2025: true}
	got := map[int]bool{}
	for _, year := range filter.Years {
		got[year] = true
	}
	for year := range want {
		if !got[year] {
			t.Fatalf("default retrieval years = %v, want the development editions including %d", filter.Years, year)
		}
	}
}

func TestTrimUnfinishedTailKeepsCompleteFinalRecord(t *testing.T) {
	path := filepath.Join(t.TempDir(), "derived.jsonl")
	if err := os.WriteFile(path, []byte("{\"model\":\"a\"}\n{\"model\":\"b\"}"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := trimUnfinishedTail(path); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil || string(got) != "{\"model\":\"a\"}\n{\"model\":\"b\"}\n" {
		t.Fatalf("after trim = %q, %v", got, err)
	}
}
