package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

type scriptedCompleter struct {
	instructions []string
}

func (c *scriptedCompleter) Complete(_ context.Context, _, instructions, _ string) (string, error) {
	c.instructions = append(c.instructions, instructions)
	if instructions == derived.Instructions() {
		return `[{"pergunta":"Qual organela produz ATP?","alternativas":["Ribossomo", "Mitocôndria", "Lisossomo", "Núcleo", "Vacúolo"],"correta":"B"},{"pergunta":"Onde ocorre a fotossíntese?","alternativas":["Mitocôndria", "Núcleo", "Ribossomo", "Cloroplasto", "Vacúolo"],"correta":"D"},{"pergunta":"Qual gás a planta libera?","alternativas":["Oxigênio", "Metano", "Nitrogênio", "Hidrogênio", "Hélio"],"correta":"A"}]`, nil
	}
	return "O que a questão pede?", nil
}

func useCompleter(t *testing.T, completer derived.Completer) {
	t.Helper()
	previous := newCompleter
	newCompleter = func() derived.Completer { return completer }
	t.Cleanup(func() { newCompleter = previous })
}

func testQuestion(id string, area enem.Area) enem.Question {
	return enem.Question{ID: id, Year: 2023, Area: area, Stem: "Enunciado " + id, Alternatives: []string{"a", "b", "c", "d", "e"}, AnswerKey: "C"}
}

func writeBaseFile(t *testing.T, path string, questions ...enem.Question) {
	t.Helper()
	bases := make([]derived.BaseQuestion, 0, len(questions))
	for _, q := range questions {
		bases = append(bases, derived.BaseQuestion{Split: derived.SplitDev, Question: q})
	}
	if err := writeJSONL(path, bases); err != nil {
		t.Fatal(err)
	}
}

func TestBenchReportsMachineDeriveAndTutorLatency(t *testing.T) {
	completer := &scriptedCompleter{}
	useCompleter(t, completer)
	dir := t.TempDir()
	base := filepath.Join(dir, "base.jsonl")
	writeBaseFile(t, base, testQuestion("q1", enem.AreaNatureza), testQuestion("q2", enem.AreaHumanas), testQuestion("q3", enem.AreaMatematica))
	out := filepath.Join(dir, "bench.json")

	var stdout bytes.Buffer
	if err := run([]string{"bench", "-base", base, "-n", "2", "-out", out}, &stdout); err != nil {
		t.Fatalf("bench error = %v", err)
	}

	raw, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	var report benchReport
	if err := json.Unmarshal(raw, &report); err != nil {
		t.Fatal(err)
	}
	if report.Model != "qwen3:1.7b" || report.Machine.CPUs <= 0 || report.Machine.OS == "" || report.Machine.Arch == "" {
		t.Fatalf("machine/model = %+v", report)
	}
	if report.Derive.Generations != 2 || report.Derive.FormatValid != 2 || !report.Derive.MeetsLatency {
		t.Fatalf("derive = %+v", report.Derive)
	}
	if report.Tutor.Replies != 2 || !report.Tutor.MeetsLatency || report.Tutor.TargetSeconds != 10 {
		t.Fatalf("tutor = %+v", report.Tutor)
	}
	if len(completer.instructions) != 4 || !strings.Contains(completer.instructions[1], "Socratic") {
		t.Fatalf("instructions = %q", completer.instructions)
	}
	if !strings.Contains(stdout.String(), "derive") || !strings.Contains(stdout.String(), "tutor") {
		t.Fatalf("stdout = %q", stdout.String())
	}
}

func TestPlanBPackWritesStratifiedImportableNotes(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "base.jsonl")
	var questions []enem.Question
	var generations []derived.Generation
	pairs := []derived.Pair{{Question: "Pergunta 1?", Answer: "Resposta 1"}, {Question: "Pergunta 2?", Answer: "Resposta 2"}, {Question: "Pergunta 3?", Answer: "Resposta 3"}}
	for _, area := range enem.Areas {
		for i := 0; i < 2; i++ {
			q := testQuestion(fmt.Sprintf("2023/%s_%d", area, i), area)
			questions = append(questions, q)
			generations = append(generations, derived.Generation{BaseID: q.ID, Area: string(area), Model: "qwen3:1.7b", Pairs: pairs, FormatValid: true, Diverse: true, Synthetic: true})
		}
	}
	invalid := testQuestion("2023/bad", enem.AreaNatureza)
	questions = append(questions, invalid)
	generations = append(generations,
		derived.Generation{BaseID: invalid.ID, Model: "qwen3:1.7b", FormatValid: false},
		derived.Generation{BaseID: questions[0].ID, Model: "qwen3:4b", Pairs: pairs, FormatValid: true, Diverse: true},
	)
	writeBaseFile(t, base, questions...)
	in := filepath.Join(dir, "derived.jsonl")
	if err := writeJSONL(in, generations); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "pack")

	if err := run([]string{"planb-pack", "-base", base, "-in", in, "-n", "4", "-out", out}, &bytes.Buffer{}); err != nil {
		t.Fatalf("planb-pack error = %v", err)
	}

	files, err := filepath.Glob(filepath.Join(out, "*.md"))
	if err != nil || len(files) != 4 {
		t.Fatalf("pack files = %v, %v", files, err)
	}
	areas := map[string]bool{}
	for _, file := range files {
		body, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		text := string(body)
		if strings.Contains(text, "2023/bad") || !strings.Contains(text, "Gabarito: C) c") || !strings.Contains(text, "Q: Pergunta 1?\nA: Resposta 1") || !strings.Contains(text, "qwen3:1.7b") {
			t.Fatalf("note %s = %q", filepath.Base(file), text)
		}
		areas[strings.SplitN(filepath.Base(file), "-", 2)[0]] = true
	}
	if len(areas) != len(enem.Areas) {
		t.Fatalf("pack areas = %v, want all %d areas", areas, len(enem.Areas))
	}

	if err := run([]string{"planb-pack", "-base", base, "-in", in, "-n", "20", "-out", filepath.Join(dir, "short")}, &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "8 eligible") {
		t.Fatalf("planb-pack short error = %v", err)
	}
}
