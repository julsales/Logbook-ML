package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/labeling"
	"github.com/Logbook-Team/logbook-ml/src/ml/validity"
)

type lengthEmbedder struct{ calls int }

func (e *lengthEmbedder) Embed(_ context.Context, _ string, texts []string) ([][]float32, error) {
	e.calls++
	out := make([][]float32, len(texts))
	for i, text := range texts {
		out[i] = []float32{float32(len(text)), 1}
	}
	return out, nil
}

func TestBuildExamplesEmbedsEachBaseOnceAndInvertsLabel(t *testing.T) {
	base := enem.Question{ID: "b1", Stem: "Enunciado", Alternatives: []string{"x", "certa", "y", "z", "w"}, AnswerKey: "B"}
	labelled := []labeling.Labelled{
		{Item: labeling.Item{ItemID: "i1", BaseID: "b1", Split: "dev", Question: "Q?", Answer: "certa"}, Valid: true},
		{Item: labeling.Item{ItemID: "i2", BaseID: "b1", Split: "test", Question: "Q?", Answer: "x"}, Valid: false},
	}
	client := &lengthEmbedder{}
	examples, err := buildExamples(context.Background(), client, labelled, []derived.BaseQuestion{{Question: base}})
	if err != nil {
		t.Fatal(err)
	}
	if len(examples) != 2 || examples[0].Invalid || !examples[1].Invalid || len(examples[0].Features) != len(validity.FeatureNames) {
		t.Fatalf("examples = %+v", examples)
	}
	if client.calls != 1 {
		t.Fatalf("embed calls = %d, want 1 (both items share one base)", client.calls)
	}
	if _, err := buildExamples(context.Background(), client, labelled, nil); err == nil {
		t.Fatal("unknown base error = nil")
	}
}

func TestClassifyTrainWritesReportAndModel(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(5, 6))
	var examples []validity.Example
	for i := 0; i < 200; i++ {
		invalid := rng.Float64() < 0.4
		features := make([]float64, len(validity.FeatureNames))
		features[1] = 0.8 + 0.05*rng.NormFloat64()
		if invalid {
			features[1] = 0.3 + 0.05*rng.NormFloat64()
		}
		split := "dev"
		if i%4 == 0 {
			split = "test"
		}
		examples = append(examples, validity.Example{ItemID: fmt.Sprint(i), BaseID: fmt.Sprint(i / 3), Split: split, Features: features, Invalid: invalid})
	}
	features := filepath.Join(dir, "features.jsonl")
	if err := writeJSONL(features, examples); err != nil {
		t.Fatal(err)
	}
	model, report := filepath.Join(dir, "model.json"), filepath.Join(dir, "report.json")
	var out bytes.Buffer
	if err := run([]string{"classify-train", "-features", features, "-model", model, "-report", report}, &out); err != nil {
		t.Fatalf("classify-train: %v", err)
	}
	for _, want := range []string{"majority", "similarity_rule", "logistic_regression", "knn", "decision_tree", "selected by CV"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("output missing %q:\n%s", want, out.String())
		}
	}
	data, err := os.ReadFile(model)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := validity.LoadClassifier(data); err != nil {
		t.Fatalf("exported model does not load: %v", err)
	}
}

func TestClassifyTrainRejectsTooManyFoldsWithoutWritingArtifacts(t *testing.T) {
	dir := t.TempDir()
	examples := []validity.Example{
		{ItemID: "dev-1", BaseID: "only-base", Split: "dev", Features: make([]float64, len(validity.FeatureNames)), Invalid: true},
		{ItemID: "dev-2", BaseID: "only-base", Split: "dev", Features: make([]float64, len(validity.FeatureNames)), Invalid: false},
		{ItemID: "test", BaseID: "test-base", Split: "test", Features: make([]float64, len(validity.FeatureNames)), Invalid: false},
	}
	features := filepath.Join(dir, "features.jsonl")
	if err := writeJSONL(features, examples); err != nil {
		t.Fatal(err)
	}
	model, report := filepath.Join(dir, "model.json"), filepath.Join(dir, "report.json")
	err := run([]string{"classify-train", "-features", features, "-model", model, "-report", report}, io.Discard)
	if err == nil {
		t.Fatal("classify-train with five folds on one group error = nil")
	}
	for _, path := range []string{model, report} {
		if _, statErr := os.Stat(path); !os.IsNotExist(statErr) {
			t.Fatalf("invalid run wrote %s: %v", path, statErr)
		}
	}
}
