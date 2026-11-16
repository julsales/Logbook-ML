package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/enemmodel"
	"github.com/Logbook-Team/logbook-ml/src/ml/validity"
)

// keyTree rejects (P(invalid)=0.9) when feature 1 is below 0.5.
func keyTree() validity.Classifier {
	return validity.Classifier{
		Family: "decision_tree", Params: "depth=1", Threshold: 0.5, FeatureNames: validity.FeatureNames,
		Tree: &validity.Tree{Root: &validity.TreeNode{Feature: 1, Threshold: 0.5, Left: &validity.TreeNode{Proba: 0.9}, Right: &validity.TreeNode{Proba: 0.1}}},
	}
}

func features(answerVsKey float64) []float64 {
	f := make([]float64, len(validity.FeatureNames))
	f[1] = answerVsKey
	return f
}

func TestENEMEvalComparesServingWithAndWithoutTheModel(t *testing.T) {
	examples := []validity.Example{
		{Split: "test", Features: features(0.9), Invalid: false}, // approved, valid
		{Split: "test", Features: features(0.9), Invalid: true},  // approved, invalid (miss)
		{Split: "test", Features: features(0.1), Invalid: true},  // rejected, invalid
		{Split: "test", Features: features(0.1), Invalid: false}, // rejected, valid (lost)
		{Split: "dev", Features: features(0.1), Invalid: true},   // other split, ignored
	}
	r := evaluateENEMModel(keyTree(), examples, "test")
	if r.Questions != 4 || r.Invalid != 2 {
		t.Fatalf("report = %+v", r)
	}
	if r.Without.Served != 4 || r.Without.InvalidRate != 0.5 {
		t.Fatalf("without = %+v, want every question served", r.Without)
	}
	if r.With.Served != 2 || r.With.InvalidServed != 1 || r.With.InvalidRate != 0.5 {
		t.Fatalf("with = %+v", r.With)
	}
	if r.ValidKept != 0.5 || r.InvalidBlocked != 0.5 || r.Real {
		t.Fatalf("kept %v blocked %v real %v", r.ValidKept, r.InvalidBlocked, r.Real)
	}
}

func TestENEMModelPackThenEval(t *testing.T) {
	dir := t.TempDir()
	enemDir := filepath.Join(dir, "enem")
	if err := os.MkdirAll(enemDir, 0o700); err != nil {
		t.Fatal(err)
	}
	line := `{"id":"questao_100","question":"Qual processo libera O2?","alternatives":["Fotossíntese","Respiração","Fermentação","Digestão","Osmose"],"label":"A"}`
	if err := os.WriteFile(filepath.Join(enemDir, "2023.jsonl"), []byte(line+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	classifierPath := filepath.Join(dir, "validity-model.json")
	raw, _ := json.Marshal(keyTree())
	if err := os.WriteFile(classifierPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(dir, enemmodel.FileName)
	var out strings.Builder
	if err := run([]string{"enem-model-pack", "-dir", enemDir, "-classifier", classifierPath, "-out", modelPath}, &out); err != nil {
		t.Fatalf("enem-model-pack error = %v", err)
	}
	if !strings.Contains(out.String(), "sha256 ") || !strings.Contains(out.String(), "1 questions") {
		t.Fatalf("output = %q", out.String())
	}
	f, err := os.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	bundle, err := enemmodel.Decode(f)
	f.Close()
	if err != nil || len(bundle.Questions) != 1 || bundle.Classifier.ID() != "decision_tree depth=1" {
		t.Fatalf("packed model = %+v, %v", bundle, err)
	}

	featuresPath := filepath.Join(dir, "features.jsonl")
	if err := writeJSONL(featuresPath, []validity.Example{{Split: "test", Features: features(0.1), Invalid: true}}); err != nil {
		t.Fatal(err)
	}
	report := filepath.Join(dir, "enem-eval.json")
	if err := run([]string{"enem-eval", "-features", featuresPath, "-model", modelPath, "-out", report}, io.Discard); err != nil {
		t.Fatalf("enem-eval error = %v", err)
	}
	if _, err := os.Stat(report); err != nil {
		t.Fatalf("report not written: %v", err)
	}
}

func TestENEMModelPackNeedsATrainedClassifier(t *testing.T) {
	dir := t.TempDir()
	err := run([]string{"enem-model-pack", "-dir", dir, "-classifier", filepath.Join(dir, "missing.json"), "-out", filepath.Join(dir, "m.gz")}, io.Discard)
	if err == nil {
		t.Fatal("enem-model-pack without a classifier error = nil")
	}
}
