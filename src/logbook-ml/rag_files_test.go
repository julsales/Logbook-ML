package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/rageval"
)

func TestCommittedQueryCandidatesAreCompleteButNeverPrejudged(t *testing.T) {
	for _, tt := range []struct {
		name  string
		count int
	}{{"enem", 40}, {"chat", 20}} {
		rows, err := readEvalJSONL[rageval.Case](filepath.Join("..", "..", "docs", "rag", tt.name+"-queries.template.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != tt.count {
			t.Fatalf("%s candidates=%d", tt.name, len(rows))
		}
		ids, queries := map[string]bool{}, map[string]bool{}
		for _, row := range rows {
			if row.ID == "" || row.Query == "" || ids[row.ID] || queries[row.Query] || row.Reviewed || len(row.Relevant) > 0 || row.JudgedBy != "" || row.DataKind != "synthetic" {
				t.Fatal("candidate duplicated or falsely annotated")
			}
			ids[row.ID] = true
			queries[row.Query] = true
		}
		if err := rageval.ValidateCases(rows); err == nil {
			t.Fatal("candidate template can claim metrics")
		}
	}
}
func TestEvaluationFilesRejectUnknownFieldsAndNeverOverwrite(t *testing.T) {
	path := filepath.Join(t.TempDir(), "evidence.json")
	if err := writeEvalJSON(path, map[string]string{"original": "preserved"}); err != nil {
		t.Fatal(err)
	}
	if err := writeEvalJSON(path, map[string]string{"original": "replaced"}); err == nil {
		t.Fatal("overwrote evidence")
	}
	var original map[string]string
	if err := readEvalJSON(path, &original); err != nil {
		t.Fatal(err)
	}
	if original["original"] != "preserved" {
		t.Fatal("evidence changed")
	}
	invalid := filepath.Join(t.TempDir(), "invalid.jsonl")
	if err := os.WriteFile(invalid, []byte(`{"id":"a","unrecognized":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := readEvalJSONL[rageval.Case](invalid); err == nil {
		t.Fatal("unknown fields accepted")
	}
}
