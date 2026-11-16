package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeAgreementSheet(t *testing.T, path string, rows, blankRows int) {
	t.Helper()
	lines := []string{"item_id,questao_base,gabarito,pergunta_derivada,resposta_derivada,consistente_gabarito,mesmo_conteudo,independente,resposta_unica"}
	for i := 0; i < rows; i++ {
		lines = append(lines, fmt.Sprintf("pilot-%02d,b,g,p,r,1,1,1,1", i))
	}
	for i := 0; i < blankRows; i++ {
		lines = append(lines, fmt.Sprintf("blank-%02d,b,g,p,r,,,,", i))
	}
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestLabelAgreementReportsUndefinedKappaWithoutMeetingTarget(t *testing.T) {
	dir := t.TempDir()
	sheetA, sheetB := filepath.Join(dir, "a.csv"), filepath.Join(dir, "b.csv")
	writeAgreementSheet(t, sheetA, 60, 0)
	writeAgreementSheet(t, sheetB, 60, 3) // partly filled sheets remain usable
	args := []string{"label-agreement", "-a", sheetA, "-b", sheetB}

	var out bytes.Buffer
	if err := run(args, &out); err != nil {
		t.Fatalf("label-agreement: %v", err)
	}
	if !strings.Contains(out.String(), "paired items: 60") || !strings.Contains(out.String(), "kappa questao_valida: undefined ✗") {
		t.Fatalf("agreement output = %q", out.String())
	}

	out.Reset()
	if err := run(append(args, "-json"), &out); err != nil {
		t.Fatalf("label-agreement -json: %v", err)
	}
	var report struct {
		Paired        int                 `json:"paired"`
		Kappa         *float64            `json:"kappa"`
		CriteriaKappa map[string]*float64 `json:"criteriaKappa"`
		MeetsTarget   bool                `json:"meetsTarget"`
	}
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("decode agreement JSON: %v\n%s", err, out.String())
	}
	if report.Paired != 60 || report.Kappa != nil || report.MeetsTarget {
		t.Fatalf("agreement report = %+v", report)
	}
	for name, kappa := range report.CriteriaKappa {
		if kappa != nil {
			t.Fatalf("constant criterion %s kappa = %v, want null", name, kappa)
		}
	}
}

const testBase = `{"split":"dev","question":{"id":"2023-q1","year":2023,"number":95,"area":"natureza","stem":"Qual organela produz ATP?","alternatives":["a","Mitocôndria","c","d","e"],"answerKey":"B"}}
`

const testDerived = `{"baseId":"2023-q1","split":"dev","model":"qwen3:4b","formatValid":true,"diverse":true,"pairs":[{"question":"Q1?","answer":"A1"},{"question":"Q2?","answer":"A2"},{"question":"Q3?","answer":"A3"}]}
`

// fillSheet answers every row: valid unless the row's question is in invalid.
func fillSheet(t *testing.T, path string, invalid map[string]bool) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	for i := 1; i < len(lines); i++ {
		value := "1,1,1,1"
		for question := range invalid {
			if strings.Contains(lines[i], question) {
				value = "1,1,0,1"
			}
		}
		lines[i] = strings.TrimSuffix(lines[i], ",,,,") + "," + value
	}
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestLabelingFlowFromExportToMergedDataset(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "base.jsonl")
	gens := filepath.Join(dir, "derived.jsonl")
	if err := os.WriteFile(base, []byte(testBase), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(gens, []byte(testDerived), 0o600); err != nil {
		t.Fatal(err)
	}
	labelDir := filepath.Join(dir, "labeling")
	var out bytes.Buffer
	if err := run([]string{"label-export", "-base", base, "-derived", gens, "-out", labelDir}, &out); err != nil {
		t.Fatalf("label-export: %v", err)
	}
	sheetA, sheetB := filepath.Join(labelDir, "sheet-a.csv"), filepath.Join(labelDir, "sheet-b.csv")
	fillSheet(t, sheetA, map[string]bool{"Q2?": true})
	fillSheet(t, sheetB, map[string]bool{"Q2?": true, "Q3?": true})

	out.Reset()
	if err := run([]string{"label-agreement", "-a", sheetA, "-b", sheetB}, &out); err != nil {
		t.Fatalf("label-agreement: %v", err)
	}
	if !strings.Contains(out.String(), "paired items: 3") || !strings.Contains(out.String(), "disagreements: 1") {
		t.Fatalf("agreement output = %q", out.String())
	}

	labelled := filepath.Join(dir, "labelled.jsonl")
	disagreements := filepath.Join(labelDir, "disagreements.csv")
	args := []string{"label-merge", "-items", filepath.Join(labelDir, "items.jsonl"), "-a", sheetA, "-b", sheetB, "-out", labelled, "-disagreements", disagreements}
	if err := run(args, &bytes.Buffer{}); err == nil {
		t.Fatal("label-merge without adjudication succeeded")
	}
	raw, err := os.ReadFile(disagreements)
	if err != nil {
		t.Fatal(err)
	}
	rows := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(rows) != 2 {
		t.Fatalf("disagreements = %q", raw)
	}
	adjudication := filepath.Join(dir, "adjudication.csv")
	if err := os.WriteFile(adjudication, []byte(rows[0]+"\n"+strings.TrimSuffix(rows[1], ",")+",não\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := run(append(args, "-adjudication", adjudication), &out); err != nil {
		t.Fatalf("label-merge: %v", err)
	}
	if !strings.Contains(out.String(), "labelled 3 derived questions (1 valid, 2 invalid)") {
		t.Fatalf("merge output = %q", out.String())
	}
}
