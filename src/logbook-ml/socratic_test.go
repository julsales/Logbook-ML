package main

import (
	"encoding/csv"
	"os"
	"path/filepath"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/socratic"
	"logbook/internal/ai"
)

func readCSV(t *testing.T, path string) [][]string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	return records
}

func TestBlindSheetHidesWhichModelWroteEachReply(t *testing.T) {
	dir := t.TempDir()
	scenarios := []enem.Question{{ID: "q1", Stem: "Enunciado 1"}, {ID: "q2", Stem: "Enunciado 2"}, {ID: "q3", Stem: "Enunciado 3"}, {ID: "q4", Stem: "Enunciado 4"}}
	var rows []socratic.Row
	for _, q := range scenarios {
		rows = append(rows, socratic.Row{QuestionID: q.ID, WithReply: "with " + q.ID, WithoutReply: "without " + q.ID})
	}
	sheetPath, keyPath := filepath.Join(dir, "sheet.csv"), filepath.Join(dir, "key.csv")
	if err := writeBlindSheet(sheetPath, keyPath, scenarios, rows, 7); err != nil {
		t.Fatal(err)
	}
	sheet, key := readCSV(t, sheetPath), readCSV(t, keyPath)
	if len(sheet) != 5 || len(key) != 5 || sheet[0][6] != "nota_a" {
		t.Fatalf("sheet = %v, key = %v", sheet, key)
	}
	for _, header := range sheet[0] {
		if header == "model" || header == "modelo" {
			t.Fatal("the blind sheet names the model")
		}
	}
	swapped := 0
	for i := 1; i < len(sheet); i++ {
		id, a, b := sheet[i][0], sheet[i][4], sheet[i][5]
		if key[i][0] != id {
			t.Fatalf("key row %d is %s, sheet row is %s", i, key[i][0], id)
		}
		wantA := map[string]string{"with": "with " + id, "without": "without " + id}[key[i][1]]
		wantB := map[string]string{"with": "with " + id, "without": "without " + id}[key[i][2]]
		if a != wantA || b != wantB {
			t.Fatalf("row %s: a=%q b=%q key=%v", id, a, b, key[i])
		}
		if key[i][1] == "without" {
			swapped++
		}
	}
	if swapped == 0 || swapped == 4 {
		t.Fatalf("order not randomized: %d of 4 swapped", swapped)
	}
}

func TestSocraticEvalModelsPassTheModelCheck(t *testing.T) {
	if err := socraticEvalModels(socratic.ModelID, socratic.BaseModel); err != nil {
		t.Fatalf("socraticEvalModels(defaults) = %v", err)
	}
	if err := ai.ValidateModelID(socratic.ModelID); err != nil {
		t.Fatalf("Socratic model not allowed after socraticEvalModels: %v", err)
	}
	if err := socraticEvalModels("not a model!", socratic.BaseModel); err == nil {
		t.Fatal("socraticEvalModels accepted an invalid -with model")
	}
}

func TestCSVCellsCannotBecomeFormulas(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sheet.csv")
	if err := writeCSV(path, [][]string{{"=HYPERLINK(\"http://x\")", "+1", "-2", "@cmd", "\tTab", "texto normal", ""}}); err != nil {
		t.Fatal(err)
	}
	got := readCSV(t, path)[0]
	want := []string{"'=HYPERLINK(\"http://x\")", "'+1", "'-2", "'@cmd", "'\tTab", "texto normal", ""}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("cell %d = %q, want %q", i, got[i], want[i])
		}
	}
}
