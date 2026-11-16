package main

import (
	"context"
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"os/signal"
	"path/filepath"
	"strings"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/socratic"
	"logbook/internal/ai"
	"logbook/internal/chat"
)

const (
	defaultSocraticReport = "data/socratic-eval.json"
	defaultSocraticSheet  = "data/socratic-blind.csv"
	defaultSocraticKey    = "data/socratic-blind-key.csv"
)

func init() {
	register("socratic-eval", "compare tutor turns with and without the Socratic model (RF10)", runSocraticEval)
}

func runSocraticEval(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("socratic-eval", flag.ContinueOnError)
	wsPath := workspaceFlag(fs)
	with := fs.String("with", socratic.ModelID, "the Socratic model")
	without := fs.String("without", socratic.BaseModel, "the base model, with the current Socratic instruction")
	n := fs.Int("n", 60, "scenarios, stratified by area")
	year := fs.Int("year", 2024, "ENEM edition the scenarios come from (2024 is held out)")
	seed := fs.Uint64("seed", 20261110, "scenario and blind-order seed")
	out := fs.String("out", defaultSocraticReport, "report JSON")
	sheet := fs.String("sheet", defaultSocraticSheet, "blind sheet for the 1–5 pedagogical rating")
	key := fs.String("key", defaultSocraticKey, "which blind reply came from which model")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := socraticEvalModels(*with, *without); err != nil {
		return err
	}
	ws, err := openExperimentWorkspace(*wsPath)
	if err != nil {
		return err
	}
	defer ws.Close()
	questions, err := enem.NewService(staticWorkspace{ws}.DB, nil, nil).List(enem.Filter{Years: []int{*year}})
	if err != nil {
		return err
	}
	if len(questions) < *n {
		return fmt.Errorf("only %d ENEM %d questions in %s, need %d; run enem-import first", len(questions), *year, *wsPath, *n)
	}
	scenarios := derived.StratifiedSample(questions, *n, *seed)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	// The same system prompt the app's Socratic mode sends for this student turn.
	instructions, ok := chat.BuildInstructions(chat.ModeSocratic, tutorStudentMessage)
	if !ok {
		return fmt.Errorf("the app has no Socratic instruction")
	}
	report, rows, err := socratic.Compare(ctx, newCompleter(), scenarios, *with, *without, instructions)
	if err != nil {
		return err
	}
	if err := writeJSONFile(*out, report); err != nil {
		return err
	}
	if err := writeBlindSheet(*sheet, *key, scenarios, rows, *seed); err != nil {
		return err
	}
	for _, c := range []socratic.Condition{report.With, report.Without} {
		fmt.Fprintf(stdout, "%-48s valid %.1f%%  asks %.1f%%  leaks %.1f%%  pt %.1f%%  errors %d\n",
			c.Model, 100*c.ValidRate, 100*c.QuestionRate, 100*c.LeakRate, 100*c.PortugueseOK, c.Errors)
	}
	fmt.Fprintf(stdout, "discordant: only with %d, only without %d; McNemar exact p=%.4f; beats baseline %s (synthetic: scripted student)\n",
		report.WithOnlyValid, report.WithoutOnlyValid, report.McNemarP, mark(report.BeatsBaseline))
	fmt.Fprintf(stdout, "wrote %s, %s, %s\n", *out, *sheet, *key)
	return nil
}

// socraticEvalModels lets the Socratic model through the model allowlist, as
// the app does at startup, and checks both sides before any scenario runs.
func socraticEvalModels(with, without string) error {
	if err := ai.AllowModel(socratic.ModelID); err != nil {
		return err
	}
	for flagName, id := range map[string]string{"-with": with, "-without": without} {
		if err := ai.ValidateModelID(id); err != nil {
			return fmt.Errorf("%s %q: %w", flagName, id, err)
		}
	}
	return nil
}

// writeBlindSheet writes each scenario's two replies as A/B in a seeded random
// order, with empty 1–5 columns for the rater, and the key in a separate file.
func writeBlindSheet(sheetPath, keyPath string, scenarios []enem.Question, rows []socratic.Row, seed uint64) error {
	stems := map[string]string{}
	for _, q := range scenarios {
		stems[q.ID] = q.Stem
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x5bd1e995))
	sheet := [][]string{{"cenario", "area", "enunciado", "aluno", "resposta_a", "resposta_b", "nota_a", "nota_b"}}
	key := [][]string{{"cenario", "a", "b"}}
	for _, row := range rows {
		a, b, aModel, bModel := row.WithReply, row.WithoutReply, "with", "without"
		if rng.IntN(2) == 1 {
			a, b, aModel, bModel = b, a, bModel, aModel
		}
		sheet = append(sheet, []string{row.QuestionID, row.Area, stems[row.QuestionID], tutorStudentMessage, a, b, "", ""})
		key = append(key, []string{row.QuestionID, aModel, bModel})
	}
	if err := writeCSV(sheetPath, sheet); err != nil {
		return err
	}
	return writeCSV(keyPath, key)
}

func writeCSV(path string, records [][]string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := csv.NewWriter(f)
	if err := w.WriteAll(safeCells(records)); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// safeCells keeps model replies and imported stems as text when a rater opens
// the sheet in a spreadsheet that evaluates formulas.
func safeCells(records [][]string) [][]string {
	out := make([][]string, len(records))
	for i, row := range records {
		out[i] = make([]string, len(row))
		for j, cell := range row {
			if cell != "" && strings.ContainsRune("=+-@\t\r", rune(cell[0])) {
				cell = "'" + cell
			}
			out[i][j] = cell
		}
	}
	return out
}
