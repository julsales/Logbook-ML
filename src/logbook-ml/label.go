package main

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/labeling"
)

const (
	defaultItemsPath    = "data/labeling/items.jsonl"
	defaultLabelledPath = "data/labelled.jsonl"
)

func init() {
	register("label-export", "write blind annotation sheets for the derived questions (RF03)", runLabelExport)
	register("label-agreement", "Cohen's kappa between two filled sheets (RF03)", runLabelAgreement)
	register("label-merge", "build the final questao_valida dataset with adjudication (RF03)", runLabelMerge)
}

func runLabelExport(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("label-export", flag.ContinueOnError)
	basePath := fs.String("base", defaultBasePath, "base questions from derive-sample")
	derivedPath := fs.String("derived", defaultDerivedPath, "generations from derive-generate")
	outDir := fs.String("out", filepath.Dir(defaultItemsPath), "output directory")
	annotators := fs.String("annotators", "a,b", "comma-separated annotator names, one sheet each")
	pilot := fs.Int("pilot", 0, "also write pilot sheets with N randomly drawn items, the same for every annotator (0 = none)")
	seed := fs.Uint64("seed", 20261020, "row shuffling seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	bases, err := readJSONL[derived.BaseQuestion](*basePath, false)
	if err != nil {
		return err
	}
	generations, err := readJSONL[derived.Generation](*derivedPath, false)
	if err != nil {
		return err
	}
	byID := make(map[string]enem.Question, len(bases))
	for _, base := range bases {
		byID[base.Question.ID] = base.Question
	}
	items, err := labeling.BuildItems(generations, byID)
	if err != nil {
		return err
	}
	if err := writeJSONL(filepath.Join(*outDir, "items.jsonl"), items); err != nil {
		return err
	}
	pilotItems := labeling.PilotSample(items, *pilot, *seed)
	names := strings.Split(*annotators, ",")
	for i, name := range names {
		name = strings.TrimSpace(name)
		if err := writeSheetFile(filepath.Join(*outDir, "sheet-"+name+".csv"), items, *seed+uint64(i)); err != nil {
			return err
		}
		if *pilot > 0 {
			if err := writeSheetFile(filepath.Join(*outDir, "pilot-"+name+".csv"), pilotItems, *seed+uint64(i)); err != nil {
				return err
			}
		}
	}
	fmt.Fprintf(stdout, "wrote %d items and %d blind sheets to %s\n", len(items), len(names), *outDir)
	return nil
}

func writeSheetFile(path string, items []labeling.Item, seed uint64) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := labeling.WriteSheet(file, items, seed); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func readSheetFile(path string, allowIncomplete bool) ([]labeling.Label, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	labels, err := labeling.ReadSheet(file)
	if errors.Is(err, labeling.ErrIncomplete) && allowIncomplete {
		return labels, nil
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	return labels, nil
}

func runLabelAgreement(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("label-agreement", flag.ContinueOnError)
	sheetA := fs.String("a", "", "first annotator's filled sheet")
	sheetB := fs.String("b", "", "second annotator's filled sheet")
	asJSON := fs.Bool("json", false, "print JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *sheetA == "" || *sheetB == "" {
		return fmt.Errorf("-a and -b are required: %w", errUsage)
	}
	a, err := readSheetFile(*sheetA, true)
	if err != nil {
		return err
	}
	b, err := readSheetFile(*sheetB, true)
	if err != nil {
		return err
	}
	agreement, err := labeling.Compare(a, b)
	if err != nil {
		return err
	}
	if *asJSON {
		encoder := json.NewEncoder(stdout)
		encoder.SetIndent("", "  ")
		return encoder.Encode(agreement)
	}
	fmt.Fprintf(stdout, "paired items: %d\nkappa questao_valida: %s %s (target ≥ %.2f)\n", agreement.Paired, formatKappa(agreement.Kappa), mark(agreement.MeetsTarget), labeling.KappaTarget)
	for _, name := range labeling.Criteria {
		fmt.Fprintf(stdout, "  kappa %-22s %s\n", name, formatKappa(agreement.CriteriaKappa[name]))
	}
	fmt.Fprintf(stdout, "disagreements: %d\n", len(agreement.Disagreements))
	return nil
}

func formatKappa(kappa *float64) string {
	if kappa == nil {
		return "undefined"
	}
	return fmt.Sprintf("%.3f", *kappa)
}

func runLabelMerge(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("label-merge", flag.ContinueOnError)
	itemsPath := fs.String("items", defaultItemsPath, "items.jsonl from label-export")
	sheetA := fs.String("a", "", "first annotator's filled sheet")
	sheetB := fs.String("b", "", "second annotator's filled sheet")
	adjudication := fs.String("adjudication", "", "CSV of item_id,questao_valida for disagreements")
	disagreementsOut := fs.String("disagreements", filepath.Join(filepath.Dir(defaultItemsPath), "disagreements.csv"), "where to write disagreements needing adjudication")
	out := fs.String("out", defaultLabelledPath, "final labelled dataset")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *sheetA == "" || *sheetB == "" {
		return fmt.Errorf("-a and -b are required: %w", errUsage)
	}
	items, err := readJSONL[labeling.Item](*itemsPath, false)
	if err != nil {
		return err
	}
	a, err := readSheetFile(*sheetA, false)
	if err != nil {
		return err
	}
	b, err := readSheetFile(*sheetB, false)
	if err != nil {
		return err
	}
	decisions, err := readAdjudication(*adjudication)
	if err != nil {
		return err
	}
	merged, mergeErr := labeling.Merge(items, a, b, decisions)
	if mergeErr != nil {
		agreement, err := labeling.Compare(a, b)
		if err == nil {
			if err := writeDisagreements(*disagreementsOut, agreement.Disagreements, decisions); err != nil {
				return err
			}
			fmt.Fprintf(stdout, "disagreements to adjudicate written to %s\n", *disagreementsOut)
		}
		return mergeErr
	}
	if err := writeJSONL(*out, merged); err != nil {
		return err
	}
	valid := 0
	for _, record := range merged {
		if record.Valid {
			valid++
		}
	}
	fmt.Fprintf(stdout, "labelled %d derived questions (%d valid, %d invalid) into %s\n", len(merged), valid, len(merged)-valid, *out)
	return nil
}

func readAdjudication(path string) (map[string]bool, error) {
	decisions := map[string]bool{}
	if path == "" {
		return decisions, nil
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	rows, err := csv.NewReader(file).ReadAll()
	if err != nil {
		return nil, err
	}
	for i, row := range rows {
		if i == 0 || len(row) < 2 || strings.TrimSpace(row[1]) == "" {
			continue
		}
		value, ok := parseYesNo(row[1])
		if !ok {
			return nil, fmt.Errorf("adjudication line %d: invalid value %q", i+1, row[1])
		}
		decisions[strings.TrimSpace(row[0])] = value
	}
	return decisions, nil
}

func parseYesNo(cell string) (bool, bool) {
	switch strings.ToLower(strings.TrimSpace(cell)) {
	case "1", "sim", "s", "yes", "true":
		return true, true
	case "0", "nao", "não", "n", "no", "false":
		return false, true
	}
	return false, false
}

func writeDisagreements(path string, ids []string, decided map[string]bool) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	writer := csv.NewWriter(file)
	_ = writer.Write([]string{"item_id", "questao_valida"})
	pending := append([]string(nil), ids...)
	sort.Strings(pending)
	for _, id := range pending {
		if _, ok := decided[id]; !ok {
			_ = writer.Write([]string{id, ""})
		}
	}
	writer.Flush()
	if err := writer.Error(); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}
