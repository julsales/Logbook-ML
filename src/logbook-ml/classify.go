package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"

	"github.com/Logbook-Team/Logbook-ML/src/ml/derived"
	"github.com/Logbook-Team/Logbook-ML/src/ml/enem"
	"github.com/Logbook-Team/Logbook-ML/src/ml/labeling"
	"github.com/Logbook-Team/Logbook-ML/src/ml/validity"
	"logbook/internal/ai"
)

const (
	defaultFeaturesPath = "data/features.jsonl"
	defaultModelPath    = "data/validity-model.json"
	defaultReportPath   = "data/validity-report.json"
)

func init() {
	register("classify-features", "embed labelled questions into classifier features (RF04)", runClassifyFeatures)
	register("classify-train", "compare baselines, Logistic Regression, KNN, Decision Tree (RF04)", runClassifyTrain)
}

func runClassifyFeatures(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("classify-features", flag.ContinueOnError)
	labelledPath := fs.String("labelled", defaultLabelledPath, "labelled dataset from label-merge")
	basePath := fs.String("base", defaultBasePath, "base questions from derive-sample")
	out := fs.String("out", defaultFeaturesPath, "feature JSONL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	labelled, err := readJSONL[labeling.Labelled](*labelledPath, false)
	if err != nil {
		return err
	}
	bases, err := readJSONL[derived.BaseQuestion](*basePath, false)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	examples, err := buildExamples(ctx, &ai.ChatClient{}, labelled, bases)
	if err != nil {
		return err
	}
	if err := writeJSONL(*out, examples); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "wrote %d feature vectors (%d features) to %s\n", len(examples), len(validity.FeatureNames), *out)
	return nil
}

// buildExamples scores each base question's labelled pairs in one batch,
// through the same validity.PairFeatures the app filter uses.
func buildExamples(ctx context.Context, client validity.Embedder, labelled []labeling.Labelled, bases []derived.BaseQuestion) ([]validity.Example, error) {
	byID := make(map[string]enem.Question, len(bases))
	for _, b := range bases {
		byID[b.Question.ID] = b.Question
	}
	byBase := map[string][]int{}
	for i, record := range labelled {
		if _, ok := byID[record.BaseID]; !ok {
			return nil, fmt.Errorf("labelled item %s references unknown base %s", record.ItemID, record.BaseID)
		}
		byBase[record.BaseID] = append(byBase[record.BaseID], i)
	}

	examples := make([]validity.Example, len(labelled))
	for baseID, index := range byBase {
		pairs := make([]derived.Pair, len(index))
		for j, i := range index {
			pairs[j] = derived.Pair{Question: labelled[i].Question, Answer: labelled[i].Answer}
		}
		features, err := validity.PairFeatures(ctx, client, byID[baseID], pairs)
		if err != nil {
			return nil, err
		}
		for j, i := range index {
			record := labelled[i]
			examples[i] = validity.Example{
				ItemID: record.ItemID, BaseID: record.BaseID, Split: record.Split, Area: record.Area, Model: record.Model,
				Features: features[j], Invalid: !record.Valid,
			}
		}
	}
	return examples, nil
}

func runClassifyTrain(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("classify-train", flag.ContinueOnError)
	in := fs.String("features", defaultFeaturesPath, "feature JSONL from classify-features")
	folds := fs.Int("folds", 5, "cross-validation folds (grouped by base question)")
	seed := fs.Uint64("seed", 20261020, "fold assignment seed")
	modelOut := fs.String("model", defaultModelPath, "exported classifier for the app filter")
	reportOut := fs.String("report", defaultReportPath, "full report JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	examples, err := readJSONL[validity.Example](*in, false)
	if err != nil {
		return err
	}
	report, err := validity.Run(examples, *folds, *seed)
	if err != nil {
		return err
	}
	if err := writeJSONFile(*reportOut, report); err != nil {
		return err
	}
	classifier, err := report.Export()
	if err != nil {
		return err
	}
	if err := writeJSONFile(*modelOut, classifier); err != nil {
		return err
	}
	printValidityReport(stdout, report)
	fmt.Fprintf(stdout, "selected by CV: %s → %s\nreport: %s\n", report.Selected, *modelOut, *reportOut)
	return nil
}

func printValidityReport(w io.Writer, report validity.Report) {
	fmt.Fprintf(w, "dev %d / test %d examples, %d grouped folds, data: %s labels on %s\n",
		report.DevExamples, report.TestExamples, report.Folds, "human", dataKind(report.Synthetic))
	fmt.Fprintf(w, "%-20s %-28s %13s  %6s %6s %6s %6s %6s  %s\n", "family", "params", "cv F1", "F1", "prec", "recall", "PR-AUC", "Brier", "test 2024")
	for _, r := range report.Results {
		flags := ""
		if !r.Baseline {
			flags = fmt.Sprintf("beats baselines %s, recall≥0.80 %s", mark(r.BeatsBaselines), mark(r.MeetsRecall))
		}
		fmt.Fprintf(w, "%-20s %-28s %6.3f±%.3f  %6.3f %6.3f %6.3f %6.3f %6.3f  %s\n",
			r.Family, r.Params, r.CVF1Mean, r.CVF1Std, r.Test.F1, r.Test.Precision, r.Test.Recall, r.Test.PRAUC, r.Test.Brier, flags)
	}
}

func writeJSONFile(path string, value any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o600)
}
