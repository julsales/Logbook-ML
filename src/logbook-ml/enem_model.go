package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/enemmodel"
	"github.com/Logbook-Team/logbook-ml/src/ml/validity"
)

const (
	defaultENEMDir        = "data/enem"
	defaultENEMModelPath  = "data/" + enemmodel.FileName
	defaultENEMEvalReport = "data/enem-eval.json"
)

func init() {
	register("enem-model-pack", "pack the trained classifier and the ENEM questions into the downloadable ENEM model", runENEMModelPack)
	register("enem-eval", "compare the questions served with and without the ENEM model's classifier (RF06)", runENEMEval)
}

func runENEMModelPack(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("enem-model-pack", flag.ContinueOnError)
	dir := fs.String("dir", defaultENEMDir, "folder with the maritaca-ai/enem JSONL files")
	classifierPath := fs.String("classifier", defaultModelPath, "classifier exported by classify-train")
	out := fs.String("out", defaultENEMModelPath, "ENEM model file to publish")
	if err := fs.Parse(args); err != nil {
		return err
	}
	raw, err := os.ReadFile(*classifierPath)
	if err != nil {
		return fmt.Errorf("read classifier (run classify-train first): %w", err)
	}
	classifier, err := validity.LoadClassifier(raw)
	if err != nil {
		return err
	}
	questions, stats, err := enem.ParseDir(*dir)
	if err != nil {
		return err
	}
	var buf bytes.Buffer
	if err := enemmodel.Encode(&buf, enemmodel.Bundle{Classifier: &classifier, Questions: questions}); err != nil {
		return err
	}
	if _, err := enemmodel.Decode(bytes.NewReader(buf.Bytes())); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o700); err != nil {
		return err
	}
	if err := os.WriteFile(*out, buf.Bytes(), 0o600); err != nil {
		return err
	}
	sum := sha256.Sum256(buf.Bytes())
	fmt.Fprintf(stdout, "classifier %s, %d questions (skipped: %+v)\n", classifier.ID(), len(questions), stats)
	fmt.Fprintf(stdout, "wrote %s (%d bytes)\nsha256 %s\n", *out, buf.Len(), hex.EncodeToString(sum[:]))
	fmt.Fprintf(stdout, "publish it as %s and set enemmodel.Published.SHA256 to the sha256 above\n", enemmodel.Published.URL)
	return nil
}

// servedSet summarizes the derived questions a student would see.
type servedSet struct {
	Served        int     `json:"served"`
	InvalidServed int     `json:"invalidServed"`
	InvalidRate   float64 `json:"invalidRate"`
}

type enemEvalReport struct {
	Split      string    `json:"split"`
	Classifier string    `json:"classifier"`
	Questions  int       `json:"questions"`
	Invalid    int       `json:"invalid"`
	Without    servedSet `json:"withoutModel"`
	With       servedSet `json:"withModel"`
	// ValidKept is the share of valid questions the model still serves;
	// InvalidBlocked the share of invalid ones it keeps from the student.
	ValidKept      float64 `json:"validKept"`
	InvalidBlocked float64 `json:"invalidBlocked"`
	Real           bool    `json:"real"`
}

func runENEMEval(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("enem-eval", flag.ContinueOnError)
	in := fs.String("features", defaultFeaturesPath, "feature JSONL from classify-features")
	modelPath := fs.String("model", defaultENEMModelPath, "ENEM model from enem-model-pack")
	split := fs.String("split", "test", "split to evaluate (test is the held-out 2024 edition)")
	out := fs.String("out", defaultENEMEvalReport, "report JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	f, err := os.Open(*modelPath)
	if err != nil {
		return fmt.Errorf("open ENEM model (run enem-model-pack first): %w", err)
	}
	bundle, err := enemmodel.Decode(f)
	f.Close()
	if err != nil {
		return err
	}
	examples, err := readJSONL[validity.Example](*in, false)
	if err != nil {
		return err
	}
	report := evaluateENEMModel(*bundle.Classifier, examples, *split)
	if report.Questions == 0 {
		return fmt.Errorf("no %s questions in %s", *split, *in)
	}
	if err := writeJSONFile(*out, report); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "split %s, %d derived questions, %d labelled invalid by humans\n", report.Split, report.Questions, report.Invalid)
	fmt.Fprintf(stdout, "without ENEM model: serves %d, invalid among served %.1f%%\n", report.Without.Served, 100*report.Without.InvalidRate)
	fmt.Fprintf(stdout, "with ENEM model:    serves %d, invalid among served %.1f%%  (valid kept %.1f%%, invalid blocked %.1f%%)\n",
		report.With.Served, 100*report.With.InvalidRate, 100*report.ValidKept, 100*report.InvalidBlocked)
	fmt.Fprintf(stdout, "wrote %s\n", *out)
	return nil
}

// evaluateENEMModel compares serving every derived question (no model) with
// serving only those the classifier approves, against the human labels.
func evaluateENEMModel(classifier validity.Classifier, examples []validity.Example, split string) enemEvalReport {
	// The labels are human but the questions are LLM-generated, so the result is synthetic.
	report := enemEvalReport{Split: split, Classifier: classifier.ID(), Real: false}
	valid, validKept, invalidBlocked := 0, 0, 0
	for _, e := range examples {
		if e.Split != split {
			continue
		}
		report.Questions++
		rejected, _ := classifier.Invalid(e.Features)
		if e.Invalid {
			report.Invalid++
			if rejected {
				invalidBlocked++
			}
		} else {
			valid++
			if !rejected {
				validKept++
			}
		}
		if !rejected {
			report.With.Served++
			if e.Invalid {
				report.With.InvalidServed++
			}
		}
	}
	report.Without = servedSet{Served: report.Questions, InvalidServed: report.Invalid, InvalidRate: ratio(report.Invalid, report.Questions)}
	report.With.InvalidRate = ratio(report.With.InvalidServed, report.With.Served)
	report.ValidKept = ratio(validKept, valid)
	report.InvalidBlocked = ratio(invalidBlocked, report.Invalid)
	return report
}

func ratio(a, b int) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}
