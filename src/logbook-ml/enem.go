package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"logbook/internal/ai"
)

func init() {
	register("enem-import", "import maritaca-ai/enem JSONL files and embed them (RF01)", runENEMImport)
	register("enem-retrieve", "retrieve the ENEM questions most similar to a text (RF01)", runENEMRetrieve)
}

func openENEM(path string) (*enem.Service, func(), error) {
	ws, err := openExperimentWorkspace(path)
	if err != nil {
		return nil, nil, err
	}
	service := enem.NewService(staticWorkspace{ws}.DB, &ai.ChatClient{}, nil)
	return service, func() { _ = ws.Close() }, nil
}

func runENEMImport(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("enem-import", flag.ContinueOnError)
	wsPath := workspaceFlag(fs)
	dir := fs.String("dir", "", "directory with <year>.jsonl files from src/enem/enem_dataset.py")
	skipEmbed := fs.Bool("skip-embed", false, "store questions without calling Ollama")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dir == "" {
		return fmt.Errorf("-dir is required: %w", errUsage)
	}
	service, closeWS, err := openENEM(*wsPath)
	if err != nil {
		return err
	}
	defer closeWS()

	result, err := service.ImportDir(*dir)
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "imported %d text-only questions from %d files (read %d, skipped %d with images, %d invalid)\n",
		result.Questions, result.Files, result.Stats.Read, result.Stats.SkippedImage, result.Stats.Invalid)

	counts, err := service.Counts()
	if err != nil {
		return err
	}
	total := 0
	for _, c := range counts {
		fmt.Fprintf(stdout, "  %d %-11s %d\n", c.Year, c.Area, c.Count)
		total += c.Count
	}
	fmt.Fprintf(stdout, "stored: %d questions\n", total)

	if *skipEmbed {
		return nil
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	embedded, err := service.EmbedMissing(ctx)
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "embedded %d questions with %s\n", embedded, ai.EmbedModel)
	return nil
}

// defaultDevYears keeps retrieval on the development editions unless the
// held-out 2024 test edition is asked for by name.
const defaultDevYears = "2009,2010,2011,2012,2013,2014,2015,2016,2017,2022,2023,2025"

func runENEMRetrieve(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("enem-retrieve", flag.ContinueOnError)
	wsPath := workspaceFlag(fs)
	query := fs.String("query", "", "text to match (for example a note body)")
	limit := fs.Int("k", enem.DefaultRetrieveLimit, "number of questions to return")
	years := fs.String("years", defaultDevYears, "comma-separated editions to search; the 2024 test edition must be named explicitly")
	area := fs.String("area", "", "restrict to one area: linguagens, humanas, natureza, matematica")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *query == "" {
		return fmt.Errorf("-query is required: %w", errUsage)
	}
	filter, err := parseFilter(*years, *area)
	if err != nil {
		return err
	}
	service, closeWS, err := openENEM(*wsPath)
	if err != nil {
		return err
	}
	defer closeWS()

	hits, err := service.Retrieve(context.Background(), *query, *limit, filter)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(stdout)
	for _, hit := range hits {
		if err := encoder.Encode(hit); err != nil {
			return err
		}
	}
	return nil
}

func parseFilter(years, area string) (enem.Filter, error) {
	var filter enem.Filter
	parsedYears, err := splitInts(years)
	if err != nil {
		return filter, err
	}
	filter.Years = parsedYears
	if area != "" {
		parsed, ok := enem.ParseArea(area)
		if !ok {
			return filter, fmt.Errorf("unknown area %q", area)
		}
		filter.Area = parsed
	}
	return filter, nil
}
