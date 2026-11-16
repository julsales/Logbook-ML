package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/Logbook-Team/logbook-ml/src/ml/rageval"
)

func decodeEvalJSON(data []byte, value any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(value); err != nil {
		return errors.New("invalid evaluation JSON")
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return errors.New("evaluation JSON contains trailing data")
	}
	return nil
}
func readEvalJSON(path string, value any) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return decodeEvalJSON(raw, value)
}
func readEvalJSONL[T any](path string) ([]T, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64*1024), 2*1024*1024)
	var rows []T
	for scanner.Scan() {
		if strings.TrimSpace(scanner.Text()) == "" {
			continue
		}
		var row T
		if err := decodeEvalJSON(scanner.Bytes(), &row); err != nil {
			return nil, fmt.Errorf("invalid evaluation record at row %d", len(rows)+1)
		}
		rows = append(rows, row)
	}
	return rows, scanner.Err()
}
func newEvalDirectory(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	if err := os.Mkdir(path, 0o700); err != nil {
		return errors.New("output directory must be new; previous evidence is never overwritten")
	}
	return nil
}
func writeEvalFile(path string, write func(io.Writer) error) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	writeErr := write(file)
	closeErr := file.Close()
	if writeErr != nil {
		return writeErr
	}
	return closeErr
}
func writeEvalJSON(path string, value any) error {
	return writeEvalFile(path, func(w io.Writer) error {
		encoder := json.NewEncoder(w)
		encoder.SetIndent("", "  ")
		return encoder.Encode(value)
	})
}
func writeEvalJSONL[T any](path string, rows []T) error {
	return writeEvalFile(path, func(w io.Writer) error {
		encoder := json.NewEncoder(w)
		for _, row := range rows {
			if err := encoder.Encode(row); err != nil {
				return err
			}
		}
		return nil
	})
}

var judgmentColumns = []string{"run_id", "answer_id", "rater", "kind", "source_id", "sentence", "faithful", "relevance", "supported", "source_excerpt"}

func writeJudgmentCSV(path string, sheet []rageval.Judgment) error {
	return writeEvalFile(path, func(w io.Writer) error {
		csvWriter := csv.NewWriter(w)
		if err := csvWriter.Write(judgmentColumns); err != nil {
			return err
		}
		for _, j := range sheet {
			faithful, relevance := "", ""
			if j.Faithful != nil {
				faithful = strconv.FormatBool(*j.Faithful)
			}
			if j.Relevance != nil {
				relevance = strconv.Itoa(*j.Relevance)
			}
			if err := csvWriter.Write([]string{j.RunID, j.AnswerID, j.Rater, "answer", "", "", faithful, relevance, "", ""}); err != nil {
				return err
			}
			for _, c := range j.Citations {
				support := ""
				if c.Supported != nil {
					support = strconv.FormatBool(*c.Supported)
				}
				if err := csvWriter.Write([]string{j.RunID, j.AnswerID, j.Rater, "citation", c.SourceID, c.Sentence, "", "", support, c.Evidence}); err != nil {
					return err
				}
			}
		}
		csvWriter.Flush()
		return csvWriter.Error()
	})
}
func readJudgments(path string) ([]rageval.Judgment, error) {
	if strings.ToLower(filepath.Ext(path)) != ".csv" {
		return readEvalJSONL[rageval.Judgment](path)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	rows, err := csv.NewReader(file).ReadAll()
	if err != nil {
		return nil, errors.New("invalid judgment CSV")
	}
	if len(rows) == 0 || strings.Join(rows[0], ",") != strings.Join(judgmentColumns, ",") {
		return nil, errors.New("unexpected judgment CSV columns")
	}
	var sheet []rageval.Judgment
	indices := map[string]int{}
	for _, row := range rows[1:] {
		if len(row) != len(judgmentColumns) {
			return nil, errors.New("invalid judgment row")
		}
		if row[3] != "answer" {
			continue
		}
		if _, ok := indices[row[1]]; ok {
			return nil, errors.New("duplicate answer judgment")
		}
		faithful, err := optionalBool(row[6])
		if err != nil {
			return nil, err
		}
		var relevance *int
		if row[7] != "" {
			n, err := strconv.Atoi(row[7])
			if err != nil {
				return nil, errors.New("relevance must be 1–5")
			}
			relevance = &n
		}
		indices[row[1]] = len(sheet)
		sheet = append(sheet, rageval.Judgment{RunID: row[0], AnswerID: row[1], Rater: row[2], Faithful: faithful, Relevance: relevance})
	}
	for _, row := range rows[1:] {
		if row[3] == "answer" {
			continue
		}
		if row[3] != "citation" {
			return nil, errors.New("unknown judgment kind")
		}
		index, ok := indices[row[1]]
		if !ok || sheet[index].RunID != row[0] || sheet[index].Rater != row[2] {
			return nil, errors.New("citation has no matching answer judgment")
		}
		supported, err := optionalBool(row[8])
		if err != nil {
			return nil, err
		}
		sheet[index].Citations = append(sheet[index].Citations, rageval.CitationJudgment{SourceID: row[4], Sentence: row[5], Supported: supported, Evidence: row[9]})
	}
	return sheet, nil
}
func optionalBool(value string) (*bool, error) {
	if strings.TrimSpace(value) == "" {
		return nil, nil
	}
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "true", "1", "sim":
		value = "true"
	case "false", "0", "não", "nao":
		value = "false"
	default:
		return nil, errors.New("judgment must be true/false, 1/0, or sim/não")
	}
	parsed, _ := strconv.ParseBool(value)
	return &parsed, nil
}
