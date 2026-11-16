package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
)

// readJSONL decodes every non-empty line of path into a T. A missing file
// reads as empty when allowMissing is set, which lets runs resume.
func readJSONL[T any](path string, allowMissing bool) ([]T, error) {
	file, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) && allowMissing {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64*1024), 4<<20)
	var out []T
	line := 0
	for scanner.Scan() {
		line++
		if len(scanner.Bytes()) == 0 {
			continue
		}
		var item T
		if err := json.Unmarshal(scanner.Bytes(), &item); err != nil {
			return nil, fmt.Errorf("%s line %d: %w", filepath.Base(path), line, err)
		}
		out = append(out, item)
	}
	return out, scanner.Err()
}

// trimUnfinishedTail repairs a final line left without its newline, so a
// resumed run neither rejects the file nor appends onto it: a complete JSON
// record (say, saved by an editor) gets its newline back, while a fragment
// from an interrupted append is dropped. Earlier malformed lines are left for
// readJSONL to reject.
func trimUnfinishedTail(path string) error {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if len(data) == 0 || data[len(data)-1] == '\n' {
		return nil
	}
	cut := bytes.LastIndexByte(data, '\n') + 1
	if json.Valid(data[cut:]) {
		file, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
		if err != nil {
			return err
		}
		if _, err := file.Write([]byte{'\n'}); err != nil {
			_ = file.Close()
			return err
		}
		return file.Close()
	}
	return os.Truncate(path, int64(cut))
}

// writeJSONL replaces path with one JSON object per line.
func writeJSONL[T any](path string, items []T) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(file)
	for _, item := range items {
		if err := encoder.Encode(item); err != nil {
			_ = file.Close()
			return err
		}
	}
	return file.Close()
}

// jsonlAppender appends records one at a time so long runs keep progress.
type jsonlAppender struct {
	file    *os.File
	encoder *json.Encoder
}

func openAppender(path string) (*jsonlAppender, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return nil, err
	}
	return &jsonlAppender{file: file, encoder: json.NewEncoder(file)}, nil
}

func (a *jsonlAppender) Append(item any) error { return a.encoder.Encode(item) }
func (a *jsonlAppender) Close() error          { return a.file.Close() }
