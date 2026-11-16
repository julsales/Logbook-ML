// Package enemmodel is the downloadable ENEM predictive model of the ML track
// (Front A). The app ships without any ENEM data: the user downloads one file
// that holds the questao_valida classifier (RF04/RF06) and the ENEM questions
// it scores derived questions against, and only then do ENEM features appear.
package enemmodel

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Logbook-Team/Logbook-ML/src/ml/enem"
	"github.com/Logbook-Team/Logbook-ML/src/ml/validity"
)

const (
	// Format is the bundle layout version this build reads.
	Format = 1
	// FileName is the bundle's name, both as a release asset and on disk.
	FileName = "enem-model.json.gz"
	// maxDownloadBytes bounds the download; the bundle is a few megabytes.
	maxDownloadBytes = 64 << 20
)

// The ENEM model is published on Hugging Face, next to the Socratic model,
// because the app downloads it without signing in.
const (
	// HFRepo is the Hugging Face model repository that holds FileName.
	HFRepo = "julsales/logbook-enem-model"
	// HFRevision is the tag of the published version in HFRepo. A new model
	// version gets a new tag and a new checksum.
	HFRevision = "v1"
)

// Published is the release the app downloads. Its SHA256 stays empty until
// the trained model is published (ml/docs/README.md, "Publishing the
// predictive models"); while empty, the download is off.
var Published = HuggingFace(HFRepo, HFRevision, "")

// HuggingFace locates FileName at a revision of a Hugging Face model
// repository, pinned by its sha256.
func HuggingFace(repo, revision, sha string) Release {
	return Release{
		URL:    "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + FileName,
		SHA256: sha,
	}
}

// ErrNotPublished means the model has not been published for this build.
var ErrNotPublished = errors.New("the ENEM model has not been published yet")

// Release locates one published bundle and pins its content.
type Release struct {
	URL    string
	SHA256 string
}

// Available reports whether the release can be downloaded.
func (r Release) Available() bool { return r.URL != "" && len(r.SHA256) == sha256.Size*2 }

// Bundle is the ENEM model: the classifier and the questions it needs.
type Bundle struct {
	Format     int                  `json:"format"`
	CreatedAt  string               `json:"createdAt"`
	Classifier *validity.Classifier `json:"classifier"`
	Questions  []enem.Question      `json:"questions"`
}

// Encode writes b gzip-compressed.
func Encode(w io.Writer, b Bundle) error {
	b.Format = Format
	if b.CreatedAt == "" {
		b.CreatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	zw := gzip.NewWriter(w)
	if err := json.NewEncoder(zw).Encode(b); err != nil {
		zw.Close()
		return err
	}
	return zw.Close()
}

// Decode reads a bundle and checks that this build can use it.
func Decode(r io.Reader) (Bundle, error) {
	zr, err := gzip.NewReader(r)
	if err != nil {
		return Bundle{}, fmt.Errorf("read ENEM model: %w", err)
	}
	defer zr.Close()
	var b Bundle
	if err := json.NewDecoder(zr).Decode(&b); err != nil {
		return Bundle{}, fmt.Errorf("read ENEM model: %w", err)
	}
	if b.Format != Format {
		return Bundle{}, fmt.Errorf("ENEM model format %d, this build reads %d", b.Format, Format)
	}
	if b.Classifier == nil {
		return Bundle{}, errors.New("ENEM model has no classifier")
	}
	raw, err := json.Marshal(b.Classifier)
	if err != nil {
		return Bundle{}, err
	}
	checked, err := validity.LoadClassifier(raw)
	if err != nil {
		return Bundle{}, fmt.Errorf("ENEM model classifier: %w", err)
	}
	b.Classifier = &checked
	if len(b.Questions) == 0 {
		return Bundle{}, errors.New("ENEM model has no questions")
	}
	return b, nil
}

// Store is where the downloaded model lives (the app data folder).
type Store struct {
	Path string
}

// Installed reports whether a model file is present.
func (s Store) Installed() bool {
	info, err := os.Stat(s.Path)
	return err == nil && info.Mode().IsRegular()
}

// Load reads the installed model.
func (s Store) Load() (Bundle, error) {
	f, err := os.Open(s.Path)
	if err != nil {
		return Bundle{}, err
	}
	defer f.Close()
	return Decode(f)
}

// Remove uninstalls the model.
func (s Store) Remove() error {
	if err := os.Remove(s.Path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// Download fetches release, checks its SHA-256 and that it decodes, and only
// then replaces the installed model.
func (s Store) Download(ctx context.Context, client *http.Client, release Release) error {
	if !release.Available() {
		return ErrNotPublished
	}
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Minute}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, release.URL, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("download ENEM model: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download ENEM model: server answered %s", resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxDownloadBytes+1))
	if err != nil {
		return fmt.Errorf("download ENEM model: %w", err)
	}
	if len(data) > maxDownloadBytes {
		return errors.New("download ENEM model: file is too large")
	}
	sum := sha256.Sum256(data)
	if !strings.EqualFold(hex.EncodeToString(sum[:]), release.SHA256) {
		return errors.New("download ENEM model: checksum does not match the published model")
	}
	if _, err := Decode(bytes.NewReader(data)); err != nil {
		return err
	}
	return s.write(data)
}

func (s Store) write(data []byte) error {
	dir := filepath.Dir(s.Path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	part, err := os.CreateTemp(dir, filepath.Base(s.Path)+".*.part")
	if err != nil {
		return err
	}
	defer os.Remove(part.Name())
	if _, err := part.Write(data); err != nil {
		part.Close()
		return err
	}
	if err := part.Close(); err != nil {
		return err
	}
	return os.Rename(part.Name(), s.Path)
}
