package enemmodel

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
	"github.com/Logbook-Team/logbook-ml/src/ml/validity"
)

func sampleBundle() Bundle {
	return Bundle{
		Classifier: &validity.Classifier{
			Family: "decision_tree", Params: "depth=1", Threshold: 0.5, FeatureNames: validity.FeatureNames,
			Tree: &validity.Tree{Root: &validity.TreeNode{Feature: 1, Threshold: 0.5, Left: &validity.TreeNode{Proba: 0.9}, Right: &validity.TreeNode{Proba: 0.1}}},
		},
		Questions: []enem.Question{{ID: "2023-100", Year: 2023, Number: 100, Area: enem.AreaNatureza, Stem: "Qual processo libera O2?", Alternatives: []string{"Fotossíntese", "Respiração", "Fermentação", "Digestão", "Osmose"}, AnswerKey: "A"}},
	}
}

func encoded(t *testing.T, b Bundle) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := Encode(&buf, b); err != nil {
		t.Fatalf("Encode() error = %v", err)
	}
	return buf.Bytes()
}

func checksum(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func TestEncodeDecodeKeepsClassifierAndQuestions(t *testing.T) {
	got, err := Decode(bytes.NewReader(encoded(t, sampleBundle())))
	if err != nil {
		t.Fatalf("Decode() error = %v", err)
	}
	if got.Format != Format || got.Classifier == nil || got.Classifier.ID() != "decision_tree depth=1" || len(got.Questions) != 1 {
		t.Fatalf("bundle = %+v", got)
	}
}

func TestDecodeRejectsAClassifierFromAnotherFeatureSet(t *testing.T) {
	b := sampleBundle()
	b.Classifier.FeatureNames = []string{"other"}
	if _, err := Decode(bytes.NewReader(encoded(t, b))); err == nil {
		t.Fatal("Decode() error = nil, want a feature mismatch")
	}
}

func TestDecodeNeedsQuestions(t *testing.T) {
	b := sampleBundle()
	b.Questions = nil
	if _, err := Decode(bytes.NewReader(encoded(t, b))); err == nil {
		t.Fatal("Decode() error = nil, want a model without questions refused")
	}
}

func TestDownloadVerifiesTheChecksumBeforeInstalling(t *testing.T) {
	data := encoded(t, sampleBundle())
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(data) }))
	defer server.Close()
	store := Store{Path: filepath.Join(t.TempDir(), "ml", FileName)}

	bad := Release{URL: server.URL, SHA256: strings.Repeat("0", 64)}
	if err := store.Download(context.Background(), server.Client(), bad); err == nil {
		t.Fatal("Download() error = nil, want checksum mismatch")
	}
	if store.Installed() {
		t.Fatal("a model with a wrong checksum was installed")
	}

	good := Release{URL: server.URL, SHA256: checksum(data)}
	if err := store.Download(context.Background(), server.Client(), good); err != nil {
		t.Fatalf("Download() error = %v", err)
	}
	if !store.Installed() {
		t.Fatal("model not installed after a verified download")
	}
	bundle, err := store.Load()
	if err != nil || len(bundle.Questions) != 1 {
		t.Fatalf("Load() = %+v, %v", bundle, err)
	}
	leftovers, _ := filepath.Glob(filepath.Join(filepath.Dir(store.Path), "*.part"))
	if len(leftovers) != 0 {
		t.Fatalf("partial files left: %v", leftovers)
	}
}

func TestUnpublishedReleaseCannotBeDownloaded(t *testing.T) {
	store := Store{Path: filepath.Join(t.TempDir(), FileName)}
	if err := store.Download(context.Background(), nil, Release{}); err != ErrNotPublished {
		t.Fatalf("Download() error = %v, want ErrNotPublished", err)
	}
}

func TestRemoveUninstalls(t *testing.T) {
	store := Store{Path: filepath.Join(t.TempDir(), FileName)}
	if err := os.WriteFile(store.Path, encoded(t, sampleBundle()), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := store.Remove(); err != nil || store.Installed() {
		t.Fatalf("Remove() = %v, installed = %v", err, store.Installed())
	}
}

func TestPublishedModelComesFromHuggingFace(t *testing.T) {
	got := HuggingFace("someone/enem", "v2", strings.Repeat("a", 64))
	if got.URL != "https://huggingface.co/someone/enem/resolve/v2/enem-model.json.gz" || !got.Available() {
		t.Fatalf("HuggingFace() = %+v", got)
	}
	if !strings.HasPrefix(Published.URL, "https://huggingface.co/"+HFRepo+"/resolve/"+HFRevision+"/") {
		t.Fatalf("Published.URL = %q, want the Hugging Face repo %s", Published.URL, HFRepo)
	}
}
