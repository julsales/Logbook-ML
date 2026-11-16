// Package socratic is the Socratic predictive model of the ML track (Front B,
// RF09–RF11 in specs/features/ml-track.md): Qwen3-1.7B fine-tuned with QLoRA
// on role-inverted SocraticChat, published as a GGUF that Ollama pulls. The
// app's Socratic mode exists only once this model is downloaded.
package socratic

import (
	"errors"
	"strings"
)

const (
	// Mode is the chat mode this model drives (chat.ModeSocratic).
	Mode = "socratic"
	// ModelID is the Ollama tag of the published fine-tuned model.
	ModelID = "hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M"
	// BaseModel is the same model before fine-tuning: the "without" side of
	// every evaluation.
	BaseModel = "qwen3:1.7b"
	// WeightGB is the approximate size on disk of ModelID.
	WeightGB = 1.4
	// Published turns the download on. It stays false until RF09 uploads the
	// GGUF to ModelID's repository (see ml/docs/README.md, "Publishing the
	// predictive models").
	Published = false
)

// ErrModelMissing means Socratic mode was asked for without the model.
var ErrModelMissing = errors.New("download the Socratic model in Settings → AI and Chat to use Socratic mode")

// Installed reports whether the Socratic model is among the installed Ollama tags.
func Installed(installed []string) bool {
	for _, name := range installed {
		if strings.EqualFold(name, ModelID) {
			return true
		}
	}
	return false
}

// ChatModel returns the model a chat turn in mode must use: the Socratic
// model in Socratic mode, otherwise the selected one.
func ChatModel(mode, selected string, installed []string) (string, error) {
	if mode != Mode {
		return selected, nil
	}
	if !Installed(installed) {
		return "", ErrModelMissing
	}
	return ModelID, nil
}

// Status describes the downloadable Socratic model to the UI.
type Status struct {
	ID        string  `json:"id"`
	Published bool    `json:"published"`
	Installed bool    `json:"installed"`
	WeightGB  float64 `json:"weightGB"`
}

// StatusOf reports the model's state given the installed Ollama tags.
func StatusOf(installed []string) Status {
	return Status{ID: ModelID, Published: Published, Installed: Installed(installed), WeightGB: WeightGB}
}
