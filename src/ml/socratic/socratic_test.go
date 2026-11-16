package socratic

import (
	"errors"
	"testing"
)

func TestChatModelUsesTheSocraticModelOnlyInSocraticMode(t *testing.T) {
	installed := []string{"qwen3:8b", ModelID}
	got, err := ChatModel("socratic", "qwen3:8b", installed)
	if err != nil || got != ModelID {
		t.Fatalf("socratic mode = %q, %v; want the Socratic model", got, err)
	}
	got, err = ChatModel("ask", "qwen3:8b", installed)
	if err != nil || got != "qwen3:8b" {
		t.Fatalf("ask mode = %q, %v; want the selected model untouched", got, err)
	}
}

func TestSocraticModeNeedsTheDownloadedModel(t *testing.T) {
	_, err := ChatModel("socratic", "qwen3:8b", []string{"qwen3:8b"})
	if !errors.Is(err, ErrModelMissing) {
		t.Fatalf("error = %v, want ErrModelMissing", err)
	}
}

func TestInstalledMatchesOllamaTags(t *testing.T) {
	if !Installed([]string{ModelID}) {
		t.Fatal("exact tag not seen as installed")
	}
	if Installed([]string{BaseModel}) {
		t.Fatal("the base model must not count as the Socratic model")
	}
}
