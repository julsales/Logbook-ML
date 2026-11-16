package main

import (
	"os"
	"path/filepath"
	"testing"
)

// A workspace folder moved as a whole (ml/experiments -> data) must keep
// working: its files folder follows the database instead of the old path.
func TestOpenExperimentWorkspaceFollowsMovedFolder(t *testing.T) {
	root := t.TempDir()
	oldDir, newDir := filepath.Join(root, "experiments"), filepath.Join(root, "data")
	ws, err := openExperimentWorkspace(filepath.Join(oldDir, "workspace.sqlite3"))
	if err != nil {
		t.Fatal(err)
	}
	if err := ws.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(oldDir, newDir); err != nil {
		t.Fatal(err)
	}

	ws, err = openExperimentWorkspace(filepath.Join(newDir, "workspace.sqlite3"))
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	meta, err := ws.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	want, _ := filepath.EvalSymlinks(filepath.Join(newDir, "files"))
	got, _ := filepath.EvalSymlinks(meta.FilesPath)
	if got != want {
		t.Fatalf("files path = %q, want %q", meta.FilesPath, want)
	}
}
