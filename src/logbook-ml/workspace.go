package main

import (
	"database/sql"
	"flag"
	"os"
	"path/filepath"

	"logbook/internal/workspace"
)

const defaultExperimentWorkspace = "data/workspace.sqlite3"

// staticWorkspace adapts an opened workspace to the services' provider shape.
type staticWorkspace struct{ ws *workspace.Workspace }

func (p staticWorkspace) Current() (*workspace.Workspace, error) { return p.ws, nil }

// DB is the workspace database in the shape enem.Service asks for (enem.Database).
func (p staticWorkspace) DB() (*sql.DB, error) { return p.ws.DB(), nil }

func workspaceFlag(fs *flag.FlagSet) *string {
	return fs.String("workspace", defaultExperimentWorkspace, "experiment workspace SQLite file (created if missing)")
}

// openExperimentWorkspace opens or creates a workspace dedicated to ML
// experiments so offline runs never touch the student's real workspace. Its
// files folder always sits next to the database and is saved again on every
// open, so a moved experiments folder keeps working.
func openExperimentWorkspace(path string) (*workspace.Workspace, error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	return workspace.CreateWorkspaceWithFilesDir(path, "ML experiments", filepath.Join(dir, "files"))
}
