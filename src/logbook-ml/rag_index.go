package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"

	"logbook/internal/ingest"
	"logbook/internal/notes"
	"logbook/internal/rag"
)

func init() {
	register("rag-index", "import curated Markdown and embed the experiment's general-chat corpus", runRAGIndex)
}
func runRAGIndex(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("rag-index", flag.ContinueOnError)
	path := workspaceFlag(fs)
	dir := fs.String("dir", "", "curated Markdown folder to import; omit to reindex existing experiment notes")
	if err := fs.Parse(args); err != nil {
		return err
	}
	ws, err := openExperimentWorkspace(*path)
	if err != nil {
		return err
	}
	defer ws.Close()
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	provider := staticWorkspace{ws}
	noteService := notes.NewService(provider)
	if *dir != "" {
		if _, err := ingest.NewService(noteService, provider).ImportDirectoryContext(ctx, *dir, nil); err != nil {
			return errors.New("curated corpus import failed")
		}
	}
	summaries, err := noteService.List()
	if err != nil {
		return err
	}
	service := rag.NewService(provider, nil)
	service.SetEmbedder(newRAGEvalClient())
	for _, summary := range summaries {
		if err := ctx.Err(); err != nil {
			return err
		}
		note, err := noteService.Get(summary.ID)
		if err != nil {
			return err
		}
		if err := service.IndexNote(note); err != nil {
			return err
		}
		if err := service.EmbedNote(ctx, note.ID); err != nil {
			return errors.New("corpus embedding failed")
		}
	}
	_, err = fmt.Fprintf(stdout, "Indexed %d experiment notes.\n", len(summaries))
	return err
}
