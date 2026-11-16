package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"time"

	"github.com/Logbook-Team/Logbook-ML/src/ml/enem"
	"github.com/Logbook-Team/Logbook-ML/src/ml/rageval"
	"logbook/internal/ai"
	"logbook/internal/chat"
	"logbook/internal/generalchat"
	"logbook/internal/rag"
)

const citationProtocol = "turn-reference-human-alignment-v2"

type ragEvalRun struct {
	ID                   string                  `json:"run_id"`
	Revision             string                  `json:"revision"`
	RanAt                string                  `json:"ran_at"`
	EmbedModel           string                  `json:"embedding_model"`
	ChatModel            string                  `json:"chat_model"`
	OutputLanguage       string                  `json:"output_language"`
	CorpusKind           string                  `json:"corpus_kind"`
	CitationProtocol     string                  `json:"citation_protocol"`
	Corpora              map[string]string       `json:"corpus_fingerprints"`
	CorpusSizes          map[string]int          `json:"corpus_sizes"`
	QueryFingerprint     string                  `json:"query_fingerprint"`
	PrepromptFingerprint string                  `json:"chat_preprompt_fingerprint"`
	ENEM                 rageval.RetrievalReport `json:"enem"`
	Chat                 rageval.RetrievalReport `json:"general_chat"`
	Answers              []rageval.Answer        `json:"answers"`
}

func (run ragEvalRun) fingerprint() string {
	run.ID = ""
	raw, _ := json.Marshal(run)
	return rageval.Fingerprint([]string{string(raw)})
}

func init() {
	register("rag-eval", "evaluate both retrieval corpora and prepare two human rating sheets (RF08)", runRAGEval)
	register("rag-score", "score two complete human RAG judgment sheets (RF08)", runRAGScore)
}

func chunkKey(hit rag.Hit) string {
	return hit.EvaluationKey
}
func chunkKeys(hits []rag.Hit) []string {
	ids := make([]string, 0, len(hits))
	for _, hit := range hits {
		ids = append(ids, chunkKey(hit))
	}
	return ids
}
func questionKeys(questions []enem.Question) []string {
	ids := make([]string, 0, len(questions))
	for _, q := range questions {
		ids = append(ids, q.ID)
	}
	return ids
}

type capturingRetriever struct {
	service *rag.Service
	hits    []rag.Hit
}

func (r *capturingRetriever) Retrieve(ctx context.Context, query string, limit int) ([]rag.Hit, error) {
	hits, err := r.service.Retrieve(ctx, query, limit)
	r.hits = hits
	return hits, err
}

func runRAGEval(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("rag-eval", flag.ContinueOnError)
	wsPath := workspaceFlag(fs)
	enemPath := fs.String("enem-queries", "docs/rag/enem-queries.template.jsonl", "human relevance JSONL (40 queries)")
	chatPath := fs.String("chat-queries", "docs/rag/chat-queries.template.jsonl", "human relevance JSONL (20 queries)")
	out := fs.String("out", "data/rag-eval", "new output directory; never overwritten")
	prepare := fs.Bool("prepare", false, "export corpus inventory and unjudged queries without calling the model")
	model := fs.String("model", "qwen3:1.7b", "installed chat model; never downloaded")
	revision := fs.String("revision", "", "tested Git commit for the experiment")
	corpusKind := fs.String("corpus-kind", "", "real, synthetic, or mixed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	enemCases, err := readEvalJSONL[rageval.Case](*enemPath)
	if err != nil {
		return err
	}
	chatCases, err := readEvalJSONL[rageval.Case](*chatPath)
	if err != nil {
		return err
	}
	if len(enemCases) != 40 || len(chatCases) != 20 {
		return errors.New("RF08 requires exactly 40 ENEM queries and 20 general-chat queries")
	}
	if !*prepare {
		if err := rageval.ValidateCases(enemCases); err != nil {
			return err
		}
		if err := rageval.ValidateCases(chatCases); err != nil {
			return err
		}
		if *revision == "" {
			return errors.New("-revision must identify the tested Git commit")
		}
		if *corpusKind != "real" && *corpusKind != "synthetic" && *corpusKind != "mixed" {
			return errors.New("-corpus-kind must mark real, synthetic, or mixed sources")
		}
		if err := ai.ValidateModelID(*model); err != nil {
			return err
		}
	}
	ws, err := openExperimentWorkspace(*wsPath)
	if err != nil {
		return err
	}
	defer ws.Close()
	provider := staticWorkspace{ws}
	client := newRAGEvalClient()
	enemService := enem.NewService(provider.DB, client, nil)
	ragService := rag.NewService(provider, nil)
	ragService.SetEmbedder(client)
	questions, err := enemService.EvaluationCorpus()
	if err != nil {
		return err
	}
	chunks, err := ragService.EvaluationCorpus()
	if err != nil {
		return err
	}
	if len(questions) == 0 || len(chunks) == 0 {
		return errors.New("import, index and embed both experiment corpora before evaluation")
	}
	identities := map[int64]string{}
	for _, chunk := range chunks {
		identities[chunk.ChunkID] = chunkKey(chunk)
	}
	var questionContent []string
	for _, q := range questions {
		raw, _ := json.Marshal(q)
		questionContent = append(questionContent, string(raw))
	}
	corpora := map[string]string{"enem": rageval.Fingerprint(questionContent), "chat": rageval.Fingerprint(chunkKeys(chunks))}
	if *prepare {
		return prepareRAGAnnotation(*out, enemCases, chatCases, questions, chunks, corpora, stdout)
	}
	for _, group := range []struct {
		cases       []rageval.Case
		fingerprint string
	}{{enemCases, corpora["enem"]}, {chatCases, corpora["chat"]}} {
		for _, c := range group.cases {
			if c.Corpus != group.fingerprint {
				return errors.New("annotation corpus differs; human review required")
			}
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	run := ragEvalRun{Revision: *revision, RanAt: time.Now().UTC().Format(time.RFC3339), EmbedModel: ai.EmbedModel, ChatModel: *model, CorpusKind: *corpusKind, CitationProtocol: citationProtocol, Corpora: corpora}
	// RF01 can be evaluated before #104 merges. When the language-aware client
	// is present, use its shared builder and freeze the preference for this run.
	if configured, ok := any(client).(interface{ ConfigureOutputLanguage(*sql.DB) (string, error) }); ok {
		run.OutputLanguage, err = configured.ConfigureOutputLanguage(ws.DB())
		if err != nil {
			return err
		}
	}
	run.CorpusSizes = map[string]int{"enem": len(questions), "chat": len(chunks)}
	raw, _ := json.Marshal(struct{ ENEM, Chat []rageval.Case }{enemCases, chatCases})
	run.QueryFingerprint = rageval.Fingerprint([]string{string(raw)})
	var preprompt string
	if err := ws.DB().QueryRow(`SELECT value FROM settings WHERE key='chat.preprompt'`).Scan(&preprompt); err != nil && !errors.Is(err, sql.ErrNoRows) {
		return errors.New("cannot snapshot chat configuration")
	}
	run.PrepromptFingerprint = rageval.Fingerprint([]string{preprompt})
	run.ENEM, err = rageval.Evaluate(ctx, enemCases, questionKeys(questions), func(ctx context.Context, query string) ([]string, error) {
		hits, err := enemService.RetrieveRanking(ctx, query, enem.Filter{})
		ids := make([]string, 0, len(hits))
		for _, hit := range hits {
			ids = append(ids, hit.Question.ID)
		}
		return ids, err
	})
	if err != nil {
		return err
	}
	run.Chat, err = rageval.Evaluate(ctx, chatCases, chunkKeys(chunks), func(ctx context.Context, query string) ([]string, error) {
		hits, err := ragService.RetrieveRanking(ctx, query)
		if err != nil {
			return nil, err
		}
		return retrievedChunkKeys(hits, identities)
	})
	if err != nil {
		return err
	}
	run.Answers, err = generateRAGAnswers(ctx, provider, ragService, client, *model, chatCases, identities)
	if err != nil {
		return err
	}
	run.ID = run.fingerprint()
	if err := newEvalDirectory(*out); err != nil {
		return err
	}
	if err := writeEvalJSON(filepath.Join(*out, "run.json"), run); err != nil {
		return err
	}
	for _, rater := range []string{"rater-a", "rater-b"} {
		if err := writeJudgmentCSV(filepath.Join(*out, rater+".csv"), rageval.JudgmentTemplate(run.ID, rater, run.Answers)); err != nil {
			return err
		}
	}
	_, err = fmt.Fprintf(stdout, "Run %s: ENEM Hit@8=%.4f MRR=%.4f; chat Hit@8=%.4f MRR=%.4f. Human judgment pending (%d answers).\n", run.ID, run.ENEM.HitAt8, run.ENEM.MRR, run.Chat.HitAt8, run.Chat.MRR, len(run.Answers))
	return err
}

func retrievedChunkKeys(hits []rag.Hit, identities map[int64]string) ([]string, error) {
	keys := make([]string, 0, len(hits))
	for _, hit := range hits {
		key := identities[hit.ChunkID]
		if key == "" {
			return nil, errors.New("retrieved chunk is absent from the frozen corpus")
		}
		keys = append(keys, key)
	}
	return keys, nil
}

func generateRAGAnswers(ctx context.Context, provider staticWorkspace, ragService *rag.Service, client *ai.ChatClient, model string, cases []rageval.Case, identities map[int64]string) ([]rageval.Answer, error) {
	answers := make([]rageval.Answer, 0, len(cases))
	capture := &capturingRetriever{service: ragService}
	service := generalchat.NewService(provider, capture, chat.ChatClientAdapter{Client: client}, nil)
	for _, c := range cases {
		requestCtx, cancel := context.WithTimeout(ctx, 2*time.Minute)
		message, err := service.Send(requestCtx, model, generalchat.ModeAsk, c.Query)
		cancel()
		if err != nil {
			return nil, errors.New("answer generation failed; incomplete evaluation withheld")
		}
		answer := rageval.Answer{ID: c.ID, Query: c.Query, Body: message.Body, DataKind: "synthetic", Cited: []string{}, Sources: []rageval.Source{}}
		byChunk := map[int64]string{}
		keys, err := retrievedChunkKeys(capture.hits, identities)
		if err != nil {
			return nil, err
		}
		for i, hit := range capture.hits {
			id := keys[i]
			byChunk[hit.ChunkID] = id
			answer.Sources = append(answer.Sources, rageval.Source{ID: id, Title: hit.Title, Text: hit.Text})
		}
		for _, citation := range message.Citations {
			id, ok := byChunk[citation.ChunkID]
			if !ok {
				return nil, errors.New("citation references uncaptured context")
			}
			answer.Cited = append(answer.Cited, id)
		}
		answers = append(answers, answer)
	}
	return answers, nil
}

var newRAGEvalClient = func() *ai.ChatClient { return &ai.ChatClient{} }

func prepareRAGAnnotation(out string, enemCases, chatCases []rageval.Case, questions []enem.Question, chunks []rag.Hit, corpora map[string]string, stdout io.Writer) error {
	if err := newEvalDirectory(out); err != nil {
		return err
	}
	for i := range enemCases {
		enemCases[i].Corpus = corpora["enem"]
		enemCases[i].Relevant = nil
		enemCases[i].Reviewed = false
		enemCases[i].JudgedBy = ""
	}
	for i := range chatCases {
		chatCases[i].Corpus = corpora["chat"]
		chatCases[i].Relevant = nil
		chatCases[i].Reviewed = false
		chatCases[i].JudgedBy = ""
	}
	if err := writeEvalJSONL(filepath.Join(out, "enem-queries.jsonl"), enemCases); err != nil {
		return err
	}
	if err := writeEvalJSONL(filepath.Join(out, "chat-queries.jsonl"), chatCases); err != nil {
		return err
	}
	if err := writeEvalJSONL(filepath.Join(out, "enem-corpus.jsonl"), questions); err != nil {
		return err
	}
	sources := make([]rageval.Source, 0, len(chunks))
	for _, hit := range chunks {
		sources = append(sources, rageval.Source{ID: chunkKey(hit), Title: hit.Title, Text: hit.Text})
	}
	if err := writeEvalJSONL(filepath.Join(out, "chat-corpus.jsonl"), sources); err != nil {
		return err
	}
	if err := writeEvalJSON(filepath.Join(out, "corpora.json"), corpora); err != nil {
		return err
	}
	_, err := fmt.Fprintln(stdout, "Annotation inventory prepared. Queries are unjudged; no academic metrics were computed.")
	return err
}

func runRAGScore(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("rag-score", flag.ContinueOnError)
	runPath := fs.String("run", "", "local run.json evidence bundle")
	aPath := fs.String("a", "", "first human sheet CSV or JSONL")
	bPath := fs.String("b", "", "second human sheet CSV or JSONL")
	out := fs.String("out", "data/rag-report.json", "new aggregate report file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *runPath == "" || *aPath == "" || *bPath == "" {
		return errors.New("-run, -a and -b are required")
	}
	var run ragEvalRun
	if err := readEvalJSON(*runPath, &run); err != nil {
		return err
	}
	if run.ID == "" || run.ID != run.fingerprint() {
		return errors.New("run evidence fingerprint differs")
	}
	if run.CitationProtocol != citationProtocol {
		return errors.New("citation protocol changed; generate a new evaluation run")
	}
	if len(run.Answers) != 20 || run.ENEM.Queries != 40 || run.Chat.Queries != 20 {
		return errors.New("incomplete RF08 experiment")
	}
	a, err := readJudgments(*aPath)
	if err != nil {
		return err
	}
	b, err := readJudgments(*bPath)
	if err != nil {
		return err
	}
	human, err := rageval.ScoreHuman(run.ID, run.Answers, a, b)
	if err != nil {
		return err
	}
	retrievalOK := run.ENEM.HitAt8 >= .8 && run.ENEM.MRR >= .5 && run.Chat.HitAt8 >= .8 && run.Chat.MRR >= .5
	meets := retrievalOK && human.Faithfulness >= .8 && human.CitationPrecision >= .8 && human.MeanRelevance >= 4 && human.Citations > 0
	report := struct {
		RunID            string                  `json:"run_id"`
		Revision         string                  `json:"revision"`
		EmbeddingModel   string                  `json:"embedding_model"`
		ChatModel        string                  `json:"chat_model"`
		OutputLanguage   string                  `json:"output_language"`
		CorpusKind       string                  `json:"corpus_kind"`
		Corpora          map[string]string       `json:"corpus_fingerprints"`
		CorpusSizes      map[string]int          `json:"corpus_sizes"`
		Queries          string                  `json:"query_fingerprint"`
		Preprompt        string                  `json:"chat_preprompt_fingerprint"`
		ENEM             rageval.RetrievalReport `json:"enem"`
		Chat             rageval.RetrievalReport `json:"general_chat"`
		Human            rageval.HumanReport     `json:"human"`
		TargetsMet       bool                    `json:"targets_met"`
		CitationProtocol string                  `json:"citation_protocol"`
	}{run.ID, run.Revision, run.EmbedModel, run.ChatModel, run.OutputLanguage, run.CorpusKind, run.Corpora, run.CorpusSizes, run.QueryFingerprint, run.PrepromptFingerprint, run.ENEM, run.Chat, human, meets, run.CitationProtocol + ": two humans independently align displayed turn-level references to verbatim answer claims and source excerpts. Precision measures reference support under human alignment, not model-produced inline citation accuracy or claim coverage. Unaligned references are unsupported; retrieved-only sources are excluded from the denominator."}
	if err := writeEvalJSON(*out, report); err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout, "Faithfulness=%.4f citation precision=%.4f mean relevance=%.4f; targets met=%s\n", human.Faithfulness, human.CitationPrecision, human.MeanRelevance, strconv.FormatBool(meets))
	return err
}
