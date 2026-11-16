package rageval

import "testing"

func TestHumanScoringRequiresTwoCompleteIndependentSheets(t *testing.T) {
	yes, no := true, false
	four, five := 4, 5
	answers := []Answer{{ID: "a", Body: "ATP stores energy.", Sources: []Source{{ID: "s", Text: "ATP stores energy."}}, Cited: []string{"s"}}}
	a := []Judgment{{RunID: "run", AnswerID: "a", Rater: "rater-a", Faithful: &yes, Relevance: &five, Citations: []CitationJudgment{{SourceID: "s", Sentence: "ATP stores energy.", Evidence: "ATP stores energy.", Supported: &yes}}}}
	b := []Judgment{{RunID: "run", AnswerID: "a", Rater: "rater-b", Faithful: &no, Relevance: &four, Citations: []CitationJudgment{{SourceID: "s", Sentence: "ATP stores energy.", Supported: &no}}}}
	score, err := ScoreHuman("run", answers, a, b)
	if err != nil || score.Faithfulness != 0 || score.CitationPrecision != .5 || score.MeanRelevance != 4.5 {
		t.Fatalf("score=%+v,%v", score, err)
	}
	b[0].Rater = "rater-a"
	if _, err := ScoreHuman("run", answers, a, b); err == nil {
		t.Fatal("same person accepted twice")
	}
	b[0].Rater = "rater-b"
	b[0].Faithful = nil
	if _, err := ScoreHuman("run", answers, a, b); err == nil {
		t.Fatal("incomplete sheet scored")
	}
	b[0].Faithful = &yes
	b[0].RunID = "another-run"
	if _, err := ScoreHuman("run", answers, a, b); err == nil {
		t.Fatal("stale annotations scored")
	}
}

func TestHumanScoringRejectsUncapturedAndDuplicateReferences(t *testing.T) {
	yes, five := true, 5
	for _, sources := range [][]Source{
		nil,
		{{ID: "s", Text: "ATP stores energy."}, {ID: "s", Text: "Another chunk."}},
	} {
		answer := Answer{ID: "a", Body: "ATP stores energy.", Sources: sources, Cited: []string{"s"}}
		a := []Judgment{{RunID: "run", AnswerID: "a", Rater: "a", Faithful: &yes, Relevance: &five, Citations: []CitationJudgment{{SourceID: "s", Sentence: answer.Body, Supported: &yes}}}}
		b := []Judgment{{RunID: "run", AnswerID: "a", Rater: "b", Faithful: &yes, Relevance: &five, Citations: a[0].Citations}}
		if _, err := ScoreHuman("run", []Answer{answer}, a, b); err == nil {
			t.Fatal("unsupported reference identity accepted as positive evidence")
		}
	}
}

func TestHumanScoringRequiresAnswerAlignmentAndSourceEvidence(t *testing.T) {
	yes, five := true, 5
	answer := Answer{ID: "a", Body: "ATP stores energy.", Sources: []Source{{ID: "s", Text: "Biology: ATP stores energy."}, {ID: "uncited", Text: "Other context."}}, Cited: []string{"s"}}
	for _, tc := range []struct {
		name, sentence, excerpt string
		wantError               bool
	}{
		{"complete evidence", answer.Body, "ATP stores energy.", false},
		{"missing source evidence", answer.Body, "", true},
		{"wrong source evidence", answer.Body, "invented source text", true},
		{"missing answer alignment", "", "ATP stores energy.", true},
		{"invented answer sentence", "A different claim.", "ATP stores energy.", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			citation := CitationJudgment{SourceID: "s", Sentence: tc.sentence, Evidence: tc.excerpt, Supported: &yes}
			a := []Judgment{{RunID: "run", AnswerID: "a", Rater: "a", Faithful: &yes, Relevance: &five, Citations: []CitationJudgment{citation}}}
			b := []Judgment{{RunID: "run", AnswerID: "a", Rater: "b", Faithful: &yes, Relevance: &five, Citations: []CitationJudgment{citation}}}
			score, err := ScoreHuman("run", []Answer{answer}, a, b)
			if (err != nil) != tc.wantError {
				t.Fatalf("score=%+v err=%v", score, err)
			}
			if err == nil && (score.RetrievedSources != 2 || score.Citations != 1 || score.AlignedReferences != 2) {
				t.Fatalf("retrieved, displayed, human-aligned references conflated: %+v", score)
			}
		})
	}
}
