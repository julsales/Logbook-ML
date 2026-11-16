package rageval

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestRankingMetricsUseFullRankAndFirstRelevant(t *testing.T) {
	if Fingerprint([]string{"a", "b"}) == Fingerprint([]string{"a\x00b"}) {
		t.Fatal("fingerprint boundaries collide")
	}
	hit, rr, err := ScoreRanking([]string{"a", "b", "c", "d", "e", "f", "g", "h", "i"}, []string{"i"})
	if err != nil || hit != 0 || math.Abs(rr-1.0/9) > 1e-10 {
		t.Fatalf("rank9=%v,%v,%v", hit, rr, err)
	}
	hit, rr, err = ScoreRanking([]string{"a", "b", "c"}, []string{"b", "c"})
	if err != nil || hit != 1 || rr != .5 {
		t.Fatalf("multiple=%v,%v,%v", hit, rr, err)
	}
	if _, _, err = ScoreRanking([]string{"a", "a"}, []string{"b"}); err == nil {
		t.Fatal("duplicate ranking accepted")
	}
}
func TestEvaluationRequiresHumanLabelsBeforeRetrieval(t *testing.T) {
	called := false
	retrieve := func(context.Context, string) ([]string, error) { called = true; return []string{"a"}, nil }
	cases := []Case{{ID: "q", Query: "study", Relevant: []string{"a"}, DataKind: "synthetic"}}
	if _, err := Evaluate(context.Background(), cases, []string{"a"}, retrieve); err == nil || called {
		t.Fatal("unreviewed benchmark evaluated")
	}
	cases[0].Reviewed = true
	cases[0].JudgedBy = "rater-1"
	report, err := Evaluate(context.Background(), cases, []string{"a"}, retrieve)
	if err != nil || report.HitAt8 != 1 || report.MRR != 1 {
		t.Fatalf("evaluated=%+v,%v", report, err)
	}
	_, err = Evaluate(context.Background(), cases, []string{"a"}, func(context.Context, string) ([]string, error) { return nil, errors.New("failure") })
	if err == nil {
		t.Fatal("failed run published aggregate")
	}
}
