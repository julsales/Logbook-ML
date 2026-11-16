package enem

import (
	"context"
	"fmt"
	"testing"
)

func TestEvaluationRankingIsNotCappedAtFifty(t *testing.T) {
	service, _, database := newService(t)
	db, err := database()
	if err != nil {
		t.Fatal(err)
	}
	var questions []Question
	for i := 1; i <= 55; i++ {
		questions = append(questions, Question{ID: fmt.Sprintf("q%d", i), Year: 2023, Number: i, Area: AreaHumanas, Stem: "energy", Alternatives: []string{"a", "b", "c", "d", "e"}, AnswerKey: "A"})
	}
	if err := newRepository(db).upsertQuestions(questions); err != nil {
		t.Fatal(err)
	}
	if _, err := service.EmbedMissing(context.Background()); err != nil {
		t.Fatal(err)
	}
	all, err := service.RetrieveRanking(context.Background(), "energy", Filter{})
	if err != nil {
		t.Fatal(err)
	}
	top, err := service.Retrieve(context.Background(), "energy", 8, Filter{})
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 55 || len(top) != 8 {
		t.Fatalf("ranking=%d top=%d", len(all), len(top))
	}
	for i := range top {
		if top[i].Question.ID != all[i].Question.ID {
			t.Fatal("evaluation changed production ranking")
		}
	}
}
