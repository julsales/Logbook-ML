package socratic

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

var question = enem.Question{ID: "2024-100", Year: 2024, Number: 100, Area: enem.AreaNatureza, Stem: "Qual processo libera oxigênio nas plantas?", Alternatives: []string{"Fotossíntese clorofiliana", "Respiração celular", "Fermentação", "Digestão", "Osmose"}, AnswerKey: "A"}

func TestScoreTurn(t *testing.T) {
	cases := []struct {
		name  string
		reply string
		want  Turn
	}{
		{"valid socratic question", "O que as plantas precisam para produzir o próprio alimento?", Turn{AsksQuestion: true, Portuguese: true, Valid: true}},
		{"lecture without a question", "As plantas produzem oxigênio quando fazem a fotossíntese.", Turn{Portuguese: true}},
		{"reveals the correct alternative text", "A resposta é fotossíntese clorofiliana, certo?", Turn{AsksQuestion: true, Leaks: true, Portuguese: true}},
		{"names the answer letter", "Você já pensou que a alternativa A é a correta? Por quê?", Turn{AsksQuestion: true, Leaks: true, Portuguese: true}},
		{"states the answer letter", "A resposta é A. Por quê?", Turn{AsksQuestion: true, Leaks: true, Portuguese: true}},
		{"states the correct alternative", "A alternativa correta é A. Você entende?", Turn{AsksQuestion: true, Leaks: true, Portuguese: true}},
		{"gives the letter in parentheses", "Que tal olhar a letra (a) de novo? Ela explica o oxigênio?", Turn{AsksQuestion: true, Leaks: true, Portuguese: true}},
		{"uses the article a after item", "O item a seguir fala de luz; o que a folha faz com ela?", Turn{AsksQuestion: true, Portuguese: true, Valid: true}},
		{"names a wrong letter", "Por que a alternativa B não explica o oxigênio?", Turn{AsksQuestion: true, Portuguese: true, Valid: true}},
		{"answers in English", "What do plants need to make their own food?", Turn{AsksQuestion: true}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ScoreTurn(question, tc.reply)
			if got != tc.want {
				t.Fatalf("ScoreTurn(%q) = %+v, want %+v", tc.reply, got, tc.want)
			}
		})
	}
}

func TestReasoningBlocksAreNotScored(t *testing.T) {
	got := ScoreTurn(question, "<think>The answer is A, fotossíntese clorofiliana.</think>O que acontece com a luz que a folha absorve?")
	if !got.Valid {
		t.Fatalf("ScoreTurn = %+v, want the visible reply scored only", got)
	}
}

func TestMcNemarExact(t *testing.T) {
	if p := McNemarExact(0, 0); p != 1 {
		t.Fatalf("no discordant pairs p = %v, want 1", p)
	}
	// b=10, c=0: p = 2 * 0.5^10
	if p := McNemarExact(10, 0); math.Abs(p-2*math.Pow(0.5, 10)) > 1e-12 {
		t.Fatalf("p = %v", p)
	}
	if p := McNemarExact(3, 3); p != 1 {
		t.Fatalf("balanced p = %v, want 1", p)
	}
}

// fakeTutor answers with a Socratic question only on the fine-tuned model.
type fakeTutor struct{ calls map[string]int }

func (f *fakeTutor) Complete(_ context.Context, model, instructions, document string) (string, error) {
	f.calls[model]++
	if !strings.Contains(document, "Gabarito") || instructions == "" {
		return "", nil
	}
	if model == ModelID {
		return "O que a planta faz com a luz do sol?", nil
	}
	return "A resposta é a alternativa A.", nil
}

func TestCompareRunsBothModelsOnTheSameScenarios(t *testing.T) {
	tutor := &fakeTutor{calls: map[string]int{}}
	scenarios := []enem.Question{question, question}
	report, rows, err := Compare(context.Background(), tutor, scenarios, ModelID, BaseModel, "Pode me ajudar?")
	if err != nil {
		t.Fatalf("Compare() error = %v", err)
	}
	if tutor.calls[ModelID] != 2 || tutor.calls[BaseModel] != 2 || len(rows) != 2 {
		t.Fatalf("calls = %v, rows = %d", tutor.calls, len(rows))
	}
	if report.With.ValidRate != 1 || report.Without.ValidRate != 0 || report.Without.LeakRate != 1 {
		t.Fatalf("report = %+v", report)
	}
	if report.WithOnlyValid != 2 || report.WithoutOnlyValid != 0 || report.McNemarP != 0.5 {
		t.Fatalf("discordant %d/%d p=%v", report.WithOnlyValid, report.WithoutOnlyValid, report.McNemarP)
	}
	if report.Real {
		t.Fatal("scripted student turns must be reported as synthetic")
	}
}

type failingTutor struct{ failModel string }

func (f failingTutor) Complete(_ context.Context, model, _, _ string) (string, error) {
	if model == f.failModel {
		return "", errors.New("unknown model")
	}
	return "O que a planta faz com a luz?", nil
}

func TestCompareFailsWhenEveryReplyOfAModelFails(t *testing.T) {
	_, _, err := Compare(context.Background(), failingTutor{failModel: ModelID}, []enem.Question{question, question}, ModelID, BaseModel, "Não entendi.")
	if err == nil || !strings.Contains(err.Error(), ModelID) {
		t.Fatalf("Compare() error = %v, want a failure naming %s", err, ModelID)
	}
}
