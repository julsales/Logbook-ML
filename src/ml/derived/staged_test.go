package derived

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/Logbook-Team/Logbook-ML/src/ml/enem"
)

func TestEvalComputesArithmeticAndRejectsAnythingElse(t *testing.T) {
	for expr, want := range map[string]float64{"2750000/500": 5500, "(2500000 / 6000) * 1.2": 500, "1500*0.2": 300, "-2+3*4": 10} {
		got, err := Eval(expr)
		if err != nil || got != want {
			t.Errorf("Eval(%q) = %v, %v; want %v", expr, got, err, want)
		}
	}
	for _, expr := range []string{"", "2/0", "os.exit(1)", "2**3", "(1+2", "1e9", "3 x 4"} {
		if _, err := Eval(expr); err == nil {
			t.Errorf("Eval(%q) error = nil", expr)
		}
	}
}

func TestNumericDistractorsAreDistinctWrongAndShareTheUnit(t *testing.T) {
	got := NumericDistractors("2750000/500", 5500, "litros por minuto")
	if len(got) != 4 {
		t.Fatalf("len = %d, want 4: %v", len(got), got)
	}
	seen := map[string]bool{}
	for _, d := range got {
		if seen[d] || d == "5500 litros por minuto" || !strings.HasSuffix(d, " litros por minuto") {
			t.Fatalf("distractors = %v: want 4 distinct wrong values with the unit", got)
		}
		seen[d] = true
	}
	// 416,67 must not sit next to a rounded 417: values within 2% are dropped.
	for _, d := range NumericDistractors("2500000/6000", 2500000.0/6000, "minutos") {
		if d == "417 minutos" || d == "416 minutos" {
			t.Fatalf("distractor %q is a rounding of the key", d)
		}
	}
}

// stagedCompleter answers each stage by its instructions.
type stagedCompleter struct {
	questions, distractors string
	solve                  func(document string) string
	calls                  []bool // think flag per call
}

func (s *stagedCompleter) CompleteJSON(_ context.Context, _, instructions, document string, _ any, think bool) (string, error) {
	s.calls = append(s.calls, think)
	switch instructions {
	case stagedQuestionInstructions:
		return s.questions, nil
	case stagedDistractorInstructions:
		return s.distractors, nil
	default:
		return s.solve(document), nil
	}
}

// solveCorrectly finds the line of the true answer in the rendered item.
func solveCorrectly(answers ...string) func(string) string {
	return func(document string) string {
		for _, line := range strings.Split(document, "\n") {
			for _, a := range answers {
				if len(line) > 3 && line[3:] == a {
					return `{"letra":"` + line[:1] + `","mais_de_uma_correta":false}`
				}
			}
		}
		return `{"letra":"A","mais_de_uma_correta":true}`
	}
}

const stagedQuestions = `[
 {"habilidade":"inferência","comando":"Em que organela ocorre a respiração celular aeróbica?","resposta":"mitocôndria","trecho":"Qual organela produz ATP","justificativa":"É onde ocorre o ciclo de Krebs.","expressao":"","unidade":""},
 {"habilidade":"outra grandeza","comando":"Uma piscina de 2.750.000 litros enche em 500 minutos. Qual a vazão?","resposta":"5000","trecho":"","justificativa":"Divide o volume pelo tempo.","expressao":"2750000/500","unidade":"litros por minuto"},
 {"habilidade":"conceito","comando":"Que organela sintetiza proteínas?","resposta":"Ribossomo","trecho":"organela produz ATP","justificativa":"Traduz o RNA mensageiro.","expressao":"","unidade":""}]`

const stagedDistractorsOK = `[
 {"distratores":["Complexo de Golgi","Centrossomo","Parede celular","Membrana plasmática"]},
 {"distratores":["1","2","3","4"]},
 {"distratores":["Centríolo","Peroxissomo","Cloroplasto","Retículo liso"]}]`

func TestStagedGenerateBuildsKeyByConstructionAndUsesTheCalculator(t *testing.T) {
	completer := &stagedCompleter{questions: stagedQuestions, distractors: stagedDistractorsOK,
		solve: solveCorrectly("Mitocôndria.", "5500 litros por minuto", "Ribossomo.")}
	got, err := StagedGenerator{Completer: completer}.Generate(context.Background(), baseQuestion("2023-q1", enem.AreaNatureza, 2023), SplitDev, "qwen3:4b")
	if err != nil {
		t.Fatal(err)
	}
	if !got.FormatValid || len(got.Pairs) != 3 || len(got.Rejected) != 0 || !got.Synthetic {
		t.Fatalf("generation = %+v", got)
	}
	for _, p := range got.Pairs {
		if p.Alternatives[strings.Index("ABCDE", p.Key)] != p.Answer || len(p.Alternatives) != 5 || p.Context == "" {
			t.Fatalf("pair %+v: key does not point at the answer", p)
		}
	}
	vazao := got.Pairs[1]
	if vazao.Answer != "5500 litros por minuto" || !vazao.Signals.Computed {
		t.Fatalf("calculator answer = %+v, want 5500 litros por minuto computed (model said 5000)", vazao)
	}
	for _, a := range vazao.Alternatives {
		if !strings.HasSuffix(a, "litros por minuto") {
			t.Fatalf("numeric alternatives %v: want code-made distractors with the unit", vazao.Alternatives)
		}
	}
	for _, think := range completer.calls {
		if !think {
			t.Fatal("staged calls must keep the model's reasoning on")
		}
	}
	again, _ := StagedGenerator{Completer: completer}.Generate(context.Background(), baseQuestion("2023-q1", enem.AreaNatureza, 2023), SplitDev, "qwen3:4b")
	if again.Pairs[0].Key != got.Pairs[0].Key {
		t.Fatal("shuffle is not reproducible")
	}
}

func TestStagedGenerateDiscardsBrokenItemsAndKeepsThemForAnalysis(t *testing.T) {
	repeated := `[
 {"distratores":["Complexo de Golgi","Complexo de Golgi","Centrossomo","Parede celular"]},
 {"distratores":["1","2","3","4"]},
 {"distratores":["Centrossomo","Peroxissomo","Cloroplasto","Retículo liso"]}]`
	completer := &stagedCompleter{questions: stagedQuestions, distractors: repeated,
		solve: solveCorrectly("5500 litros por minuto")}
	got, err := StagedGenerator{Completer: completer}.Generate(context.Background(), baseQuestion("2023-q1", enem.AreaNatureza, 2023), SplitDev, "qwen3:4b")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Pairs) != 1 || len(got.Rejected) != 2 {
		t.Fatalf("kept %d, rejected %d; want 1 and 2", len(got.Pairs), len(got.Rejected))
	}
	reasons := got.Rejected[0].Reason + " | " + got.Rejected[1].Reason
	if !strings.Contains(reasons, "repeated alternative") || !strings.Contains(reasons, "another question") {
		t.Fatalf("reasons = %q", reasons)
	}
	raw, _ := json.Marshal(got)
	if !strings.Contains(string(raw), `"rejected"`) {
		t.Fatal("rejected items are not serialized")
	}
}

func TestStagedGenerateRejectsItemsTheSelfCheckDisputes(t *testing.T) {
	completer := &stagedCompleter{questions: stagedQuestions, distractors: stagedDistractorsOK,
		solve: func(string) string { return `{"letra":"A","mais_de_uma_correta":true}` }}
	got, _ := StagedGenerator{Completer: completer}.Generate(context.Background(), baseQuestion("2023-q1", enem.AreaNatureza, 2023), SplitDev, "qwen3:4b")
	if len(got.Pairs) != 0 || len(got.Rejected) != 3 || got.Rejected[0].Signals.SolverPick != "A" {
		t.Fatalf("generation = %+v, want all three rejected with the solver's pick recorded", got)
	}
}

func TestStagedGenerateRecordsFormatFailures(t *testing.T) {
	completer := &stagedCompleter{questions: `[{"pergunta":"só uma"}]`}
	got, err := StagedGenerator{Completer: completer}.Generate(context.Background(), baseQuestion("q", enem.AreaNatureza, 2023), SplitDev, "qwen3:4b")
	if err != nil || got.FormatValid || got.FormatError == "" {
		t.Fatalf("Generate(bad format) = %+v, %v", got, err)
	}
}

func TestSplitStemQuoteInAndStyle(t *testing.T) {
	support, command := SplitStem("Texto I\nO Marabaixo é uma expressão cultural do Amapá.\nA manifestação exerce função de")
	if command != "A manifestação exerce função de" || !strings.HasPrefix(support, "Texto I") {
		t.Fatalf("SplitStem = %q / %q", support, command)
	}
	if !QuoteIn("é uma EXPRESSÃO cultural", support) || QuoteIn("expressão cultural", support) || QuoteIn("uma dança do mar", support) {
		t.Fatal("QuoteIn must match 3+ words in order, folded, and nothing else")
	}
	if got := StyleAlternative("  ressignificar episódios"); got != "Ressignificar episódios." {
		t.Fatalf("StyleAlternative = %q", got)
	}
	if got := StyleAlternative("5500 litros por minuto"); got != "5500 litros por minuto" {
		t.Fatalf("numbers keep their form: %q", got)
	}
}

func TestStagedGenerateRejectsAnswersWithoutTheirPassage(t *testing.T) {
	invented := strings.Replace(stagedQuestions, `"trecho":"Qual organela produz ATP"`, `"trecho":"uma frase que não existe no texto"`, 1)
	completer := &stagedCompleter{questions: invented, distractors: stagedDistractorsOK,
		solve: solveCorrectly("Mitocôndria.", "5500 litros por minuto", "Ribossomo.")}
	got, _ := StagedGenerator{Completer: completer}.Generate(context.Background(), baseQuestion("2023-q1", enem.AreaNatureza, 2023), SplitDev, "qwen3:4b")
	if len(got.Rejected) != 1 || got.Rejected[0].Reason != "cited passage is not in the support text" {
		t.Fatalf("rejected = %+v", got.Rejected)
	}
}
