package enem

import (
	"errors"
	"strings"
	"testing"
)

const sampleJSONL = `{"id":"questao_10","exam":"2023","IU":false,"ledor":false,"question":"Qual figura de linguagem?","alternatives":["a","b","c","d","e"],"label":"B","figures":[]}
{"id":"questao_50","exam":"2023","IU":true,"ledor":false,"question":"Observe o mapa [[placeholder]]","alternatives":["a","b","c","d","e"],"label":"A","figures":["x.png"]}
{"id":"questao_95","exam":"2023","IU":false,"ledor":true,"question":"Também na versão ledor","alternatives":["a","b","c","d","e"],"label":"C","figures":[]}

{"id":"questao_140","exam":2023,"question":"Quanto é 2+2?","alternatives":["1","2","3","4","5"],"label":"d"}
{"id":"questao_100","exam":"2023","question":"Sem gabarito","alternatives":["a","b","c","d","e"],"label":"Z"}
{"id":"questao_101","exam":"2023","question":"Poucas alternativas","alternatives":["a","b"],"label":"A"}
`

func TestParseJSONLKeepsOnlyTextOnlyValidQuestions(t *testing.T) {
	questions, stats, err := ParseJSONL(strings.NewReader(sampleJSONL), 0)
	if err != nil {
		t.Fatalf("ParseJSONL() error = %v", err)
	}
	want := ParseStats{Read: 6, Kept: 3, SkippedImage: 1, Invalid: 2}
	if stats != want {
		t.Fatalf("stats = %+v, want %+v", stats, want)
	}
	if len(questions) != 3 {
		t.Fatalf("len(questions) = %d, want 3", len(questions))
	}

	first := questions[0]
	if first.ID != "2023-questao_10" || first.Year != 2023 || first.Number != 10 || first.Area != AreaLinguagens {
		t.Fatalf("first = %+v", first)
	}
	if ledor := questions[1]; ledor.ID != "2023-questao_95" {
		t.Fatalf("questions[1] = %+v, want the ledor-flagged questao_95 kept", ledor)
	}
	second := questions[2]
	if second.Area != AreaMatematica || second.AnswerKey != "D" {
		t.Fatalf("second = %+v, want matematica with key D", second)
	}
	if got, _ := second.CorrectAlternative(); got != "4" {
		t.Fatalf("CorrectAlternative() = %q, want 4", got)
	}
}

func TestParseJSONLUsesDefaultYearAndExplicitArea(t *testing.T) {
	line := `{"id":"q7","area":"Ciências Humanas e suas Tecnologias","question":"Pergunta","alternatives":["a","b","c","d","e"],"label":"E"}`
	questions, _, err := ParseJSONL(strings.NewReader(line), 2024)
	if err != nil {
		t.Fatalf("ParseJSONL() error = %v", err)
	}
	if questions[0].Year != 2024 || questions[0].Area != AreaHumanas {
		t.Fatalf("question = %+v, want 2024 humanas", questions[0])
	}
}

func TestParseJSONLRejectsMalformedAndEmptyFiles(t *testing.T) {
	if _, _, err := ParseJSONL(strings.NewReader("{not json"), 2024); err == nil {
		t.Fatal("ParseJSONL(malformed) error = nil")
	}
	onlyImages := `{"id":"questao_1","exam":"2022","IU":true,"question":"x","alternatives":["a","b","c","d","e"],"label":"A"}`
	if _, _, err := ParseJSONL(strings.NewReader(onlyImages), 0); !errors.Is(err, ErrNoQuestions) {
		t.Fatalf("ParseJSONL(only images) error = %v, want ErrNoQuestions", err)
	}
}

func TestAreaForNumberFollowsENEMLayout(t *testing.T) {
	cases := map[int]Area{1: AreaLinguagens, 45: AreaLinguagens, 46: AreaHumanas, 90: AreaHumanas, 91: AreaNatureza, 135: AreaNatureza, 136: AreaMatematica, 180: AreaMatematica}
	for number, want := range cases {
		if got, ok := AreaForNumber(number); !ok || got != want {
			t.Fatalf("AreaForNumber(%d) = %q, %v; want %q", number, got, ok, want)
		}
	}
	for _, number := range []int{0, 181} {
		if _, ok := AreaForNumber(number); ok {
			t.Fatalf("AreaForNumber(%d) ok = true, want false", number)
		}
	}
}

func TestEmbeddingTextIncludesLetteredAlternatives(t *testing.T) {
	q := Question{Stem: " Enunciado ", Alternatives: []string{"um", "dois", "três", "quatro", "cinco"}}
	got := q.EmbeddingText()
	if !strings.HasPrefix(got, "Enunciado\nA) um\nB) dois") || !strings.HasSuffix(got, "E) cinco") {
		t.Fatalf("EmbeddingText() = %q", got)
	}
}

func TestParseAreaAcceptsOfficialLabels(t *testing.T) {
	cases := map[string]Area{
		"Linguagens, Códigos e suas Tecnologias":  AreaLinguagens,
		"Ciências Humanas e suas Tecnologias":     AreaHumanas,
		"Ciências da Natureza e suas Tecnologias": AreaNatureza,
		"Matemática e suas Tecnologias":           AreaMatematica,
		"matematica":                              AreaMatematica,
	}
	for raw, want := range cases {
		if got, ok := ParseArea(raw); !ok || got != want {
			t.Fatalf("ParseArea(%q) = %q, %v; want %q", raw, got, ok, want)
		}
	}
	if _, ok := ParseArea("artes"); ok {
		t.Fatal(`ParseArea("artes") ok = true`)
	}
}

func TestParseJSONLSkipsImagePlaceholdersInAlternatives(t *testing.T) {
	lines := `{"id":"questao_10","exam":"2023","question":"Qual gráfico?","alternatives":["![](graph.png)","b","c","d","e"],"label":"A"}
{"id":"questao_11","exam":"2023","question":"Qual mapa?","alternatives":["a","[[placeholder]]","c","d","e"],"label":"B"}
{"id":"questao_12","exam":"2023","question":"Texto puro","alternatives":["a","b","c","d","e"],"label":"C"}`
	questions, stats, err := ParseJSONL(strings.NewReader(lines), 0)
	if err != nil {
		t.Fatalf("ParseJSONL() error = %v", err)
	}
	if stats.SkippedImage != 2 || len(questions) != 1 || questions[0].Number != 12 {
		t.Fatalf("stats = %+v, questions = %+v; want only questao_12 kept", stats, questions)
	}
}
