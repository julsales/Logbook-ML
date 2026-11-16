package labeling

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/Logbook-Team/logbook-ml/src/ml/derived"
	"github.com/Logbook-Team/logbook-ml/src/ml/enem"
)

func fixtureItems(t *testing.T) []Item {
	t.Helper()
	base := enem.Question{ID: "2023-q1", Year: 2023, Area: enem.AreaNatureza, Stem: "Qual organela produz ATP?",
		Alternatives: []string{"a", "Mitocôndria", "c", "d", "e"}, AnswerKey: "B"}
	alternatives := []string{"Ribossomo", "Mitocôndria", "Lisossomo", "Núcleo", "Vacúolo"}
	pairs := []derived.Pair{
		{Question: "Q1?", Alternatives: alternatives, Key: "B", Answer: "Mitocôndria"},
		{Question: "Q2?", Alternatives: alternatives, Key: "A", Answer: "Ribossomo"},
		{Question: "Q3?", Alternatives: alternatives, Key: "E", Answer: "Vacúolo"},
	}
	gens := []derived.Generation{
		{BaseID: base.ID, Split: "dev", Model: "qwen3:4b", FormatValid: true, Pairs: pairs},
		{BaseID: base.ID, Split: "dev", Model: "qwen3:1.7b", FormatValid: true, Pairs: pairs},
		{BaseID: base.ID, Split: "dev", Model: "qwen3:1.7b", FormatValid: false},
	}
	items, err := BuildItems(gens, map[string]enem.Question{base.ID: base})
	if err != nil {
		t.Fatalf("BuildItems() error = %v", err)
	}
	return items
}

func TestBuildItemsExpandsValidGenerationsWithOpaqueIDs(t *testing.T) {
	items := fixtureItems(t)
	if len(items) != 6 {
		t.Fatalf("len(items) = %d, want 6", len(items))
	}
	seen := map[string]bool{}
	for _, item := range items {
		if seen[item.ItemID] || strings.Contains(item.ItemID, "qwen") {
			t.Fatalf("item id %q is duplicated or reveals the model", item.ItemID)
		}
		seen[item.ItemID] = true
	}
	if items[0].Key != "B) Mitocôndria" || items[0].Area != "natureza" || items[0].Year != 2023 {
		t.Fatalf("item = %+v", items[0])
	}
	if _, err := BuildItems([]derived.Generation{{BaseID: "missing", FormatValid: true, Pairs: []derived.Pair{{}}}}, nil); err == nil {
		t.Fatal("BuildItems(unknown base) error = nil")
	}
}

func TestSheetShowsDerivedAlternativesAndMarkedAnswer(t *testing.T) {
	items := fixtureItems(t)
	if items[1].Key != "B) Mitocôndria" || items[1].DerivedKey != "A" || len(items[1].Alternatives) != 5 {
		t.Fatalf("item = %+v, want base key, derived key A and five alternatives", items[1])
	}
	var buf bytes.Buffer
	if err := WriteSheet(&buf, items[:1], 1); err != nil {
		t.Fatal(err)
	}
	rows, err := csv.NewReader(strings.NewReader(buf.String())).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	column := map[string]int{}
	for i, name := range rows[0] {
		column[name] = i
	}
	row := rows[1]
	if got := row[column["alternativas_derivadas"]]; got != "A) Ribossomo\nB) Mitocôndria\nC) Lisossomo\nD) Núcleo\nE) Vacúolo" {
		t.Fatalf("alternativas_derivadas = %q", got)
	}
	if got := row[column["resposta_derivada"]]; got != "B) Mitocôndria" {
		t.Fatalf("resposta_derivada = %q, want the marked alternative with its letter", got)
	}
}

func TestSheetIsBlindAndRoundTrips(t *testing.T) {
	items := fixtureItems(t)
	var buf bytes.Buffer
	if err := WriteSheet(&buf, items, 1); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(buf.String(), "qwen") || strings.Contains(buf.String(), "dev") {
		t.Fatal("sheet leaks model or split")
	}
	if _, err := ReadSheet(strings.NewReader(buf.String())); !errors.Is(err, ErrIncomplete) {
		t.Fatalf("ReadSheet(blank) error = %v, want ErrIncomplete", err)
	}

	filled := strings.Builder{}
	for i, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		if i == 0 {
			filled.WriteString(line + "\n")
			continue
		}
		filled.WriteString(strings.TrimSuffix(line, ",,,,") + ",sim,1,s,não\n")
	}
	labels, err := ReadSheet(strings.NewReader(filled.String()))
	if err != nil {
		t.Fatalf("ReadSheet(filled) error = %v", err)
	}
	if len(labels) != 6 || labels[0].Valid() {
		t.Fatalf("labels = %+v, want 6 invalid labels (resposta_unica = não)", labels)
	}
}

func TestReadSheetRejectsPartialRowsAndBadValues(t *testing.T) {
	header := "item_id,questao_base,gabarito,pergunta_derivada,resposta_derivada,consistente_gabarito,mesmo_conteudo,independente,resposta_unica\n"
	if _, err := ReadSheet(strings.NewReader(header + "x,b,g,p,r,1,1,,1\n")); err == nil || !strings.Contains(err.Error(), "partially") {
		t.Fatalf("partial row error = %v", err)
	}
	if _, err := ReadSheet(strings.NewReader(header + "x,b,g,p,r,1,1,talvez,1\n")); err == nil {
		t.Fatal("bad value error = nil")
	}
	if _, err := ReadSheet(strings.NewReader("id,foo\n")); err == nil {
		t.Fatal("bad header error = nil")
	}
}

func repeat(n int, a, b bool) ([]bool, []bool) {
	var x, y []bool
	for i := 0; i < n; i++ {
		x, y = append(x, a), append(y, b)
	}
	return x, y
}

func TestCohenKappaMatchesTextbookExample(t *testing.T) {
	var a, b []bool
	for _, cell := range []struct {
		n    int
		a, b bool
	}{{20, true, true}, {5, true, false}, {10, false, true}, {15, false, false}} {
		x, y := repeat(cell.n, cell.a, cell.b)
		a, b = append(a, x...), append(b, y...)
	}
	kappa, err := CohenKappa(a, b)
	if err != nil || math.Abs(kappa-0.4) > 1e-9 {
		t.Fatalf("CohenKappa = %v, %v; want 0.4", kappa, err)
	}
	if _, err := CohenKappa([]bool{true, true}, []bool{true, true}); !errors.Is(err, ErrKappaUndefined) {
		t.Fatalf("constant agreement error = %v, want ErrKappaUndefined", err)
	}
	if _, err := CohenKappa(nil, nil); err == nil {
		t.Fatal("empty kappa error = nil")
	}
	if _, err := CohenKappa([]bool{true}, nil); err == nil {
		t.Fatal("length mismatch error = nil")
	}
}

func all(v bool) []bool { return []bool{v, v, v, v} }

func TestCompareAndMergeWithAdjudication(t *testing.T) {
	a := []Label{{"i1", all(true)}, {"i2", all(false)}, {"i3", all(true)}, {"i4", all(false)}}
	b := []Label{{"i1", all(true)}, {"i2", all(false)}, {"i3", []bool{true, true, true, false}}, {"i4", all(false)}}
	agreement, err := Compare(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Compare(a, []Label{{ItemID: "unmatched", Criteria: all(true)}}); err == nil {
		t.Fatal("Compare(empty intersection) error = nil")
	}
	if agreement.Paired != 4 || len(agreement.Disagreements) != 1 || agreement.Disagreements[0] != "i3" || agreement.MeetsTarget {
		t.Fatalf("agreement = %+v", agreement)
	}
	if k := agreement.CriteriaKappa["consistente_gabarito"]; k == nil || *k != 1 {
		t.Fatalf("criteria kappa = %+v", agreement.CriteriaKappa)
	}

	items := []Item{{ItemID: "i1"}, {ItemID: "i2"}, {ItemID: "i3"}, {ItemID: "i4"}}
	if _, err := Merge(items, a, b, nil); err == nil || !strings.Contains(err.Error(), "adjudication") {
		t.Fatalf("Merge without adjudication error = %v", err)
	}
	merged, err := Merge(items, a, b, map[string]bool{"i3": false})
	if err != nil {
		t.Fatal(err)
	}
	if len(merged) != 4 || merged[2].Valid || !merged[2].Adjudicate || !merged[0].Valid || !merged[0].Synthetic {
		t.Fatalf("merged = %+v", merged)
	}
	if _, err := Merge(append(items, Item{ItemID: "i5"}), a, b, map[string]bool{"i3": false}); err == nil {
		t.Fatal("Merge with unlabelled item error = nil")
	}
}

func TestCompareKeepsUndefinedKappaOutOfTheTargetDecision(t *testing.T) {
	for _, constant := range []bool{true, false} {
		t.Run(fmt.Sprintf("all-%t", constant), func(t *testing.T) {
			a := make([]Label, 60)
			b := make([]Label, 60)
			for i := range a {
				a[i] = Label{ItemID: fmt.Sprintf("pilot-%02d", i), Criteria: all(constant)}
				b[i] = a[i]
			}
			agreement, err := Compare(a, b)
			if err != nil {
				t.Fatal(err)
			}
			if agreement.Paired != 60 || agreement.Kappa != nil || agreement.MeetsTarget {
				t.Fatalf("agreement = %+v", agreement)
			}
			for _, name := range Criteria {
				if agreement.CriteriaKappa[name] != nil {
					t.Fatalf("constant criterion %s kappa = %v, want undefined", name, agreement.CriteriaKappa[name])
				}
			}
		})
	}
}

func TestCompareReportsDefinedMetricAlongsideUndefinedCriterion(t *testing.T) {
	validFalse := []bool{true, true, true, false}
	validTrue := all(true)
	invalidFalse := []bool{true, true, false, false}
	var a, b []Label
	for i := 0; i < 20; i++ {
		a = append(a, Label{ItemID: fmt.Sprintf("tt-%02d", i), Criteria: validTrue})
		b = append(b, a[len(a)-1])
	}
	for i := 0; i < 5; i++ {
		a = append(a, Label{ItemID: fmt.Sprintf("tf-%02d", i), Criteria: validTrue})
		b = append(b, Label{ItemID: a[len(a)-1].ItemID, Criteria: validFalse})
	}
	for i := 0; i < 10; i++ {
		a = append(a, Label{ItemID: fmt.Sprintf("ft-%02d", i), Criteria: validFalse})
		b = append(b, Label{ItemID: a[len(a)-1].ItemID, Criteria: validTrue})
	}
	for i := 0; i < 15; i++ {
		a = append(a, Label{ItemID: fmt.Sprintf("ff-%02d", i), Criteria: invalidFalse})
		b = append(b, a[len(a)-1])
	}
	agreement, err := Compare(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if agreement.Kappa == nil || math.Abs(*agreement.Kappa-0.4) > 1e-9 || agreement.MeetsTarget {
		t.Fatalf("overall kappa = %v, meets target %t; want 0.4, false", agreement.Kappa, agreement.MeetsTarget)
	}
	if agreement.CriteriaKappa["consistente_gabarito"] != nil {
		t.Fatalf("constant criterion kappa = %v, want undefined", agreement.CriteriaKappa["consistente_gabarito"])
	}
	if k := agreement.CriteriaKappa["independente"]; k == nil || *k != 1 {
		t.Fatalf("defined criterion kappa = %v, want 1", k)
	}
}

func TestPilotSampleDrawsAcrossTheWholeItemList(t *testing.T) {
	items := make([]Item, 100)
	for i := range items {
		items[i] = Item{ItemID: fmt.Sprintf("item-%03d", i), Index: i}
	}
	pilot := PilotSample(items, 20, 7)
	if len(pilot) != 20 {
		t.Fatalf("pilot size = %d, want 20", len(pilot))
	}
	seen := map[string]bool{}
	beyondPrefix := false
	for _, item := range pilot {
		if seen[item.ItemID] {
			t.Fatalf("pilot repeats %s", item.ItemID)
		}
		seen[item.ItemID] = true
		if item.Index >= 20 {
			beyondPrefix = true
		}
	}
	if !beyondPrefix {
		t.Fatal("pilot is just the first items, so it covers a single model and the first base questions")
	}
	again := PilotSample(items, 20, 7)
	for i := range pilot {
		if pilot[i].ItemID != again[i].ItemID {
			t.Fatal("same seed must give both annotators the same pilot items")
		}
	}
	if got := PilotSample(items[:5], 20, 7); len(got) != 5 {
		t.Fatalf("pilot larger than the list = %d items, want 5", len(got))
	}
	if items[0].ItemID != "item-000" || items[99].ItemID != "item-099" {
		t.Fatal("PilotSample must not reorder its input")
	}
}
