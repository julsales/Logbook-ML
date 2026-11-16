package validity

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func TestAveragePrecisionMatchesScikitLearnExample(t *testing.T) {
	truth := []bool{false, false, true, true}
	proba := []float64{0.1, 0.4, 0.35, 0.8}
	if got := AveragePrecision(truth, proba); math.Abs(got-0.8333333333) > 1e-6 {
		t.Fatalf("AveragePrecision = %v, want 0.8333", got)
	}
	if got := AveragePrecision([]bool{false}, []float64{0.3}); got != 0 {
		t.Fatalf("AveragePrecision(no positives) = %v", got)
	}
}

func TestScoreComputesInvalidClassMetricsAndBrier(t *testing.T) {
	truth := []bool{true, true, false, false}
	proba := []float64{0.9, 0.2, 0.6, 0.1}
	m := Score(truth, proba, 0.5)
	if m.Precision != 0.5 || m.Recall != 0.5 || m.F1 != 0.5 {
		t.Fatalf("metrics = %+v", m)
	}
	wantBrier := (0.01 + 0.64 + 0.36 + 0.01) / 4
	if math.Abs(m.Brier-wantBrier) > 1e-12 {
		t.Fatalf("Brier = %v, want %v", m.Brier, wantBrier)
	}
}

func TestChooseThresholdPrefersRecallTarget(t *testing.T) {
	truth := []bool{true, true, true, true, true, false, false, false}
	proba := []float64{0.9, 0.8, 0.7, 0.4, 0.3, 0.6, 0.2, 0.1}
	threshold := ChooseThreshold(truth, proba, 0.8)
	if m := Score(truth, proba, threshold); m.Recall < 0.8 {
		t.Fatalf("threshold %v gives recall %v, want ≥ 0.8", threshold, m.Recall)
	}
}

// syntheticExamples: invalid questions have low answer/correct similarity.
func syntheticExamples(n int, seed uint64) []Example {
	rng := rand.New(rand.NewPCG(seed, seed+1))
	var out []Example
	for i := 0; i < n; i++ {
		invalid := rng.Float64() < 0.4
		correct := 0.75 + 0.1*rng.NormFloat64()
		if invalid {
			correct = 0.35 + 0.1*rng.NormFloat64()
		}
		features := make([]float64, len(FeatureNames))
		for j := range features {
			features[j] = rng.NormFloat64() * 0.1
		}
		features[1] = correct
		features[3] = correct - 0.5
		split := SplitDev
		if i%4 == 0 {
			split = SplitTest
		}
		out = append(out, Example{ItemID: fmt.Sprint(i), BaseID: fmt.Sprint("base-", i/3), Split: split, Features: features, Invalid: invalid})
	}
	return out
}

func priorMajorityExamples() []Example {
	var out []Example
	for base := 0; base < 10; base++ {
		for item := 0; item < 5; item++ {
			out = append(out, Example{
				ItemID:   fmt.Sprintf("dev-%d-%d", base, item),
				BaseID:   fmt.Sprintf("base-%02d", base),
				Split:    SplitDev,
				Features: make([]float64, len(FeatureNames)),
				Invalid:  item < 2,
			})
		}
	}
	for i := 0; i < 5; i++ {
		out = append(out, Example{
			ItemID: fmt.Sprintf("test-%d", i), BaseID: fmt.Sprintf("test-base-%d", i), Split: SplitTest,
			Features: make([]float64, len(FeatureNames)), Invalid: i < 2,
		})
	}
	return out
}

func TestMajorityBaselineKeepsHardThreshold(t *testing.T) {
	report, err := Run(priorMajorityExamples(), 5, 17)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	for _, result := range report.Results {
		if result.Family != "majority" {
			continue
		}
		if result.Threshold != 0.5 {
			t.Fatalf("majority threshold = %v, want 0.5", result.Threshold)
		}
		if result.CV.Precision != 0 || result.CV.Recall != 0 || result.Test.Precision != 0 || result.Test.Recall != 0 {
			t.Fatalf("majority predicts invalid at 40%%: CV=%+v test=%+v", result.CV, result.Test)
		}
		return
	}
	t.Fatal("majority result missing")
}

func TestSimilarityBaselineKeepsHardLabels(t *testing.T) {
	var examples []Example
	for i := 0; i < 10; i++ {
		features := make([]float64, len(FeatureNames))
		features[1] = 0.9
		invalid := i < 3 || i == 8
		if i < 3 {
			features[1] = 0.2
		}
		examples = append(examples, Example{
			ItemID: fmt.Sprintf("dev-%d", i), BaseID: fmt.Sprintf("base-%d", i), Split: SplitDev, Features: features, Invalid: invalid,
		})
	}
	examples = append(examples,
		Example{ItemID: "test-valid", BaseID: "test-valid", Split: SplitTest, Features: make([]float64, len(FeatureNames)), Invalid: false},
		Example{ItemID: "test-invalid", BaseID: "test-invalid", Split: SplitTest, Features: make([]float64, len(FeatureNames)), Invalid: true},
	)
	report, err := Run(examples, 5, 19)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	for _, result := range report.Results {
		if result.Family != "similarity_rule" {
			continue
		}
		if result.Threshold != 0.5 {
			t.Fatalf("similarity threshold = %v, want hard-label threshold 0.5", result.Threshold)
		}
		if math.Abs(result.CV.F1-6.0/7.0) > 1e-12 {
			t.Fatalf("similarity CV F1 = %v, want %v", result.CV.F1, 6.0/7.0)
		}
		return
	}
	t.Fatal("similarity_rule result missing")
}

func foldValidationExamples(groups int) []Example {
	var out []Example
	for i := 0; i < groups; i++ {
		out = append(out, Example{
			ItemID: fmt.Sprintf("dev-%d", i), BaseID: fmt.Sprintf("base-%d", i), Split: SplitDev,
			Features: make([]float64, len(FeatureNames)), Invalid: i%2 == 0,
		})
	}
	return append(out, Example{
		ItemID: "test", BaseID: "test-base", Split: SplitTest,
		Features: make([]float64, len(FeatureNames)), Invalid: true,
	})
}

func TestRunRejectsInvalidFoldCounts(t *testing.T) {
	for _, folds := range []int{-1, 0, 1, 5} {
		if _, err := Run(foldValidationExamples(4), folds, 1); err == nil {
			t.Fatalf("Run(folds=%d) error = nil", folds)
		}
	}
	if _, err := Run(foldValidationExamples(1), 5, 1); err == nil {
		t.Fatal("Run(single group, folds=5) error = nil")
	}
}

func TestModelsLearnSeparableData(t *testing.T) {
	examples := syntheticExamples(240, 1)
	train, test := bySplit(examples, SplitDev), bySplit(examples, SplitTest)
	for name, model := range map[string]Model{
		"logistic": &Logistic{Lambda: 0.01},
		"knn":      &KNN{K: 5},
		"tree":     &Tree{MaxDepth: 3, MinLeaf: 5},
		"rule":     &SimilarityRule{Feature: 1},
	} {
		if err := model.Fit(xs(train), ys(train)); err != nil {
			t.Fatalf("%s Fit: %v", name, err)
		}
		if m := Score(ys(test), probas(model, test), 0.5); m.F1 < 0.85 {
			t.Fatalf("%s F1 = %v, want ≥ 0.85", name, m.F1)
		}
	}
	prior := &Prior{}
	if err := prior.Fit(xs(train), ys(train)); err != nil || prior.P <= 0.2 || prior.P >= 0.6 {
		t.Fatalf("prior = %+v, %v", prior, err)
	}
	if err := (&KNN{}).Fit(xs(train), ys(train)); err == nil {
		t.Fatal("KNN with k=0 fit without error")
	}
	if err := (&Logistic{}).Fit(nil, nil); err == nil {
		t.Fatal("Fit(empty) error = nil")
	}
}

func TestGroupFoldsKeepsBaseQuestionsTogether(t *testing.T) {
	examples := bySplit(syntheticExamples(300, 2), SplitDev)
	folds := GroupFolds(examples, 5, 9)
	foldOfBase := map[string]int{}
	counts := make([]int, 5)
	for i, e := range examples {
		if f, ok := foldOfBase[e.BaseID]; ok && f != folds[i] {
			t.Fatalf("base %s split across folds %d and %d", e.BaseID, f, folds[i])
		}
		foldOfBase[e.BaseID] = folds[i]
		counts[folds[i]]++
	}
	for f, c := range counts {
		if c == 0 {
			t.Fatalf("fold %d is empty", f)
		}
	}
}

func TestRunSelectsByCrossValidationAndExportsUsableClassifier(t *testing.T) {
	examples := syntheticExamples(360, 3)
	report, err := Run(examples, 5, 11)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(report.Results) != 5 || report.Folds != 5 || !report.Synthetic {
		t.Fatalf("report = %+v", report)
	}
	var selected Result
	for _, r := range report.Results {
		if r.Family == report.Selected {
			selected = r
		}
		if r.Baseline && (r.BeatsBaselines || r.MeetsRecall) {
			t.Fatalf("baseline %s carries model-only flags", r.Family)
		}
	}
	if selected.Baseline || selected.Family == "" {
		t.Fatalf("selected = %q, want a non-baseline family", report.Selected)
	}
	if selected.Test.F1 < 0.85 {
		t.Fatalf("selected test F1 = %v", selected.Test.F1)
	}

	classifier, err := report.Export()
	if err != nil {
		t.Fatalf("Export: %v", err)
	}
	data, err := json.Marshal(classifier)
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadClassifier(data)
	if err != nil {
		t.Fatalf("LoadClassifier: %v", err)
	}
	for _, e := range bySplit(examples, SplitTest) {
		wantInvalid, wantP := classifier.Invalid(e.Features)
		gotInvalid, gotP := loaded.Invalid(e.Features)
		if wantInvalid != gotInvalid || math.Abs(wantP-gotP) > 1e-9 {
			t.Fatalf("loaded classifier disagrees on %s: %v/%v vs %v/%v", e.ItemID, gotInvalid, gotP, wantInvalid, wantP)
		}
	}
	if _, err := LoadClassifier([]byte(`{"family":"x","featureNames":[]}`)); err == nil {
		t.Fatal("LoadClassifier(empty model) error = nil")
	}
}

func TestRunNeedsBothSplits(t *testing.T) {
	if _, err := Run(bySplit(syntheticExamples(40, 4), SplitDev), 5, 1); err == nil {
		t.Fatal("Run without test split error = nil")
	}
}

func TestFeaturesUseEmbeddingSimilarities(t *testing.T) {
	f := Features(Texts{
		Question: []float32{1, 0}, Stem: []float32{1, 0},
		Answer: []float32{0, 1}, Correct: []float32{0, 1}, Wrong: [][]float32{{1, 0}},
		Pair: []float32{1, 1}, BasePair: []float32{1, 1},
		QuestionText: "Qual é a organela?", AnswerText: "Mitocôndria",
	})
	if len(f) != len(FeatureNames) {
		t.Fatalf("len = %d, want %d", len(f), len(FeatureNames))
	}
	if f[0] != 1 || f[1] != 1 || f[2] != 0 || f[3] != 1 || f[5] != 0 {
		t.Fatalf("features = %v", f)
	}
	if math.Abs(f[6]-math.Log1p(4)) > 1e-12 || math.Abs(f[7]-math.Log1p(1)) > 1e-12 {
		t.Fatalf("length features = %v %v", f[6], f[7])
	}
}

// answerKeyTree marks a pair invalid when its answer is far from the key (cos_answer_correct ≤ 0.5).
func answerKeyTree() Classifier {
	return Classifier{
		Family: "decision_tree", Params: "depth=1", Threshold: 0.5, FeatureNames: FeatureNames,
		Tree: &Tree{Root: &TreeNode{Feature: 1, Threshold: 0.5, Left: &TreeNode{Proba: 0.9}, Right: &TreeNode{Proba: 0.1}}},
	}
}

func TestLoadClassifierRefusesADifferentFeatureList(t *testing.T) {
	c := answerKeyTree()
	c.FeatureNames = append([]string{"renamed"}, FeatureNames[1:]...)
	data, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadClassifier(data); err == nil {
		t.Fatal("LoadClassifier(renamed feature) error = nil")
	}
}

func TestLoadClassifierRefusesModelsThatCannotScoreTheFeatureVector(t *testing.T) {
	d := len(FeatureNames)
	scaler := Scaler{Mean: make([]float64, d), Scale: make([]float64, d)}
	for i := range scaler.Scale {
		scaler.Scale[i] = 1
	}
	row := make([]float64, d)
	leaf := func() *TreeNode { return &TreeNode{Proba: 0.5} }
	cases := map[string]Classifier{
		"logistic with too few weights":   {Logistic: &Logistic{Scaler: scaler, Weights: make([]float64, d-1)}},
		"logistic with a short scaler":    {Logistic: &Logistic{Scaler: Scaler{Mean: []float64{0}, Scale: []float64{1}}, Weights: make([]float64, d)}},
		"logistic with a zero scale":      {Logistic: &Logistic{Scaler: Scaler{Mean: make([]float64, d), Scale: make([]float64, d)}, Weights: make([]float64, d)}},
		"knn without k":                   {KNN: &KNN{Scaler: scaler, Points: [][]float64{row}, Labels: []bool{true}}},
		"knn without points":              {KNN: &KNN{K: 3, Scaler: scaler}},
		"knn with mismatched labels":      {KNN: &KNN{K: 1, Scaler: scaler, Points: [][]float64{row}, Labels: nil}},
		"knn with a short point":          {KNN: &KNN{K: 1, Scaler: scaler, Points: [][]float64{{0}}, Labels: []bool{true}}},
		"tree without a root":             {Tree: &Tree{}},
		"tree split on a missing feature": {Tree: &Tree{Root: &TreeNode{Feature: d, Left: leaf(), Right: leaf()}}},
		"tree split with one child":       {Tree: &Tree{Root: &TreeNode{Feature: 0, Left: leaf()}}},
	}
	for name, classifier := range cases {
		classifier.Family, classifier.FeatureNames = "x", FeatureNames
		data, err := json.Marshal(classifier)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := LoadClassifier(data); err == nil {
			t.Errorf("LoadClassifier(%s) error = nil", name)
		}
	}
}
