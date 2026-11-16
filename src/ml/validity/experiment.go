package validity

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"slices"
	"sort"
)

const (
	SplitDev  = "dev"
	SplitTest = "test"
	// RecallTarget is the minimum invalid-class recall the app filter needs.
	RecallTarget = 0.80
)

// Family groups candidate configurations of one learner.
type Family struct {
	Name     string
	Baseline bool
	Configs  []Config
}

// Config is one hyperparameter setting.
type Config struct {
	Params string
	New    func() Model
}

// Families returns the baselines and models compared in RF04.
func Families() []Family {
	families := []Family{
		{Name: "majority", Baseline: true, Configs: []Config{{Params: "prior", New: func() Model { return &Prior{} }}}},
		{Name: "similarity_rule", Baseline: true, Configs: []Config{{Params: FeatureNames[1] + " cut", New: func() Model { return &SimilarityRule{Feature: 1} }}}},
	}
	logistic := Family{Name: "logistic_regression"}
	for _, lambda := range []float64{0, 0.01, 0.1, 1} {
		logistic.Configs = append(logistic.Configs, Config{Params: fmt.Sprintf("lambda=%g", lambda), New: func() Model { return &Logistic{Lambda: lambda} }})
	}
	knn := Family{Name: "knn"}
	for _, k := range []int{3, 5, 9, 15} {
		knn.Configs = append(knn.Configs, Config{Params: fmt.Sprintf("k=%d", k), New: func() Model { return &KNN{K: k} }})
	}
	tree := Family{Name: "decision_tree"}
	for _, depth := range []int{2, 3, 4, 6} {
		tree.Configs = append(tree.Configs, Config{Params: fmt.Sprintf("max_depth=%d,min_leaf=5", depth), New: func() Model { return &Tree{MaxDepth: depth, MinLeaf: 5} }})
	}
	return append(families, logistic, knn, tree)
}

// GroupFolds assigns every example to one of k folds so that all derived
// questions of a base question share a fold (no base question leaks between
// training and validation). Groups are shuffled with seed, then dealt out.
func GroupFolds(examples []Example, k int, seed uint64) []int {
	var groups []string
	seen := map[string]bool{}
	for _, e := range examples {
		if !seen[e.BaseID] {
			seen[e.BaseID] = true
			groups = append(groups, e.BaseID)
		}
	}
	sort.Strings(groups)
	rng := rand.New(rand.NewPCG(seed, ^seed))
	rng.Shuffle(len(groups), func(i, j int) { groups[i], groups[j] = groups[j], groups[i] })
	foldOf := make(map[string]int, len(groups))
	for i, g := range groups {
		foldOf[g] = i % k
	}
	folds := make([]int, len(examples))
	for i, e := range examples {
		folds[i] = foldOf[e.BaseID]
	}
	return folds
}

// Result is one family's chosen configuration with its scores.
type Result struct {
	Family    string  `json:"family"`
	Baseline  bool    `json:"baseline"`
	Params    string  `json:"params"`
	Threshold float64 `json:"threshold"`
	CVF1Mean  float64 `json:"cvF1Mean"`
	CVF1Std   float64 `json:"cvF1Std"`
	CV        Metrics `json:"cv"`
	Test      Metrics `json:"test"`
	// BeatsBaselines and MeetsRecall are only set for non-baseline families.
	BeatsBaselines bool `json:"beatsBaselines"`
	MeetsRecall    bool `json:"meetsRecall"`
	model          Model
}

// Report is the whole RF04 experiment.
type Report struct {
	DevExamples  int      `json:"devExamples"`
	TestExamples int      `json:"testExamples"`
	Folds        int      `json:"folds"`
	Results      []Result `json:"results"`
	Selected     string   `json:"selected"`
	Synthetic    bool     `json:"synthetic"`
}

// Run cross-validates every family on the dev split (grouped by base
// question), keeps each family's best configuration by mean fold F1, fits it
// on all dev data, and scores it once on the test split.
func Run(examples []Example, folds int, seed uint64) (Report, error) {
	dev, test := bySplit(examples, SplitDev), bySplit(examples, SplitTest)
	if len(dev) == 0 || len(test) == 0 {
		return Report{}, fmt.Errorf("need dev and test examples, got %d and %d", len(dev), len(test))
	}
	groups := make(map[string]struct{}, len(dev))
	for _, e := range dev {
		groups[e.BaseID] = struct{}{}
	}
	if folds < 2 || folds > len(groups) {
		return Report{}, fmt.Errorf("need 2..%d folds for %d dev BaseIDs, got %d", len(groups), len(groups), folds)
	}
	foldOf := GroupFolds(dev, folds, seed)
	report := Report{DevExamples: len(dev), TestExamples: len(test), Folds: folds, Synthetic: true}
	for _, family := range Families() {
		result, err := runFamily(family, dev, test, foldOf, folds)
		if err != nil {
			return Report{}, fmt.Errorf("%s: %w", family.Name, err)
		}
		report.Results = append(report.Results, result)
	}
	markComparisons(&report)
	return report, nil
}

func runFamily(family Family, dev, test []Example, foldOf []int, folds int) (Result, error) {
	var best Result
	for i, config := range family.Configs {
		result, err := crossValidate(config, dev, foldOf, folds, !family.Baseline)
		if err != nil {
			return Result{}, err
		}
		if i == 0 || result.CVF1Mean > best.CVF1Mean {
			best = result
		}
	}
	best.Family, best.Baseline = family.Name, family.Baseline
	model := configByParams(family, best.Params).New()
	if err := model.Fit(xs(dev), ys(dev)); err != nil {
		return Result{}, err
	}
	best.model = model
	best.Test = Score(ys(test), probas(model, test), best.Threshold)
	return best, nil
}

func crossValidate(config Config, dev []Example, foldOf []int, folds int, tune bool) (Result, error) {
	oof := make([]float64, len(dev))
	for fold := 0; fold < folds; fold++ {
		var train, held []Example
		var heldIndex []int
		for i, e := range dev {
			if foldOf[i] == fold {
				held, heldIndex = append(held, e), append(heldIndex, i)
			} else {
				train = append(train, e)
			}
		}
		if len(held) == 0 || len(train) == 0 {
			continue
		}
		model := config.New()
		if err := model.Fit(xs(train), ys(train)); err != nil {
			return Result{}, err
		}
		for j, e := range held {
			oof[heldIndex[j]] = model.Proba(e.Features)
		}
	}
	truth := ys(dev)
	// Baselines keep hard-label semantics (majority 0.5, similarity hard 0/1);
	// recall-target tuning would collapse them to label-everything-invalid.
	threshold := 0.5
	if tune {
		threshold = ChooseThreshold(truth, oof, RecallTarget)
	}
	var foldF1 []float64
	for fold := 0; fold < folds; fold++ {
		var t []bool
		var p []float64
		for i := range dev {
			if foldOf[i] == fold {
				t, p = append(t, truth[i]), append(p, oof[i])
			}
		}
		if len(t) > 0 {
			foldF1 = append(foldF1, Score(t, p, threshold).F1)
		}
	}
	return Result{Params: config.Params, Threshold: threshold, CVF1Mean: mean(foldF1), CVF1Std: stddev(foldF1), CV: Score(truth, oof, threshold)}, nil
}

func markComparisons(report *Report) {
	bestBaselineF1 := 0.0
	for _, r := range report.Results {
		if r.Baseline {
			bestBaselineF1 = max(bestBaselineF1, r.Test.F1)
		}
	}
	bestCV := -1.0
	for i := range report.Results {
		r := &report.Results[i]
		if r.Baseline {
			continue
		}
		r.BeatsBaselines = r.Test.F1 > bestBaselineF1
		r.MeetsRecall = r.Test.Recall >= RecallTarget
		// Selection uses cross-validation only, never the test edition.
		if r.CVF1Mean > bestCV {
			bestCV, report.Selected = r.CVF1Mean, r.Family
		}
	}
}

func configByParams(family Family, params string) Config {
	for _, c := range family.Configs {
		if c.Params == params {
			return c
		}
	}
	return family.Configs[0]
}

func probas(model Model, examples []Example) []float64 {
	out := make([]float64, len(examples))
	for i, e := range examples {
		out[i] = model.Proba(e.Features)
	}
	return out
}

// Classifier is an exported, ready-to-use questao_valida filter.
type Classifier struct {
	Family       string    `json:"family"`
	Params       string    `json:"params"`
	Threshold    float64   `json:"threshold"`
	FeatureNames []string  `json:"featureNames"`
	Logistic     *Logistic `json:"logistic,omitempty"`
	KNN          *KNN      `json:"knn,omitempty"`
	Tree         *Tree     `json:"tree,omitempty"`
}

// Export returns the selected model as a Classifier.
func (r Report) Export() (Classifier, error) {
	for _, result := range r.Results {
		if result.Family != r.Selected {
			continue
		}
		c := Classifier{Family: result.Family, Params: result.Params, Threshold: result.Threshold, FeatureNames: FeatureNames}
		switch m := result.model.(type) {
		case *Logistic:
			c.Logistic = m
		case *KNN:
			c.KNN = m
		case *Tree:
			c.Tree = m
		default:
			return Classifier{}, fmt.Errorf("family %s cannot be exported", result.Family)
		}
		return c, nil
	}
	return Classifier{}, fmt.Errorf("no selected model")
}

// LoadClassifier decodes an exported classifier and checks it is usable.
func LoadClassifier(data []byte) (Classifier, error) {
	var c Classifier
	if err := json.Unmarshal(data, &c); err != nil {
		return Classifier{}, err
	}
	if c.model() == nil {
		return Classifier{}, fmt.Errorf("classifier has no model")
	}
	if !slices.Equal(c.FeatureNames, FeatureNames) {
		return Classifier{}, fmt.Errorf("classifier expects features %v, this build computes %v", c.FeatureNames, FeatureNames)
	}
	if err := c.validate(len(FeatureNames)); err != nil {
		return Classifier{}, err
	}
	return c, nil
}

// ID names the classifier as stored with each verdict ("family params").
func (c Classifier) ID() string { return c.Family + " " + c.Params }

func (c Classifier) model() Model {
	switch {
	case c.Logistic != nil:
		return c.Logistic
	case c.KNN != nil:
		return c.KNN
	case c.Tree != nil:
		return c.Tree
	default:
		return nil
	}
}

// Invalid reports whether a derived question should be discarded, with P(invalid).
func (c Classifier) Invalid(features []float64) (bool, float64) {
	p := c.model().Proba(features)
	return p >= c.Threshold, p
}
