package validity

import "sort"

type confusion struct{ tp, fp, fn, tn int }

func confusionOf(truth, pred []bool) confusion {
	var c confusion
	for i := range truth {
		switch {
		case truth[i] && pred[i]:
			c.tp++
		case !truth[i] && pred[i]:
			c.fp++
		case truth[i] && !pred[i]:
			c.fn++
		default:
			c.tn++
		}
	}
	return c
}

func (c confusion) precision() float64 { return safeDiv(c.tp, c.tp+c.fp) }
func (c confusion) recall() float64    { return safeDiv(c.tp, c.tp+c.fn) }
func (c confusion) f1() float64 {
	p, r := c.precision(), c.recall()
	if p+r == 0 {
		return 0
	}
	return 2 * p * r / (p + r)
}

func safeDiv(n, d int) float64 {
	if d == 0 {
		return 0
	}
	return float64(n) / float64(d)
}

// Metrics are the invalid-class scores from specs/features/ml-track.md.
type Metrics struct {
	N         int     `json:"n"`
	F1        float64 `json:"f1"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	PRAUC     float64 `json:"prAuc"`
	Brier     float64 `json:"brier"`
}

// Score computes metrics from P(invalid) and a decision threshold.
func Score(truth []bool, proba []float64, threshold float64) Metrics {
	pred := make([]bool, len(proba))
	brier := 0.0
	for i, p := range proba {
		pred[i] = p >= threshold
		d := p - boolFloat(truth[i])
		brier += d * d
	}
	c := confusionOf(truth, pred)
	m := Metrics{N: len(truth), F1: c.f1(), Precision: c.precision(), Recall: c.recall(), PRAUC: AveragePrecision(truth, proba)}
	if len(truth) > 0 {
		m.Brier = brier / float64(len(truth))
	}
	return m
}

// AveragePrecision is the step-wise area under the precision-recall curve
// (scikit-learn's average_precision definition); ties share one step.
func AveragePrecision(truth []bool, proba []float64) float64 {
	positives := 0
	for _, t := range truth {
		if t {
			positives++
		}
	}
	if positives == 0 {
		return 0
	}
	order := make([]int, len(proba))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return proba[order[a]] > proba[order[b]] })
	ap, tp, fp, prevRecall := 0.0, 0, 0, 0.0
	for i := 0; i < len(order); {
		j := i
		for j < len(order) && proba[order[j]] == proba[order[i]] {
			if truth[order[j]] {
				tp++
			} else {
				fp++
			}
			j++
		}
		recall := float64(tp) / float64(positives)
		precision := float64(tp) / float64(tp+fp)
		ap += (recall - prevRecall) * precision
		prevRecall = recall
		i = j
	}
	return ap
}

// ChooseThreshold picks the decision threshold from out-of-fold
// probabilities: the best invalid-class F1 among thresholds that keep recall
// at or above minRecall, falling back to the best F1 overall.
func ChooseThreshold(truth []bool, proba []float64, minRecall float64) float64 {
	candidates := append([]float64{0.5}, proba...)
	sort.Float64s(candidates)
	best, bestF1, bestConstrained, bestConstrainedF1 := 0.5, -1.0, -1.0, -1.0
	for _, t := range candidates {
		m := Score(truth, proba, t)
		if m.F1 > bestF1 {
			best, bestF1 = t, m.F1
		}
		if m.Recall >= minRecall && m.F1 > bestConstrainedF1 {
			bestConstrained, bestConstrainedF1 = t, m.F1
		}
	}
	if bestConstrainedF1 >= 0 {
		return bestConstrained
	}
	return best
}
