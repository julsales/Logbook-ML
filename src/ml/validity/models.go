package validity

import (
	"fmt"
	"math"
	"sort"
)

// Model estimates P(invalid) for a feature vector after being fit.
type Model interface {
	Fit(x [][]float64, y []bool) error
	Proba(x []float64) float64
}

// Scaler standardizes features to zero mean and unit variance.
type Scaler struct {
	Mean  []float64 `json:"mean"`
	Scale []float64 `json:"scale"`
}

func fitScaler(x [][]float64) Scaler {
	if len(x) == 0 {
		return Scaler{}
	}
	d := len(x[0])
	s := Scaler{Mean: make([]float64, d), Scale: make([]float64, d)}
	for j := 0; j < d; j++ {
		column := make([]float64, len(x))
		for i := range x {
			column[i] = x[i][j]
		}
		s.Mean[j] = mean(column)
		s.Scale[j] = stddev(column)
		if s.Scale[j] == 0 {
			s.Scale[j] = 1
		}
	}
	return s
}

func (s Scaler) apply(x []float64) []float64 {
	out := make([]float64, len(x))
	for j := range x {
		out[j] = (x[j] - s.Mean[j]) / s.Scale[j]
	}
	return out
}

func requireData(x [][]float64, y []bool) error {
	if len(x) == 0 || len(x) != len(y) {
		return fmt.Errorf("need matching non-empty data, got %d rows and %d labels", len(x), len(y))
	}
	return nil
}

// Logistic is L2-regularized logistic regression trained by batch gradient
// descent on standardized features.
type Logistic struct {
	Lambda  float64   `json:"lambda"`
	Scaler  Scaler    `json:"scaler"`
	Weights []float64 `json:"weights"`
	Bias    float64   `json:"bias"`
}

const (
	logisticEpochs = 2000
	logisticRate   = 0.1
)

func (m *Logistic) Fit(x [][]float64, y []bool) error {
	if err := requireData(x, y); err != nil {
		return err
	}
	m.Scaler = fitScaler(x)
	z := make([][]float64, len(x))
	for i := range x {
		z[i] = m.Scaler.apply(x[i])
	}
	d := len(z[0])
	m.Weights = make([]float64, d)
	m.Bias = 0
	n := float64(len(z))
	for epoch := 0; epoch < logisticEpochs; epoch++ {
		grad := make([]float64, d)
		gradBias := 0.0
		for i := range z {
			err := m.raw(z[i]) - boolFloat(y[i])
			for j := range grad {
				grad[j] += err * z[i][j]
			}
			gradBias += err
		}
		for j := range m.Weights {
			m.Weights[j] -= logisticRate * (grad[j]/n + m.Lambda*m.Weights[j])
		}
		m.Bias -= logisticRate * gradBias / n
	}
	return nil
}

func (m *Logistic) raw(z []float64) float64 {
	sum := m.Bias
	for j, w := range m.Weights {
		sum += w * z[j]
	}
	return sigmoid(sum)
}

func (m *Logistic) Proba(x []float64) float64 { return m.raw(m.Scaler.apply(x)) }

// KNN predicts the share of invalid examples among the K nearest training
// examples in standardized Euclidean space.
type KNN struct {
	K      int         `json:"k"`
	Scaler Scaler      `json:"scaler"`
	Points [][]float64 `json:"points"`
	Labels []bool      `json:"labels"`
}

func (m *KNN) Fit(x [][]float64, y []bool) error {
	if err := requireData(x, y); err != nil {
		return err
	}
	if m.K <= 0 {
		return fmt.Errorf("knn needs k > 0")
	}
	m.Scaler = fitScaler(x)
	m.Points = make([][]float64, len(x))
	for i := range x {
		m.Points[i] = m.Scaler.apply(x[i])
	}
	m.Labels = append([]bool(nil), y...)
	return nil
}

func (m *KNN) Proba(x []float64) float64 {
	z := m.Scaler.apply(x)
	type neighbour struct {
		dist    float64
		index   int
		invalid bool
	}
	ns := make([]neighbour, len(m.Points))
	for i, p := range m.Points {
		sum := 0.0
		for j := range p {
			sum += (p[j] - z[j]) * (p[j] - z[j])
		}
		ns[i] = neighbour{dist: sum, index: i, invalid: m.Labels[i]}
	}
	sort.Slice(ns, func(a, b int) bool {
		if ns[a].dist == ns[b].dist {
			return ns[a].index < ns[b].index
		}
		return ns[a].dist < ns[b].dist
	})
	k := min(m.K, len(ns))
	invalid := 0
	for _, n := range ns[:k] {
		if n.invalid {
			invalid++
		}
	}
	return float64(invalid) / float64(k)
}

// Tree is a CART decision tree with Gini impurity.
type Tree struct {
	MaxDepth int       `json:"maxDepth"`
	MinLeaf  int       `json:"minLeaf"`
	Root     *TreeNode `json:"root"`
}

// TreeNode is a split (Feature/Threshold with children) or a leaf (Proba).
type TreeNode struct {
	Feature   int       `json:"feature"`
	Threshold float64   `json:"threshold"`
	Left      *TreeNode `json:"left,omitempty"`
	Right     *TreeNode `json:"right,omitempty"`
	Proba     float64   `json:"proba"`
}

func (m *Tree) Fit(x [][]float64, y []bool) error {
	if err := requireData(x, y); err != nil {
		return err
	}
	index := make([]int, len(x))
	for i := range index {
		index[i] = i
	}
	m.Root = m.grow(x, y, index, 0)
	return nil
}

func (m *Tree) grow(x [][]float64, y []bool, index []int, depth int) *TreeNode {
	node := &TreeNode{Proba: invalidShare(y, index)}
	if depth >= m.MaxDepth || len(index) < 2*max(1, m.MinLeaf) || node.Proba == 0 || node.Proba == 1 {
		return node
	}
	feature, threshold, ok := m.bestSplit(x, y, index)
	if !ok {
		return node
	}
	var left, right []int
	for _, i := range index {
		if x[i][feature] <= threshold {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	node.Feature, node.Threshold = feature, threshold
	node.Left = m.grow(x, y, left, depth+1)
	node.Right = m.grow(x, y, right, depth+1)
	return node
}

func (m *Tree) bestSplit(x [][]float64, y []bool, index []int) (int, float64, bool) {
	bestGini := gini(y, index)
	bestFeature, bestThreshold, found := 0, 0.0, false
	minLeaf := max(1, m.MinLeaf)
	for feature := range x[index[0]] {
		sorted := append([]int(nil), index...)
		sort.Slice(sorted, func(a, b int) bool { return x[sorted[a]][feature] < x[sorted[b]][feature] })
		total := len(sorted)
		totalInvalid := 0
		for _, i := range sorted {
			if y[i] {
				totalInvalid++
			}
		}
		leftInvalid := 0
		for pos := 0; pos < total-1; pos++ {
			if y[sorted[pos]] {
				leftInvalid++
			}
			leftN := pos + 1
			if leftN < minLeaf || total-leftN < minLeaf {
				continue
			}
			a, b := x[sorted[pos]][feature], x[sorted[pos+1]][feature]
			if a == b {
				continue
			}
			weighted := (float64(leftN)*giniOf(leftInvalid, leftN) + float64(total-leftN)*giniOf(totalInvalid-leftInvalid, total-leftN)) / float64(total)
			if weighted < bestGini-1e-12 {
				bestGini, bestFeature, bestThreshold, found = weighted, feature, (a+b)/2, true
			}
		}
	}
	return bestFeature, bestThreshold, found
}

func (m *Tree) Proba(x []float64) float64 {
	node := m.Root
	for node != nil && node.Left != nil {
		if x[node.Feature] <= node.Threshold {
			node = node.Left
		} else {
			node = node.Right
		}
	}
	if node == nil {
		return 0
	}
	return node.Proba
}

func invalidShare(y []bool, index []int) float64 {
	if len(index) == 0 {
		return 0
	}
	invalid := 0
	for _, i := range index {
		if y[i] {
			invalid++
		}
	}
	return float64(invalid) / float64(len(index))
}

func gini(y []bool, index []int) float64 {
	invalid := 0
	for _, i := range index {
		if y[i] {
			invalid++
		}
	}
	return giniOf(invalid, len(index))
}

func giniOf(invalid, n int) float64 {
	if n == 0 {
		return 0
	}
	p := float64(invalid) / float64(n)
	return 1 - p*p - (1-p)*(1-p)
}

// Prior is the majority-class baseline: it always predicts the training
// share of invalid questions, so its label is the majority class.
type Prior struct {
	P float64 `json:"p"`
}

func (m *Prior) Fit(x [][]float64, y []bool) error {
	if err := requireData(x, y); err != nil {
		return err
	}
	all := make([]int, len(y))
	for i := range all {
		all[i] = i
	}
	m.P = invalidShare(y, all)
	return nil
}

func (m *Prior) Proba([]float64) float64 { return m.P }

// SimilarityRule is the single-feature baseline: a question is invalid when
// its answer is not close enough to the correct alternative. The cut-off is
// the training value that maximizes invalid-class F1; Proba is a hard 0/1.
type SimilarityRule struct {
	Feature int     `json:"feature"`
	Cut     float64 `json:"cut"`
}

func (m *SimilarityRule) Fit(x [][]float64, y []bool) error {
	if err := requireData(x, y); err != nil {
		return err
	}
	best := -1.0
	candidates := make([]float64, len(x))
	for i := range x {
		candidates[i] = x[i][m.Feature]
	}
	sort.Float64s(candidates)
	for _, cut := range candidates {
		pred := make([]bool, len(x))
		for i := range x {
			pred[i] = x[i][m.Feature] <= cut
		}
		if f1 := confusionOf(y, pred).f1(); f1 > best {
			best, m.Cut = f1, cut
		}
	}
	if math.IsInf(best, 0) {
		return fmt.Errorf("similarity rule could not be fit")
	}
	return nil
}

func (m *SimilarityRule) Proba(x []float64) float64 {
	if x[m.Feature] <= m.Cut {
		return 1
	}
	return 0
}

func boolFloat(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
