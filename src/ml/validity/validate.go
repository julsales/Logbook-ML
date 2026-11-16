package validity

import (
	"errors"
	"fmt"
)

// validate checks that a decoded classifier can score a vector of d features
// without indexing out of range or dividing by zero. LoadClassifier calls it,
// so a hand-edited or truncated model file is refused when it is loaded
// instead of crashing the app on the first derived question.
func (c Classifier) validate(d int) error {
	switch {
	case c.Logistic != nil:
		if len(c.Logistic.Weights) != d {
			return fmt.Errorf("logistic model has %d weights, want %d", len(c.Logistic.Weights), d)
		}
		return c.Logistic.Scaler.validate(d)
	case c.KNN != nil:
		return c.KNN.validate(d)
	case c.Tree != nil:
		if c.Tree.Root == nil {
			return errors.New("decision tree has no root")
		}
		return c.Tree.Root.validate(d)
	default:
		return errors.New("classifier has no model")
	}
}

func (s Scaler) validate(d int) error {
	if len(s.Mean) != d || len(s.Scale) != d {
		return fmt.Errorf("scaler covers %d means and %d scales, want %d", len(s.Mean), len(s.Scale), d)
	}
	for _, scale := range s.Scale {
		if scale == 0 {
			return errors.New("scaler has a zero scale")
		}
	}
	return nil
}

func (m *KNN) validate(d int) error {
	if m.K <= 0 {
		return errors.New("knn needs k > 0")
	}
	if len(m.Points) == 0 || len(m.Points) != len(m.Labels) {
		return fmt.Errorf("knn has %d points and %d labels", len(m.Points), len(m.Labels))
	}
	for _, point := range m.Points {
		if len(point) != d {
			return fmt.Errorf("knn point has %d features, want %d", len(point), d)
		}
	}
	return m.Scaler.validate(d)
}

// validate accepts a leaf (no children) or a split with both children on an
// existing feature.
func (n *TreeNode) validate(d int) error {
	if n.Left == nil && n.Right == nil {
		return nil
	}
	if n.Left == nil || n.Right == nil {
		return errors.New("decision tree split has a single child")
	}
	if n.Feature < 0 || n.Feature >= d {
		return fmt.Errorf("decision tree splits on feature %d, want 0..%d", n.Feature, d-1)
	}
	if err := n.Left.validate(d); err != nil {
		return err
	}
	return n.Right.validate(d)
}
