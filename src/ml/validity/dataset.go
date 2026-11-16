package validity

// Example is one labelled derived question as a feature vector.
type Example struct {
	ItemID   string    `json:"itemId"`
	BaseID   string    `json:"baseId"`
	Split    string    `json:"split"`
	Area     string    `json:"area"`
	Model    string    `json:"model"`
	Features []float64 `json:"features"`
	Invalid  bool      `json:"invalid"`
}

func xs(examples []Example) [][]float64 {
	out := make([][]float64, len(examples))
	for i, e := range examples {
		out[i] = e.Features
	}
	return out
}

func ys(examples []Example) []bool {
	out := make([]bool, len(examples))
	for i, e := range examples {
		out[i] = e.Invalid
	}
	return out
}

func bySplit(examples []Example, split string) []Example {
	var out []Example
	for _, e := range examples {
		if e.Split == split {
			out = append(out, e)
		}
	}
	return out
}
