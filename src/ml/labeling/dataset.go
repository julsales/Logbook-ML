package labeling

import "fmt"

// Labelled is a derived question with its final questao_valida label.
type Labelled struct {
	Item
	Valid      bool `json:"questaoValida"`
	Adjudicate bool `json:"adjudicated"`
	Synthetic  bool `json:"synthetic"`
}

// Merge builds the final dataset. Items both annotators agree on take that
// label; disagreements need an entry in adjudicated (item id → valid), and
// every item must be labelled by both annotators.
func Merge(items []Item, a, b []Label, adjudicated map[string]bool) ([]Labelled, error) {
	labelsA := indexLabels(a)
	labelsB := indexLabels(b)
	out := make([]Labelled, 0, len(items))
	var missing, unresolved []string
	for _, item := range items {
		la, okA := labelsA[item.ItemID]
		lb, okB := labelsB[item.ItemID]
		if !okA || !okB {
			missing = append(missing, item.ItemID)
			continue
		}
		record := Labelled{Item: item, Valid: la.Valid(), Synthetic: true}
		if la.Valid() != lb.Valid() {
			final, ok := adjudicated[item.ItemID]
			if !ok {
				unresolved = append(unresolved, item.ItemID)
				continue
			}
			record.Valid = final
			record.Adjudicate = true
		}
		out = append(out, record)
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("%d items lack a label from both annotators (first: %s)", len(missing), missing[0])
	}
	if len(unresolved) > 0 {
		return nil, fmt.Errorf("%d disagreements need adjudication (first: %s)", len(unresolved), unresolved[0])
	}
	return out, nil
}

func indexLabels(labels []Label) map[string]Label {
	out := make(map[string]Label, len(labels))
	for _, label := range labels {
		out[label.ItemID] = label
	}
	return out
}
