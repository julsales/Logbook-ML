package labeling

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"strings"
)

var sheetHeader = append([]string{"item_id", "questao_base", "gabarito", "pergunta_derivada", "alternativas_derivadas", "resposta_derivada"}, Criteria...)

// WriteSheet writes a blind annotation CSV: no model, split, or area columns,
// and rows shuffled with seed so position does not hint at the source.
func WriteSheet(w io.Writer, items []Item, seed uint64) error {
	order := make([]Item, len(items))
	copy(order, items)
	rng := rand.New(rand.NewPCG(seed, ^seed))
	rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })

	writer := csv.NewWriter(w)
	if err := writer.Write(sheetHeader); err != nil {
		return err
	}
	for _, item := range order {
		row := []string{item.ItemID, item.Base, item.Key, item.Question, lettered(item.Alternatives), markedAnswer(item)}
		row = append(row, make([]string, len(Criteria))...)
		if err := writer.Write(row); err != nil {
			return err
		}
	}
	writer.Flush()
	return writer.Error()
}

// lettered lists alternatives one per line as "A) ...".
func lettered(alternatives []string) string {
	lines := make([]string, len(alternatives))
	for i, alternative := range alternatives {
		lines[i] = fmt.Sprintf("%c) %s", 'A'+i, alternative)
	}
	return strings.Join(lines, "\n")
}

// markedAnswer is the alternative the model marked as correct, with its
// letter, or the bare answer for items without alternatives.
func markedAnswer(item Item) string {
	if item.DerivedKey == "" {
		return item.Answer
	}
	return item.DerivedKey + ") " + item.Answer
}

// PilotSample draws n items at random for a pilot round, without reordering
// items. The draw depends only on seed, so every annotator's pilot sheet
// covers the same items and their agreement can be measured.
func PilotSample(items []Item, n int, seed uint64) []Item {
	order := make([]Item, len(items))
	copy(order, items)
	rng := rand.New(rand.NewPCG(seed, ^seed))
	rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
	return order[:max(0, min(n, len(order)))]
}

// Label is one annotator's judgement of one item.
type Label struct {
	ItemID   string
	Criteria []bool
}

// Valid is questao_valida: true only when every criterion holds.
func (l Label) Valid() bool {
	for _, ok := range l.Criteria {
		if !ok {
			return false
		}
	}
	return len(l.Criteria) == len(Criteria)
}

// ErrIncomplete means a sheet still has unlabelled rows.
var ErrIncomplete = errors.New("sheet has unlabelled rows")

// ReadSheet reads a filled annotation CSV. Criterion cells accept 1/0,
// sim/não, s/n, yes/no, true/false. Rows left blank are reported as
// ErrIncomplete together with the labels read so far.
func ReadSheet(r io.Reader) ([]Label, error) {
	reader := csv.NewReader(r)
	header, err := reader.Read()
	if err != nil {
		return nil, fmt.Errorf("read header: %w", err)
	}
	columns, err := criterionColumns(header)
	if err != nil {
		return nil, err
	}
	var labels []Label
	blank := 0
	for line := 2; ; line++ {
		row, err := reader.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		label, filled, err := parseRow(row, columns)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		if !filled {
			blank++
			continue
		}
		labels = append(labels, label)
	}
	if blank > 0 {
		return labels, fmt.Errorf("%w: %d", ErrIncomplete, blank)
	}
	return labels, nil
}

func criterionColumns(header []string) ([]int, error) {
	index := map[string]int{}
	for i, name := range header {
		index[strings.TrimSpace(strings.TrimPrefix(name, "\ufeff"))] = i
	}
	if _, ok := index["item_id"]; !ok || index["item_id"] != 0 {
		return nil, errors.New("first column must be item_id")
	}
	columns := make([]int, len(Criteria))
	for i, name := range Criteria {
		column, ok := index[name]
		if !ok {
			return nil, fmt.Errorf("missing column %s", name)
		}
		columns[i] = column
	}
	return columns, nil
}

func parseRow(row []string, columns []int) (Label, bool, error) {
	label := Label{ItemID: strings.TrimSpace(row[0]), Criteria: make([]bool, len(columns))}
	empty := 0
	for i, column := range columns {
		cell := ""
		if column < len(row) {
			cell = strings.ToLower(strings.TrimSpace(row[column]))
		}
		if cell == "" {
			empty++
			continue
		}
		value, ok := parseBool(cell)
		if !ok {
			return Label{}, false, fmt.Errorf("%s: invalid value %q", Criteria[i], cell)
		}
		label.Criteria[i] = value
	}
	switch empty {
	case 0:
		return label, true, nil
	case len(columns):
		return Label{}, false, nil
	default:
		return Label{}, false, fmt.Errorf("item %s is partially labelled", label.ItemID)
	}
}

func parseBool(cell string) (bool, bool) {
	switch cell {
	case "1", "sim", "s", "yes", "y", "true", "v":
		return true, true
	case "0", "nao", "não", "n", "no", "false", "f":
		return false, true
	default:
		return false, false
	}
}
