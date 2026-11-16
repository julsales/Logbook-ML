package labeling

import (
	"errors"
	"fmt"
	"sort"
)

// KappaTarget is the minimum acceptable inter-annotator agreement.
const KappaTarget = 0.60

// ErrKappaUndefined reports that chance agreement is one, so kappa has no
// defined denominator. Two raters giving the same constant judgement is an
// example: agreement is complete, but the result is uninformative.
var ErrKappaUndefined = errors.New("Cohen's kappa is undefined: chance agreement is 1")

// CohenKappa computes Cohen's kappa for two raters' binary judgements.
func CohenKappa(a, b []bool) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("rater lengths differ: %d vs %d", len(a), len(b))
	}
	if len(a) == 0 {
		return 0, errors.New("no paired judgements")
	}
	var agree, aTrue, bTrue float64
	for i := range a {
		if a[i] == b[i] {
			agree++
		}
		if a[i] {
			aTrue++
		}
		if b[i] {
			bTrue++
		}
	}
	n := float64(len(a))
	observed := agree / n
	expected := (aTrue/n)*(bTrue/n) + (1-aTrue/n)*(1-bTrue/n)
	if expected == 1 {
		return 0, ErrKappaUndefined
	}
	return (observed - expected) / (1 - expected), nil
}

// Agreement summarizes two annotators on the items both labelled.
type Agreement struct {
	Paired        int                 `json:"paired"`
	Kappa         *float64            `json:"kappa"`
	CriteriaKappa map[string]*float64 `json:"criteriaKappa"`
	Disagreements []string            `json:"disagreements"`
	MeetsTarget   bool                `json:"meetsTarget"`
}

// Compare pairs two annotators' labels by item id and measures agreement on
// questao_valida and on each criterion.
func Compare(a, b []Label) (Agreement, error) {
	byID := map[string]Label{}
	for _, label := range b {
		byID[label.ItemID] = label
	}
	var validA, validB []bool
	perCriterion := make([][2][]bool, len(Criteria))
	var result Agreement
	for _, la := range a {
		lb, ok := byID[la.ItemID]
		if !ok {
			continue
		}
		validA = append(validA, la.Valid())
		validB = append(validB, lb.Valid())
		if la.Valid() != lb.Valid() {
			result.Disagreements = append(result.Disagreements, la.ItemID)
		}
		for i := range Criteria {
			perCriterion[i][0] = append(perCriterion[i][0], la.Criteria[i])
			perCriterion[i][1] = append(perCriterion[i][1], lb.Criteria[i])
		}
	}
	result.Paired = len(validA)
	var err error
	result.Kappa, err = kappaOrNil(validA, validB)
	if err != nil {
		return Agreement{}, err
	}
	result.MeetsTarget = result.Kappa != nil && *result.Kappa >= KappaTarget
	result.CriteriaKappa = map[string]*float64{}
	for i, name := range Criteria {
		result.CriteriaKappa[name], err = kappaOrNil(perCriterion[i][0], perCriterion[i][1])
		if err != nil {
			return Agreement{}, err
		}
	}
	sort.Strings(result.Disagreements)
	return result, nil
}

func kappaOrNil(a, b []bool) (*float64, error) {
	k, err := CohenKappa(a, b)
	if errors.Is(err, ErrKappaUndefined) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &k, nil
}
