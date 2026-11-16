// Package rageval evaluates production retrieval against explicit human labels.
package rageval

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"sort"
	"strings"
)

type Case struct {
	ID       string   `json:"id"`
	Query    string   `json:"query"`
	Relevant []string `json:"relevant_ids"`
	Corpus   string   `json:"corpus_fingerprint"`
	Reviewed bool     `json:"reviewed"`
	JudgedBy string   `json:"judged_by"`
	DataKind string   `json:"data_kind"`
}
type RankingResult struct {
	ID      string   `json:"id"`
	Ranking []string `json:"ranking"`
	HitAt8  float64  `json:"hit_at_8"`
	RR      float64  `json:"reciprocal_rank"`
}
type RetrievalReport struct {
	Queries   int             `json:"queries"`
	Real      int             `json:"real_queries"`
	Synthetic int             `json:"synthetic_queries"`
	HitAt8    float64         `json:"hit_at_8"`
	MRR       float64         `json:"mrr"`
	Results   []RankingResult `json:"results"`
}
type Retrieve func(context.Context, string) ([]string, error)

func Fingerprint(values []string) string {
	sorted := append([]string(nil), values...)
	sort.Strings(sorted)
	raw, _ := json.Marshal(sorted)
	hash := sha256.Sum256(raw)
	return hex.EncodeToString(hash[:])
}
func ValidateCases(cases []Case) error {
	if len(cases) == 0 {
		return errors.New("benchmark has no queries")
	}
	ids, queries := map[string]bool{}, map[string]bool{}
	for _, c := range cases {
		query := strings.TrimSpace(c.Query)
		if strings.TrimSpace(c.ID) == "" || ids[c.ID] || query == "" || queries[query] {
			return errors.New("benchmark requires distinct query ids and nonempty queries")
		}
		if !c.Reviewed || strings.TrimSpace(c.JudgedBy) == "" || len(c.Relevant) == 0 {
			return errors.New("benchmark awaits human relevance labels")
		}
		if c.DataKind != "real" && c.DataKind != "synthetic" {
			return errors.New("benchmark must mark data as real or synthetic")
		}
		ids[c.ID] = true
		queries[query] = true
	}
	return nil
}
func ScoreRanking(ranking, relevant []string) (float64, float64, error) {
	if len(relevant) == 0 {
		return 0, 0, errors.New("no relevance labels")
	}
	wanted, seen := map[string]bool{}, map[string]bool{}
	for _, id := range relevant {
		if id == "" || wanted[id] {
			return 0, 0, errors.New("invalid relevant ids")
		}
		wanted[id] = true
	}
	first := 0
	for i, id := range ranking {
		if id == "" || seen[id] {
			return 0, 0, errors.New("invalid ranking identities")
		}
		seen[id] = true
		if first == 0 && wanted[id] {
			first = i + 1
		}
	}
	if first == 0 {
		return 0, 0, nil
	}
	hit := 0.0
	if first <= 8 {
		hit = 1
	}
	return hit, 1 / float64(first), nil
}
func Evaluate(ctx context.Context, cases []Case, corpus []string, retrieve Retrieve) (RetrievalReport, error) {
	if err := ValidateCases(cases); err != nil {
		return RetrievalReport{}, err
	}
	known := map[string]bool{}
	for _, id := range corpus {
		if id == "" || known[id] {
			return RetrievalReport{}, errors.New("invalid corpus identities")
		}
		known[id] = true
	}
	for _, c := range cases {
		for _, id := range c.Relevant {
			if !known[id] {
				return RetrievalReport{}, errors.New("relevance label references a missing corpus item")
			}
		}
	}
	report := RetrievalReport{Queries: len(cases)}
	for _, c := range cases {
		if err := ctx.Err(); err != nil {
			return RetrievalReport{}, err
		}
		ranking, err := retrieve(ctx, c.Query)
		if err != nil {
			return RetrievalReport{}, errors.New("retrieval failed; aggregate withheld")
		}
		for _, id := range ranking {
			if !known[id] {
				return RetrievalReport{}, errors.New("retrieval returned an unknown corpus identity")
			}
		}
		hit, rr, err := ScoreRanking(ranking, c.Relevant)
		if err != nil {
			return RetrievalReport{}, err
		}
		report.Results = append(report.Results, RankingResult{c.ID, ranking, hit, rr})
		report.HitAt8 += hit
		report.MRR += rr
		if c.DataKind == "real" {
			report.Real++
		} else {
			report.Synthetic++
		}
	}
	report.HitAt8 /= float64(len(cases))
	report.MRR /= float64(len(cases))
	return report, nil
}
