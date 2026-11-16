package derived

import (
	"math"
	"sort"
)

const (
	// FormatTarget and DiversityTarget are the RF02 acceptance thresholds.
	FormatTarget    = 0.95
	DiversityTarget = 0.90
	// LatencyTargetSeconds is the initial local-execution target for one triple.
	LatencyTargetSeconds = 30.0
)

// ModelReport aggregates one model's generations.
type ModelReport struct {
	Model          string  `json:"model"`
	Split          string  `json:"split"`
	Generations    int     `json:"generations"`
	FormatValid    int     `json:"formatValid"`
	FormatRate     float64 `json:"formatRate"`
	DiverseTriples int     `json:"diverseTriples"`
	DiversityRate  float64 `json:"diversityRate"`
	MedianSeconds  float64 `json:"medianSeconds"`
	P90Seconds     float64 `json:"p90Seconds"`
	MeetsFormat    bool    `json:"meetsFormat"`
	MeetsDiversity bool    `json:"meetsDiversity"`
	MeetsLatency   bool    `json:"meetsLatency"`
	Synthetic      bool    `json:"synthetic"`
}

// Summarize groups generations by model and split, so the held-out test
// result is never blended into development. Diversity is measured over
// triples with a valid format, since an invalid reply has no triple to compare.
func Summarize(generations []Generation) []ModelReport {
	type group struct{ model, split string }
	groups := map[group][]Generation{}
	for _, g := range generations {
		key := group{g.Model, g.Split}
		groups[key] = append(groups[key], g)
	}
	reports := make([]ModelReport, 0, len(groups))
	for key, items := range groups {
		reports = append(reports, summarizeGroup(key.model, key.split, items))
	}
	sort.Slice(reports, func(i, j int) bool {
		if reports[i].Model != reports[j].Model {
			return reports[i].Model < reports[j].Model
		}
		return reports[i].Split < reports[j].Split
	})
	return reports
}

func summarizeGroup(model, split string, items []Generation) ModelReport {
	report := ModelReport{Model: model, Split: split, Generations: len(items)}
	seconds := make([]float64, 0, len(items))
	for _, g := range items {
		seconds = append(seconds, g.Seconds)
		report.Synthetic = report.Synthetic || g.Synthetic
		if !g.FormatValid {
			continue
		}
		report.FormatValid++
		if g.Diverse {
			report.DiverseTriples++
		}
	}
	report.FormatRate = ratio(report.FormatValid, report.Generations)
	report.DiversityRate = ratio(report.DiverseTriples, report.FormatValid)
	report.MedianSeconds = Percentile(seconds, 0.5)
	report.P90Seconds = Percentile(seconds, 0.9)
	report.MeetsFormat = report.Generations > 0 && report.FormatRate >= FormatTarget
	report.MeetsDiversity = report.FormatValid > 0 && report.DiversityRate >= DiversityTarget
	report.MeetsLatency = report.Generations > 0 && report.MedianSeconds <= LatencyTargetSeconds
	return report
}

func ratio(n, d int) float64 {
	if d == 0 {
		return 0
	}
	return float64(n) / float64(d)
}

// Percentile uses the nearest-rank method on a copy of values.
func Percentile(values []float64, p float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	rank := int(math.Ceil(p*float64(len(sorted)))) - 1
	return sorted[max(0, min(rank, len(sorted)-1))]
}
