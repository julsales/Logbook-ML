package derived

import (
	"errors"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// The model never does arithmetic: it writes an expression and Eval computes
// it. Only numbers, + - * / and parentheses are accepted, so nothing the model
// writes is ever executed.

var (
	expressionChars = regexp.MustCompile(`^[0-9.+\-*/() ]+$`)
	numberLiteral   = regexp.MustCompile(`[0-9]+(?:\.[0-9]+)?`)
	errExpression   = errors.New("invalid arithmetic expression")
)

// Eval computes an arithmetic expression with + - * / and parentheses.
func Eval(expression string) (float64, error) {
	if !expressionChars.MatchString(expression) {
		return 0, errExpression
	}
	p := &exprParser{s: strings.ReplaceAll(expression, " ", "")}
	v, err := p.sum()
	if err != nil {
		return 0, err
	}
	if p.i != len(p.s) || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, errExpression
	}
	return v, nil
}

type exprParser struct {
	s string
	i int
}

func (p *exprParser) sum() (float64, error) {
	v, err := p.product()
	for err == nil && p.i < len(p.s) && (p.s[p.i] == '+' || p.s[p.i] == '-') {
		op := p.s[p.i]
		p.i++
		var r float64
		if r, err = p.product(); op == '+' {
			v += r
		} else {
			v -= r
		}
	}
	return v, err
}

func (p *exprParser) product() (float64, error) {
	v, err := p.factor()
	for err == nil && p.i < len(p.s) && (p.s[p.i] == '*' || p.s[p.i] == '/') {
		op := p.s[p.i]
		p.i++
		var r float64
		if r, err = p.factor(); err != nil {
			break
		}
		if op == '*' {
			v *= r
		} else if r == 0 {
			return 0, errExpression
		} else {
			v /= r
		}
	}
	return v, err
}

func (p *exprParser) factor() (float64, error) {
	if p.i < len(p.s) && p.s[p.i] == '-' {
		p.i++
		v, err := p.factor()
		return -v, err
	}
	if p.i < len(p.s) && p.s[p.i] == '(' {
		p.i++
		v, err := p.sum()
		if err != nil || p.i >= len(p.s) || p.s[p.i] != ')' {
			return 0, errExpression
		}
		p.i++
		return v, nil
	}
	start := p.i
	for p.i < len(p.s) && (p.s[p.i] == '.' || (p.s[p.i] >= '0' && p.s[p.i] <= '9')) {
		p.i++
	}
	if start == p.i {
		return 0, errExpression
	}
	return strconv.ParseFloat(p.s[start:p.i], 64)
}

// FormatNumber writes v the Brazilian way: integers bare, others with two
// decimals and a comma.
func FormatNumber(v float64) string {
	if math.Abs(v-math.Round(v)) < 1e-9 {
		return strconv.FormatFloat(math.Round(v), 'f', -1, 64)
	}
	return strings.Replace(strconv.FormatFloat(v, 'f', 2, 64), ".", ",", 1)
}

// WithUnit appends unit to a formatted number when there is one.
func WithUnit(number, unit string) string {
	if unit = strings.TrimSpace(unit); unit == "" {
		return number
	}
	return number + " " + unit
}

// NumericDistractors derives four wrong answers from typical calculation
// errors on expression: a forgotten factor, an inverted operation, a unit
// slip (×60, ÷60), an order of magnitude, and a rounding slip. All carry the
// same unit and format as the correct answer, are distinct, positive, and at
// least 2% away from correct; the closest in magnitude are preferred.
func NumericDistractors(expression string, correct float64, unit string) []string {
	if correct <= 0 {
		return nil
	}
	e := strings.ReplaceAll(expression, " ", "")
	var candidates []float64
	add := func(v float64) {
		if v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0) {
			candidates = append(candidates, v)
		}
	}
	for _, loc := range numberLiteral.FindAllStringIndex(e, -1) {
		if v, err := Eval(e[:loc[0]] + "1" + e[loc[1]:]); err == nil {
			add(v)
		}
	}
	for i := 0; i < len(e); i++ {
		swap := map[byte]string{'*': "/", '/': "*"}[e[i]]
		if swap == "" {
			continue
		}
		if v, err := Eval(e[:i] + swap + e[i+1:]); err == nil {
			add(v)
		}
	}
	for _, v := range []float64{correct * 60, correct / 60, correct * 10, correct / 10, math.Floor(correct * 0.9), math.Ceil(correct * 1.1)} {
		add(v)
	}
	sort.SliceStable(candidates, func(a, b int) bool {
		return math.Abs(math.Log(candidates[a]/correct)) < math.Abs(math.Log(candidates[b]/correct))
	})
	seen := map[string]bool{FormatNumber(correct): true}
	var out []string
	take := func(v float64) {
		s := FormatNumber(v)
		if len(out) < 4 && !seen[s] && math.Abs(v-correct)/correct >= 0.02 {
			seen[s] = true
			out = append(out, WithUnit(s, unit))
		}
	}
	for _, v := range candidates {
		take(v)
	}
	for f := 1.25; len(out) < 4; f += 0.25 {
		take(correct * f)
	}
	return out
}
