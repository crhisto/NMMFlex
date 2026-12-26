package nmmflex

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

type refCase struct {
	name     string
	settings map[string]string
	matrices map[string]*Matrix
}

func number(t *testing.T, s string) float64 {
	t.Helper()
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// readCases reads ../reference_cases/cases.txt, written by generate.py.
func readCases(t *testing.T) []*refCase {
	t.Helper()
	file, err := os.Open("../reference_cases/cases.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	shared := &refCase{settings: map[string]string{}, matrices: map[string]*Matrix{}}
	current := shared
	var cases []*refCase
	lines := bufio.NewScanner(file)
	for lines.Scan() {
		fields := strings.Fields(lines.Text())
		switch fields[0] {
		case "case":
			current = &refCase{name: fields[1], settings: map[string]string{}, matrices: map[string]*Matrix{}}
			for name, m := range shared.matrices {
				current.matrices[name] = m
			}
			cases = append(cases, current)
		case "set":
			current.settings[fields[1]] = fields[2]
		case "matrix":
			m := NewMatrix(int(number(t, fields[2])), int(number(t, fields[3])))
			for i := 0; i < m.Rows; i++ {
				lines.Scan()
				for j, s := range strings.Fields(lines.Text()) {
					m.Set(i, j, number(t, s))
				}
			}
			current.matrices[fields[1]] = m
		}
	}
	return cases
}

func (c *refCase) options(t *testing.T) Options {
	value := func(name string) float64 {
		if s, ok := c.settings[name]; ok {
			return number(t, s)
		}
		return 0
	}
	kinds := map[string]ConstraintKind{"": NoConstraint, "sigmoid": Sigmoid,
		"power": Power, "exp": Exp, "zero_one": ZeroOne}
	scales := map[string]ScaleMode{"partial": ScalePartial, "complete": ScaleComplete,
		"just_unknown": ScaleJustUnknown, "none": ScaleNone}
	m := c.matrices
	return Options{
		Gamma: value("gamma"), Alpha: value("alpha"), Beta: value("beta"),
		MaxIterations:     int(value("max_iterations")),
		DeltaThreshold:    value("delta_threshold"),
		ProportionsH:      value("proportions_h") == 1,
		AlphaRegularizerW: value("alpha_regularizer_w"),
		FixedW:            m["fixed_w"], FixedH: m["fixed_h"], FixedA: m["fixed_a"], FixedB: m["fixed_b"],
		InitialW: m["w"], InitialH: m["h"], InitialA: m["a"], InitialB: m["b"],
		PartialW: m["partial_w"], PartialH: m["partial_h"],
		PartialEvery: int(value("partial_every")),
		ScaleW:       scales[c.settings["scale_w"]],
		ConstraintW:  Constraint{kinds[c.settings["constraint_w"]], value("constraint_w_value")},
		ConstraintA:  Constraint{kinds[c.settings["constraint_a"]], value("constraint_a_value")},
	}
}

func assertClose(t *testing.T, name string, got, want *Matrix, tolerance float64) {
	t.Helper()
	if got == nil || got.Rows != want.Rows || got.Cols != want.Cols {
		t.Fatalf("%s: wrong shape: %+v", name, got)
	}
	for i, w := range want.Data {
		// Written so that a NaN fails.
		if !(math.Abs(got.Data[i]-w) <= tolerance*(1+math.Abs(w))) {
			t.Fatalf("%s[%d]: got %v, want %v", name, i, got.Data[i], w)
		}
	}
}

func TestSameAnswersAsPython(t *testing.T) {
	cases := readCases(t)
	if len(cases) != 25 {
		t.Fatalf("read %d cases, expected 25", len(cases))
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := c.matrices
			res, err := Deconvolve(m["x"], m["y"], m["z"], m["w"].Cols, c.options(t))
			if err != nil {
				t.Fatal(err)
			}
			compared := 0
			for name, got := range map[string]*Matrix{"want_w": res.W, "want_h": res.H,
				"want_a": res.A, "want_b": res.B, "want_x_hat": res.XHat} {
				if want := m[name]; want != nil {
					assertClose(t, name, got, want, 1e-10)
					compared++
				}
			}
			if compared < 3 {
				t.Errorf("only %d matrices compared", compared)
			}
			if want := int(number(t, c.settings["want_iterations"])); res.Iterations != want {
				t.Errorf("iterations: got %d, want %d", res.Iterations, want)
			}
			if want := number(t, c.settings["want_divergence"]); !(math.Abs(res.Divergence-want) <= 1e-10*(1+want)) {
				t.Errorf("divergence: got %v, want %v", res.Divergence, want)
			}
		})
	}
}
