package nmmflex

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func random(rows, cols int, seed uint64) *Matrix {
	rng := splitMix64(seed)
	m := NewMatrix(rows, cols)
	for i := range m.Data {
		m.Data[i] = 0.1 + rng.float64()
	}
	return m
}

func run(t *testing.T, x, y, z *Matrix, k int, opts Options) *Result {
	t.Helper()
	res, err := Deconvolve(x, y, z, k, opts)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func TestThreadsDoNotChangeTheResult(t *testing.T) {
	x, y, z := random(400, 90, 1), random(300, 90, 2), random(400, 80, 3)
	opts := DefaultOptions()
	opts.Alpha, opts.Beta, opts.MaxIterations, opts.Threads = 0.5, 0.5, 10, 1
	one := run(t, x, y, z, 5, opts)
	opts.Threads = 7
	many := run(t, x, y, z, 5, opts)
	for i, v := range one.W.Data {
		if many.W.Data[i] != v {
			t.Fatalf("W differs at %d", i)
		}
	}
	for i, v := range one.H.Data {
		if many.H.Data[i] != v {
			t.Fatalf("H differs at %d", i)
		}
	}
	if one.Divergence != many.Divergence {
		t.Error("the divergence differs")
	}
}

func TestRecoversAnExactFactorization(t *testing.T) {
	h := random(3, 30, 5)
	toProportions(h)
	x := random(60, 3, 4).mul(h)
	opts := DefaultOptions()
	opts.MaxIterations = 3000
	res := run(t, x, nil, nil, 3, opts)
	assertClose(t, "XHat", res.XHat, x, 0.02)
	for j, sum := range res.H.colSums() {
		if math.Abs(sum-1) > 1e-12 {
			t.Errorf("column %d of H sums to %v", j, sum)
		}
	}
	if res.A != nil || res.B != nil || res.YHat != nil || res.ZHat != nil {
		t.Error("Y and Z were not given, so A, B and their estimates must be nil")
	}
}

// X is exact and the start is the answer, so nothing may move.
func TestUnknownColumnsOfWKeepTheUnitsOfXByDefault(t *testing.T) {
	w, h := random(60, 3, 4), random(3, 30, 5)
	toProportions(h)
	opts := DefaultOptions()
	opts.InitialW, opts.InitialH, opts.PartialW = w, h, w.Clone()
	for i := 0; i < w.Rows; i++ {
		opts.PartialW.Set(i, 2, math.NaN())
	}
	res := run(t, w.mul(h), nil, nil, 3, opts)
	assertClose(t, "W", res.W, w, 1e-9)
	assertClose(t, "H", res.H, h, 1e-9)
}

func TestInputsAreNotChanged(t *testing.T) {
	x, w, h := random(8, 6, 1), random(8, 2, 2), random(2, 6, 3)
	x.Set(0, 0, math.NaN())
	xCopy, wCopy, hCopy := x.Clone(), w.Clone(), h.Clone()
	opts := DefaultOptions()
	opts.InitialW, opts.InitialH = w, h
	run(t, x, nil, nil, 2, opts)
	if !math.IsNaN(x.At(0, 0)) {
		t.Error("the missing value was replaced")
	}
	x.Set(0, 0, 0)
	xCopy.Set(0, 0, 0)
	assertClose(t, "x", x, xCopy, 0)
	assertClose(t, "w", w, wCopy, 0)
	assertClose(t, "h", h, hCopy, 0)
}

func TestSampleWithoutSignalHasNoProportions(t *testing.T) {
	x := random(8, 4, 1)
	for i := 0; i < x.Rows; i++ {
		x.Set(i, 2, 0)
	}
	res := run(t, x, nil, nil, 2, DefaultOptions())
	for j := 0; j < x.Cols; j++ {
		if got := math.IsNaN(res.H.At(0, j)); got != (j == 2) {
			t.Errorf("sample %d: NaN is %v", j, got)
		}
	}
	for _, v := range res.W.Data {
		if math.IsNaN(v) {
			t.Fatal("NaN in W")
		}
	}
}

func TestGridSearch(t *testing.T) {
	x, y, z := random(10, 6, 1), random(7, 6, 2), random(10, 5, 3)
	opts := DefaultOptions()
	opts.MaxIterations = 5
	results, err := GridSearch(x, y, z, 2, []float64{0, 0.5}, []float64{0.1, 0.2, 0.3}, opts)
	if err != nil || len(results) != 6 {
		t.Fatalf("got %d results, error %v", len(results), err)
	}
	last := results[5]
	opts.Alpha, opts.Beta = 0.5, 0.3
	if last.Alpha != 0.5 || last.Beta != 0.3 {
		t.Errorf("wrong order: %v, %v", last.Alpha, last.Beta)
	}
	assertClose(t, "W", last.W, run(t, x, y, z, 2, opts).W, 0)
}

func TestInvalidInput(t *testing.T) {
	x, y, z := random(6, 5, 1), random(4, 5, 2), random(6, 3, 3)
	negative := x.Clone()
	negative.Set(1, 1, -1)
	holes := random(6, 2, 4)
	holes.Set(0, 0, math.NaN())
	for want, c := range map[string]struct {
		x, y, z *Matrix
		k       int
		change  func(*Options)
	}{
		"X is required":        {nil, nil, nil, 2, func(o *Options) {}},
		"k must be":            {x, nil, nil, 0, func(o *Options) {}},
		"X contains -1":        {negative, nil, nil, 2, func(o *Options) {}},
		"X has no value":       {NewMatrix(6, 5), nil, nil, 2, func(o *Options) {}},
		"all 0":                {x, nil, nil, 2, func(o *Options) { o.Gamma = 0 }},
		"gamma must be":        {x, nil, nil, 2, func(o *Options) { o.Gamma = math.NaN() }},
		"Y is missing":         {x, nil, z, 2, func(o *Options) { o.Alpha = 1 }},
		"Z is missing":         {x, y, nil, 2, func(o *Options) { o.Beta = 1 }},
		"Y is 6x3":             {x, z, nil, 2, func(o *Options) { o.Alpha = 1 }},
		"FixedH is 6x2":        {x, nil, nil, 2, func(o *Options) { o.FixedH = random(6, 2, 1) }},
		"InitialW contains Na": {x, nil, nil, 2, func(o *Options) { o.InitialW = holes }},
		"threshold must be":    {x, nil, nil, 2, func(o *Options) { o.DeltaThreshold = 0 }},
		"at least 1":           {x, nil, nil, 2, func(o *Options) { o.MaxIterations = 0 }},
	} {
		opts := DefaultOptions()
		c.change(&opts)
		_, err := Deconvolve(c.x, c.y, c.z, c.k, opts)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("want an error with %q, got %v", want, err)
		}
	}
}

func TestSeedGivesTheSameStartAsTheRustVersion(t *testing.T) {
	rng := splitMix64(42)
	if got := fmt.Sprintf("%.6f %.6f", rng.float64(), rng.float64()); got != "0.741565 0.159910" {
		t.Errorf("got %s", got)
	}
}
