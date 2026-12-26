// Package nmmflex implements flexible Non-negative Multiple Matrix
// Factorization, the model behind the Python package NMMFlex.
//
// It finds non-negative factors with
//
//	X ≈ W·H,  Y ≈ A·H,  Z ≈ W·B
//
// that lower gamma·D(X|WH) + alpha·D(Y|AH) + beta·D(Z|WB), where D is the
// generalized Kullback-Leibler divergence (Takeuchi et al., IJCAI 2013).
package nmmflex

import (
	"errors"
	"fmt"
	"math"
	"runtime"
)

// ScaleMode says how the estimated cells of W are scaled when PartialW is
// used. Scaling divides cells by their root mean square. Columns with no
// known value are scaled in every mode except ScaleNone, the default, which
// keeps W in the units of X. The others only fit if the known columns were
// scaled that way too.
type ScaleMode int

const (
	ScalePartial     ScaleMode = iota // unknown cells of a known column, by those cells
	ScaleComplete                     // unknown cells of a known column, by the whole column
	ScaleJustUnknown                  // only columns with no known value
	ScaleNone                         // no scaling
)

// ConstraintKind is a transformation applied to every column of W or A
// after each update. All of them first map the column to [0, 1].
type ConstraintKind int

const (
	NoConstraint ConstraintKind = iota
	Sigmoid                     // 1 / (1 + e^-v)
	Power                       // v^Value
	Exp                         // e^(v - 0.5), mapped to [0, 1] again
	ZeroOne                     // v
)

// Constraint is a transformation and, for Power, its exponent.
type Constraint struct {
	Kind  ConstraintKind
	Value float64
}

// Options controls Deconvolve. Start from DefaultOptions.
type Options struct {
	Gamma, Alpha, Beta float64 // weights of the X, Y and Z terms
	MaxIterations      int
	DeltaThreshold     float64 // stop when the divergence changes by this or less
	ProportionsH       bool    // make every column of H sum to 1
	AlphaRegularizerW  float64 // pushes W towards 0 and 1

	FixedW, FixedH, FixedA, FixedB         *Matrix // kept as given
	InitialW, InitialH, InitialA, InitialB *Matrix // starting values; random when nil

	// Known values of W and H, with NaN in the cells to estimate.
	PartialW, PartialH *Matrix
	PartialEvery       int // iterations between restoring the known values
	ScaleW             ScaleMode

	ConstraintW, ConstraintA Constraint

	Seed    uint64 // for the random starting values
	Threads int    // 0 uses every CPU; results do not depend on it
}

// DefaultOptions returns the defaults of the Python package.
func DefaultOptions() Options {
	return Options{Gamma: 1, MaxIterations: 200, DeltaThreshold: 1e-10,
		ProportionsH: true, PartialEvery: 1, ScaleW: ScaleNone}
}

// Step is the divergence at the start of one iteration. Terms with weight
// 0 are not computed and stay 0.
type Step struct {
	X, Y, Z, Total, Delta float64
}

// Result holds the factors. A and B, and the estimates of Y and Z, are nil
// when their term has weight 0. The estimates are the ones the last
// divergence was computed from, as in the Python package.
type Result struct {
	W, H, A, B       *Matrix
	XHat, YHat, ZHat *Matrix
	Iterations       int
	Divergence       float64
	Delta            float64
	History          []Step
}

// Deconvolve factorizes X, and optionally Y (same columns as X) and Z (same
// rows as X), into k components. NaN marks a missing value in X, Y or Z.
func Deconvolve(x, y, z *Matrix, k int, opts Options) (*Result, error) {
	if err := check(x, y, z, k, &opts); err != nil {
		return nil, err
	}
	threads := opts.Threads
	if threads == 0 {
		threads = runtime.GOMAXPROCS(0)
	}
	rng := splitMix64(opts.Seed)
	start := func(fixed, initial *Matrix, rows, cols int) *Matrix {
		if fixed != nil {
			return fixed.Clone()
		}
		if initial != nil {
			return initial.Clone()
		}
		m := NewMatrix(rows, cols)
		for i := range m.Data {
			m.Data[i] = rng.float64()
		}
		return m
	}

	res := &Result{
		W: start(opts.FixedW, opts.InitialW, x.Rows, k),
		H: start(opts.FixedH, opts.InitialH, k, x.Cols),
	}
	var tx, ty, tz *term
	if opts.Gamma != 0 {
		tx = newTerm(x, k, threads)
	}
	if opts.Alpha != 0 {
		ty = newTerm(y, k, threads)
		res.A = start(opts.FixedA, opts.InitialA, y.Rows, k)
	}
	if opts.Beta != 0 {
		tz = newTerm(z, k, threads)
		res.B = start(opts.FixedB, opts.InitialB, k, z.Cols)
	}
	restoreKnown(res.W, opts.PartialW)
	restoreKnown(res.H, opts.PartialH)

	var emptySamples []bool
	previous := 1.0
	for {
		var step Step
		if tx != nil {
			tx.evaluate(res.W, res.H)
			step.X = tx.divergence
		}
		if ty != nil {
			ty.evaluate(res.A, res.H)
			step.Y = ty.divergence
		}
		if tz != nil {
			tz.evaluate(res.W, res.B)
			step.Z = tz.divergence
		}
		step.Total = opts.Gamma*step.X + opts.Alpha*step.Y + opts.Beta*step.Z
		step.Delta = math.Abs(step.Total - previous)
		previous = step.Total
		res.History = append(res.History, step)

		// Written so that a NaN also stops the loop.
		last := !(step.Delta > opts.DeltaThreshold) ||
			res.Iterations+1 == opts.MaxIterations
		if last {
			if tx != nil {
				res.XHat = res.W.mul(res.H)
			}
			if ty != nil {
				res.YHat = res.A.mul(res.H)
			}
			if tz != nil {
				res.ZHat = res.W.mul(res.B)
			}
		}

		// Every update uses the factors from before this iteration.
		w, h, a, b := res.W, res.H, res.A, res.B
		if opts.FixedW == nil {
			w = updateLeft(res.W, opts.AlphaRegularizerW,
				tx, opts.Gamma, res.H, tz, opts.Beta, res.B)
			applyConstraint(w, opts.ConstraintW)
			if opts.PartialW != nil {
				scaleUnknown(w, opts.PartialW, opts.ScaleW)
			}
		}
		if opts.FixedH == nil {
			h = updateRight(res.H, tx, opts.Gamma, res.W, ty, opts.Alpha, res.A)
			if opts.ProportionsH {
				emptySamples = toProportions(h)
			}
		}
		if ty != nil && opts.FixedA == nil {
			a = updateLeft(res.A, 0, ty, 1, res.H, nil, 0, nil)
			applyConstraint(a, opts.ConstraintA)
		}
		if tz != nil && opts.FixedB == nil {
			b = updateRight(res.B, tz, 1, res.W, nil, 0, nil)
		}
		if res.Iterations%opts.PartialEvery == 0 {
			restoreKnown(w, opts.PartialW)
			restoreKnown(h, opts.PartialH)
		}
		res.W, res.H, res.A, res.B = w, h, a, b
		res.Iterations++
		if last {
			res.Divergence, res.Delta = step.Total, step.Delta
			break
		}
	}

	// A sample without any signal has no defined proportions.
	for j, empty := range emptySamples {
		for i := 0; empty && i < k; i++ {
			if opts.PartialH == nil || math.IsNaN(opts.PartialH.At(i, j)) {
				res.H.Set(i, j, math.NaN())
			}
		}
	}
	return res, nil
}

// GridResult is the result for one pair of weights.
type GridResult struct {
	Alpha, Beta float64
	*Result
}

// GridSearch runs Deconvolve for every pair of alpha and beta. An empty
// list stands for a weight of 0. Random starting values are the same for
// every pair.
func GridSearch(x, y, z *Matrix, k int, alphas, betas []float64, opts Options) ([]GridResult, error) {
	if len(alphas) == 0 {
		alphas = []float64{0}
	}
	if len(betas) == 0 {
		betas = []float64{0}
	}
	var results []GridResult
	for _, alpha := range alphas {
		for _, beta := range betas {
			opts.Alpha, opts.Beta = alpha, beta
			res, err := Deconvolve(x, y, z, k, opts)
			if err != nil {
				return nil, fmt.Errorf("alpha %g, beta %g: %w", alpha, beta, err)
			}
			results = append(results, GridResult{alpha, beta, res})
		}
	}
	return results, nil
}

// updateLeft is the multiplicative update of the factor on the left of one
// or two terms. A nil term does not take part; without any, the factor has
// no data and stays as it is.
func updateLeft(m *Matrix, regularizer float64, t1 *term, weight1 float64, right1 *Matrix,
	t2 *term, weight2 float64, right2 *Matrix) *Matrix {
	out := m.Clone()
	if t1 == nil && t2 == nil {
		return out
	}
	up, down := NewMatrix(m.Rows, m.Cols), make([]float64, m.Cols)
	if t1 != nil {
		addScaled(up.Data, t1.leftNum.Data, weight1)
		addScaled(down, right1.rowSums(), weight1)
	}
	if t2 != nil {
		addScaled(up.Data, t2.leftNum.Data, weight2)
		addScaled(down, right2.rowSums(), weight2)
	}
	for i := 0; i < m.Rows; i++ {
		row, ups := out.Row(i), up.Row(i)
		for k, v := range row {
			row[k] = v * ratioOrZero(ups[k], down[k]+regularizer*v*(1-v))
		}
	}
	return out
}

// updateRight is updateLeft for the factor on the right.
func updateRight(m *Matrix, t1 *term, weight1 float64, left1 *Matrix,
	t2 *term, weight2 float64, left2 *Matrix) *Matrix {
	out := m.Clone()
	if t1 == nil && t2 == nil {
		return out
	}
	up, down := NewMatrix(m.Rows, m.Cols), make([]float64, m.Rows)
	if t1 != nil {
		addScaled(up.Data, t1.rightNum.Data, weight1)
		addScaled(down, left1.colSums(), weight1)
	}
	if t2 != nil {
		addScaled(up.Data, t2.rightNum.Data, weight2)
		addScaled(down, left2.colSums(), weight2)
	}
	for k := 0; k < m.Rows; k++ {
		row, ups := out.Row(k), up.Row(k)
		for j, v := range row {
			row[j] = v * ratioOrZero(ups[j], down[k])
		}
	}
	return out
}

func ratioOrZero(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}

// toProportions makes the columns sum to 1 and reports the columns that
// are all zero, which it leaves unchanged.
func toProportions(h *Matrix) []bool {
	sums := h.colSums()
	empty := make([]bool, len(sums))
	for i := 0; i < h.Rows; i++ {
		row := h.Row(i)
		for j := range row {
			row[j] = ratioOrZero(row[j], sums[j])
			empty[j] = sums[j] == 0
		}
	}
	return empty
}

func restoreKnown(m, known *Matrix) {
	if known == nil {
		return
	}
	for i, v := range known.Data {
		if !math.IsNaN(v) {
			m.Data[i] = v
		}
	}
}

func scaleUnknown(w, known *Matrix, mode ScaleMode) {
	if mode == ScaleNone {
		return
	}
	for k := 0; k < w.Cols; k++ {
		unknown := 0
		all, open := 0.0, 0.0 // sums of squares: whole column, unknown cells
		for i := 0; i < w.Rows; i++ {
			v := w.At(i, k)
			all += v * v
			if math.IsNaN(known.At(i, k)) {
				unknown++
				open += v * v
			}
		}
		rms := math.Sqrt(open / float64(unknown))
		if unknown < w.Rows {
			if mode == ScaleJustUnknown || unknown == 0 {
				continue
			}
			if mode == ScaleComplete {
				rms = math.Sqrt(all / float64(w.Rows))
			}
		}
		for i := 0; i < w.Rows; i++ {
			if math.IsNaN(known.At(i, k)) {
				w.Set(i, k, ratioOrZero(w.At(i, k), rms))
			}
		}
	}
}

func applyConstraint(m *Matrix, c Constraint) {
	if c.Kind == NoConstraint {
		return
	}
	toZeroOne(m)
	for i, v := range m.Data {
		switch c.Kind {
		case Sigmoid:
			m.Data[i] = 1 / (1 + math.Exp(-v))
		case Power:
			m.Data[i] = math.Pow(v, c.Value)
		case Exp:
			m.Data[i] = math.Exp(v - 0.5)
		}
	}
	if c.Kind == Exp {
		toZeroOne(m)
	}
}

// toZeroOne maps every column to [0, 1]; a constant column becomes 0.
func toZeroOne(m *Matrix) {
	for k := 0; k < m.Cols; k++ {
		low, high := math.Inf(1), math.Inf(-1)
		for i := 0; i < m.Rows; i++ {
			low, high = math.Min(low, m.At(i, k)), math.Max(high, m.At(i, k))
		}
		for i := 0; i < m.Rows; i++ {
			m.Set(i, k, ratioOrZero(m.At(i, k)-low, high-low))
		}
	}
}

func check(x, y, z *Matrix, k int, o *Options) error {
	if x == nil {
		return errors.New("nmmflex: X is required")
	}
	if k < 1 {
		return fmt.Errorf("nmmflex: k must be at least 1, got %d", k)
	}
	for _, w := range []struct {
		name  string
		value float64
	}{{"gamma", o.Gamma}, {"alpha", o.Alpha}, {"beta", o.Beta}} {
		if !(w.value >= 0) || math.IsInf(w.value, 0) {
			return fmt.Errorf("nmmflex: %s must be 0 or more, got %g", w.name, w.value)
		}
	}
	switch {
	case o.Gamma == 0 && o.Alpha == 0 && o.Beta == 0:
		return errors.New("nmmflex: gamma, alpha and beta are all 0")
	case o.Alpha != 0 && y == nil:
		return errors.New("nmmflex: alpha is set but Y is missing")
	case o.Beta != 0 && z == nil:
		return errors.New("nmmflex: beta is set but Z is missing")
	case !(o.DeltaThreshold > 0):
		return fmt.Errorf("nmmflex: the delta threshold must be above 0, got %g", o.DeltaThreshold)
	case o.MaxIterations < 1 || o.PartialEvery < 1:
		return errors.New("nmmflex: MaxIterations and PartialEvery must be at least 1")
	case o.Threads < 0:
		return fmt.Errorf("nmmflex: Threads must be 0 or more, got %d", o.Threads)
	}
	n, m := 0, 0
	if y != nil {
		n = y.Rows
	}
	if z != nil {
		m = z.Cols
	}
	for _, c := range []struct {
		name       string
		matrix     *Matrix
		rows, cols int
		missing    bool // NaN allowed
	}{
		{"X", x, x.Rows, x.Cols, true},
		{"Y", y, n, x.Cols, true},
		{"Z", z, x.Rows, m, true},
		{"FixedW", o.FixedW, x.Rows, k, false}, {"InitialW", o.InitialW, x.Rows, k, false},
		{"FixedH", o.FixedH, k, x.Cols, false}, {"InitialH", o.InitialH, k, x.Cols, false},
		{"FixedA", o.FixedA, n, k, false}, {"InitialA", o.InitialA, n, k, false},
		{"FixedB", o.FixedB, k, m, false}, {"InitialB", o.InitialB, k, m, false},
		{"PartialW", o.PartialW, x.Rows, k, true},
		{"PartialH", o.PartialH, k, x.Cols, true},
	} {
		if c.matrix == nil {
			continue
		}
		if c.matrix.Rows != c.rows || c.matrix.Cols != c.cols ||
			len(c.matrix.Data) != c.rows*c.cols || len(c.matrix.Data) == 0 {
			return fmt.Errorf("nmmflex: %s is %dx%d, expected %dx%d", c.name,
				c.matrix.Rows, c.matrix.Cols, c.rows, c.cols)
		}
		signal := false
		for _, v := range c.matrix.Data {
			if v < 0 || math.IsInf(v, 0) || (math.IsNaN(v) && !c.missing) {
				return fmt.Errorf("nmmflex: %s contains %g", c.name, v)
			}
			signal = signal || v > 0
		}
		if !signal && (c.matrix == x || c.matrix == y || c.matrix == z) {
			return fmt.Errorf("nmmflex: %s has no value above 0", c.name)
		}
	}
	return nil
}

// splitMix64 is a small random generator; the Rust version uses the same
// one, so equal seeds give equal starting values.
type splitMix64 uint64

func (s *splitMix64) float64() float64 {
	*s += 0x9e3779b97f4a7c15
	v := uint64(*s)
	v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9
	v = (v ^ (v >> 27)) * 0x94d049bb133111eb
	return float64((v^(v>>31))>>11) / (1 << 53)
}
