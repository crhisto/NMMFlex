package nmmflex

import (
	"math"
	"sync"
	"sync/atomic"
)

const (
	// maxBlocks is fixed, not tied to the number of threads, so results
	// are identical whatever the number of threads.
	maxBlocks = 16
	// Below this many multiplications, starting goroutines costs more
	// than it saves.
	parallelWork = 100_000
)

// term is one part of the model, target ≈ left · right.
type term struct {
	target     *Matrix // missing values replaced by 0
	divergence float64
	leftNum    *Matrix // (target / estimate) · rightᵀ
	rightNum   *Matrix // leftᵀ · (target / estimate)

	estimates [][]float64 // one row of the estimate per block
	partial   []*Matrix   // rightNum per block
	sums      []float64   // divergence per block
	threads   int
}

func newTerm(target *Matrix, k, threads int) *term {
	t := &term{
		target:   target.Clone(),
		leftNum:  NewMatrix(target.Rows, k),
		rightNum: NewMatrix(k, target.Cols),
		threads:  threads,
	}
	for i, v := range t.target.Data {
		if math.IsNaN(v) {
			t.target.Data[i] = 0
		}
	}
	blocks := min(maxBlocks, target.Rows)
	t.sums = make([]float64, blocks)
	for b := 0; b < blocks; b++ {
		t.partial = append(t.partial, NewMatrix(k, target.Cols))
		t.estimates = append(t.estimates, make([]float64, target.Cols))
	}
	if target.Rows*target.Cols*k < parallelWork {
		t.threads = 1
	}
	return t
}

// evaluate computes the divergence and the numerators of the updates in
// one pass over the target.
func (t *term) evaluate(left, right *Matrix) {
	blocks := len(t.sums)
	if workers := min(t.threads, blocks); workers <= 1 {
		for b := 0; b < blocks; b++ {
			t.block(b, left, right)
		}
	} else {
		var next atomic.Int64
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for b := int(next.Add(1)) - 1; b < blocks; b = int(next.Add(1)) - 1 {
					t.block(b, left, right)
				}
			}()
		}
		wg.Wait()
	}
	t.divergence = 0
	clear(t.rightNum.Data)
	for b, sum := range t.sums {
		t.divergence += sum
		addScaled(t.rightNum.Data, t.partial[b].Data, 1)
	}
}

func (t *term) block(b int, left, right *Matrix) {
	blocks := len(t.sums)
	row, partial := t.estimates[b], t.partial[b]
	clear(partial.Data)
	sum := 0.0
	for i := b * left.Rows / blocks; i < (b+1)*left.Rows/blocks; i++ {
		weights := left.Row(i)
		clear(row)
		for k, weight := range weights {
			addScaled(row, right.Row(k), weight)
		}
		// From here on, row holds target / estimate.
		for j, x := range t.target.Row(i) {
			estimate := row[j]
			sum += estimate - x
			if x == 0 || estimate == 0 {
				row[j] = 0
				continue
			}
			ratio := x / estimate
			sum += x * math.Log(ratio)
			row[j] = ratio
		}
		numerators := t.leftNum.Row(i)
		for k, weight := range weights {
			numerators[k] = dot(row, right.Row(k))
			addScaled(partial.Row(k), row, weight)
		}
	}
	t.sums[b] = sum
}

func dot(a, b []float64) float64 {
	b = b[:len(a)]
	sum := 0.0
	for j, v := range a {
		sum += v * b[j]
	}
	return sum
}
