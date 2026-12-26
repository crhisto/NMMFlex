[![Go package](https://github.com/crhisto/NMMFlex/actions/workflows/go.yml/badge.svg)](https://github.com/crhisto/NMMFlex/actions/workflows/go.yml)

<!-- PROJECT LOGO -->
<br />
<div align="center">
    <img src="../images/NMMFlexGo.png" alt="NMMFlexGo" width="344" height="150">
</div>

# NMMFlex in Go (NMMFlexGo)

The NMMFlex model in Go, using only the standard library. It gives the same
answers as the Python package, [NMMFlexPy](../NMMFlexPy/src).

It finds non-negative factors `X ≈ W·H`, and optionally `Y ≈ A·H` and
`Z ≈ W·B`, that lower `gamma·D(X|WH) + alpha·D(Y|AH) + beta·D(Z|WB)`.

## Installation

Go 1.22 or newer is required.

```shell
go get github.com/crhisto/NMMFlex/NMMFlexGo@main
```

## Usage

```go
package main

import (
	"fmt"
	"log"

	nmmflex "github.com/crhisto/NMMFlex/NMMFlexGo"
)

func main() {
	// 4 genes (rows) x 3 samples (columns)
	x, err := nmmflex.FromRows([][]float64{
		{0.9, 0.2, 0.5},
		{0.4, 0.5, 0.4},
		{0.1, 0.8, 0.5},
		{0.7, 0.3, 0.6},
	})
	if err != nil {
		log.Fatal(err)
	}

	opts := nmmflex.DefaultOptions()
	opts.MaxIterations = 500
	opts.Seed = 1

	result, err := nmmflex.Deconvolve(x, nil, nil, 2, opts)
	if err != nil {
		log.Fatal(err)
	}
	for i := 0; i < result.H.Rows; i++ {
		fmt.Printf("component %d: %.3f\n", i, result.H.Row(i))
	}
	fmt.Println("iterations:", result.Iterations)
}
```

Always start from `DefaultOptions()`: an empty `Options{}` has every weight
at 0.

### More matrices

Give Y (same columns as X) with `opts.Alpha`, and Z (same rows as X) with
`opts.Beta`:

```go
opts.Alpha, opts.Beta = 0.5, 0.3
result, err := nmmflex.Deconvolve(x, y, z, k, opts)
```

`GridSearch(x, y, z, k, alphas, betas, opts)` runs every pair of weights.

### Known values

- `FixedW`, `FixedH`, `FixedA`, `FixedB` keep a whole factor as given, for
  example a reference of known cell types in `FixedW`.
- `PartialW` and `PartialH` hold some known values, with `math.NaN()` in the
  cells to estimate. `ScaleW` sets how the estimated cells of W are scaled.

### Options

| Go | Python | Default |
|---|---|---|
| `Gamma`, `Alpha`, `Beta` | `gamma`, `alpha`, `beta` | 1, 0, 0 |
| `MaxIterations` | `max_iterations` | 200 |
| `DeltaThreshold` | `delta_threshold` | 1e-10 |
| `ProportionsH` | `proportion_constraint_h` | true |
| `AlphaRegularizerW` | `alpha_regularizer_w` | 0 |
| `FixedW`, … | `fixed_w`, … | none |
| `InitialW`, … | `initialized_w`, … | random |
| `PartialW`, `PartialH` | `partial_w_fixed` and `w_mask_fixed`, `partial_h_fixed` and `h_mask_fixed` | none |
| `PartialEvery` | `batches_partial_fixed` | 1 |
| `ScaleW` | `scale_w_unfixed_col` | `ScaleNone` |
| `ConstraintW`, `ConstraintA` | `constraint_type_w` and `constraint_value_w`, … | none |
| `Seed` | – | 0 |
| `Threads` | – | 0 (every CPU) |

The number of threads never changes the result. Equal seeds give the same
random start as in the [Rust version](../NMMFlexRust).

## Differences from the Python package

- Not included: `regularize_w`, `init_method_*` other than uniform random,
  the PyTorch backend and the older `run_deconvolution`.
- Matrices have no row or column names.
- A sample whose values are all 0 gets `NaN` proportions; Python returns -1.
- A fixed A or B is returned as given; Python returns zeros for it.

As in Python, W and H are updated at the same time. That settles with
`ProportionsH`, but without it the divergence can keep swinging between two
values.

## Tests

```shell
cd NMMFlexGo
go test ./...
```

The tests solve the problems in [reference_cases](../reference_cases) and
compare the answers with those of the Python package. See
[BENCHMARKS.md](../BENCHMARKS.md) for the speed.
