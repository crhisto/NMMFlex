[![Rust package](https://github.com/crhisto/NMMFlex/actions/workflows/rust.yml/badge.svg)](https://github.com/crhisto/NMMFlex/actions/workflows/rust.yml)

<!-- PROJECT LOGO -->
<br />
<div align="center">
    <img src="../images/NMMFlexRust.png" alt="NMMFlexRust" width="396" height="150">
</div>

# NMMFlex in Rust (NMMFlexRust)

The NMMFlex model in Rust, without dependencies or unsafe code. It gives the
same answers as the Python package, [NMMFlexPy](../NMMFlexPy/src).

It finds non-negative factors `X ≈ W·H`, and optionally `Y ≈ A·H` and
`Z ≈ W·B`, that lower `gamma·D(X|WH) + alpha·D(Y|AH) + beta·D(Z|WB)`.

## Installation

Rust 1.79 or newer is required ([rustup.rs](https://rustup.rs)). Add this to
your `Cargo.toml`:

```toml
[dependencies]
nmmflex = { git = "https://github.com/crhisto/NMMFlex" }
```

## Usage

```rust
use nmmflex::{deconvolve, Matrix, Options};

fn main() -> Result<(), nmmflex::Error> {
    // 4 genes (rows) x 3 samples (columns)
    let x = Matrix::from_vec(
        4,
        3,
        vec![
            0.9, 0.2, 0.5, //
            0.4, 0.5, 0.4, //
            0.1, 0.8, 0.5, //
            0.7, 0.3, 0.6,
        ],
    );

    let options = Options {
        max_iterations: 500,
        seed: 1,
        ..Options::default()
    };
    let result = deconvolve(&x, None, None, 2, &options)?;

    for i in 0..result.h.rows() {
        println!("component {i}: {:.3?}", result.h.row(i));
    }
    println!("iterations: {}", result.iterations);
    Ok(())
}
```

Build with `--release`; a debug build is many times slower.

### More matrices

Give Y (same columns as X) with `alpha`, and Z (same rows as X) with `beta`:

```rust
let options = Options { alpha: 0.5, beta: 0.3, ..Options::default() };
let result = deconvolve(&x, Some(&y), Some(&z), k, &options)?;
```

`grid_search(&x, y, z, k, &alphas, &betas, &options)` runs every pair of
weights.

### Known values

- `fixed_w`, `fixed_h`, `fixed_a`, `fixed_b` keep a whole factor as given, for
  example a reference of known cell types in `fixed_w`.
- `partial_w` and `partial_h` hold some known values, with `f64::NAN` in the
  cells to estimate. `scale_w` sets how the estimated cells of W are scaled.

### Options

| Rust | Python | Default |
|---|---|---|
| `gamma`, `alpha`, `beta` | `gamma`, `alpha`, `beta` | 1, 0, 0 |
| `max_iterations` | `max_iterations` | 200 |
| `delta_threshold` | `delta_threshold` | 1e-10 |
| `proportions_h` | `proportion_constraint_h` | true |
| `alpha_regularizer_w` | `alpha_regularizer_w` | 0 |
| `fixed_w`, … | `fixed_w`, … | none |
| `initial_w`, … | `initialized_w`, … | random |
| `partial_w`, `partial_h` | `partial_w_fixed` and `w_mask_fixed`, `partial_h_fixed` and `h_mask_fixed` | none |
| `partial_every` | `batches_partial_fixed` | 1 |
| `scale_w` | `scale_w_unfixed_col` | `ScaleMode::None` |
| `constraint_w`, `constraint_a` | `constraint_type_w` and `constraint_value_w`, … | none |
| `seed` | – | 0 |
| `threads` | – | 0 (every CPU) |

The number of threads never changes the result. Equal seeds give the same
random start as in the [Go version](../NMMFlexGo).

## Differences from the Python package

- Not included: `regularize_w`, `init_method_*` other than uniform random,
  the PyTorch backend and the older `run_deconvolution`.
- Matrices have no row or column names.
- A sample whose values are all 0 gets `NaN` proportions; Python returns -1.
- A fixed A or B is returned as given; Python returns zeros for it.

As in Python, W and H are updated at the same time. That settles with
`proportions_h`, but without it the divergence can keep swinging between two
values.

## Tests

```shell
cd NMMFlexRust
cargo test --release
```

The tests solve the problems in [reference_cases](../reference_cases) and
compare the answers with those of the Python package. See
[BENCHMARKS.md](../BENCHMARKS.md) for the speed.
