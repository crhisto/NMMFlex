# Benchmarks

How long the same factorization takes in Python, in R (through
[DecoFlex](https://github.com/crhisto/DecoFlex), which runs the Python
package), in Go and in Rust.

## Results

Median seconds of 3 runs; lower is better.

| Version | small | medium | medium, 30% zeros | medium, X + Y + Z | large |
|---|---:|---:|---:|---:|---:|
| Python, 1 thread | 0.162 | 1.576 | 6.314 | 2.574 | 5.038 |
| Python | 0.156 | 1.627 | 6.551 | 2.525 | 4.907 |
| R (DecoFlex) | 0.193 | 1.853 | 6.716 | 2.942 | 5.587 |
| Go, 1 thread | 0.117 | 1.561 | 1.508 | 2.590 | 4.349 |
| Go | 0.039 | 0.411 | 0.355 | 0.707 | 1.007 |
| Rust, 1 thread | 0.059 | 0.754 | 0.938 | 1.252 | 2.007 |
| Rust | 0.040 | 0.233 | 0.223 | 0.382 | 0.559 |

Rows without "1 thread" use the default of each version, which is every CPU.

- **Rust** is 4 to 9 times faster than Python on data without zeros, and
  **Go** 4 to 5 times. With one thread, Rust is still 2 to 3 times faster,
  while Go is about as fast as Python on all but the small problem.
- **Threads** make no difference in Python: only its matrix products use
  them, and most of the time goes to the element-by-element steps.
- **Zeros or missing values** make Python about 4 times slower, because it
  then switches to a separate code path. Go and Rust have a single path, so
  there they are 18 and 29 times faster than Python.

## Does R add extra time?

Yes, a little on every call, and more when the session starts:

| | small | medium | medium, 30% zeros | medium, X + Y + Z | large |
|---|---:|---:|---:|---:|---:|
| Extra seconds per call, R against Python | 0.04 | 0.23 | 0.17 | 0.42 | 0.68 |

- The extra time goes to copying the matrices from R to Python and the
  results back, so it depends on their size, **not on the number of
  iterations**. On the medium problem it was 0.33, 0.16 and 0.10 s for 10, 50
  and 150 iterations; that spread is measurement noise. The longer a run, the
  less it matters.
- Loading DecoFlex and the Python package takes 10.5 s once per R session.
  Loading the package from Python takes 2.7 s.

## How it was measured

| Problem | X | Y | Z | k | Iterations |
|---|---|---|---|---:|---:|
| small | 500 × 50 | – | – | 4 | 200 |
| medium | 5000 × 200 | – | – | 8 | 50 |
| medium, 30% zeros | 5000 × 200 | – | – | 8 | 50 |
| medium, X + Y + Z | 5000 × 200 | 2000 × 200 | 5000 × 50 | 8 | 50 |
| large | 20000 × 300 | – | – | 10 | 20 |

- Every version reads the same files, starts from the same W, H, A and B, and
  runs the same number of iterations. The benchmark stops if any version finds
  a different H (relative difference above 1e-6).
- The time covers one call to the main function, without reading files. A first
  run that is not counted warms everything up.
- Python and R use the same Python installation, so the difference between them
  is only what R adds.
- The data is simulated: random factors multiplied, plus 10% noise.

Measured on 26 December 2026 on a MacBook with an Intel Core i5-1038NG7 (4
cores, 8 threads) and 16 GB of memory, macOS 26.7.3, in normal use. Python
3.9.16 with numpy 1.24.3 (OpenBLAS) and pandas 2.0.2; R 4.2.1 with reticulate
1.30 and DecoFlex 0.1.0; Go 1.27.4; Rust 1.101.0. Expect other numbers on other
machines. The PyTorch backend is not included; see the
[NMMFlexPy README](NMMFlexPy/src/README.md#backend-performance) for it.

## Run it yourself

```shell
pip install -r NMMFlexPy/requirements.txt
python benchmarks/run.py
```

Go, Rust and R take part when `go`, `cargo`, and `Rscript` with DecoFlex are
installed. Use `--python PATH` to choose the interpreter for Python and R; the
installed reticulate has to support its version (reticulate 1.30 failed with
Python 3.12). Give problem names, such as `small medium`, to run only those.
