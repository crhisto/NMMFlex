# Benchmarks

How fast the same factorization is in Python, in R (through
[DecoFlex](https://github.com/crhisto/DecoFlex), which runs the Python
package), in Go and in Rust, and how close the results are to answers that are
known beforehand.

## Conclusions

- **All versions give the same result**, so the choice is only about speed and
  the language you work in.
- **The results are right** where the answer is known. From X, Y and Z alone,
  every version recovers all four factors, W, H, A and B.
- **Part of W or H can be given**, and every version then finds the rest. In R,
  pass `scale_w_unfixed_col = NULL` when part of W is given: the scaling that
  DecoFlex asks for by default made the results much worse.
- **Rust is the fastest**: 7 to 10 times faster than Python on the medium and
  larger problems. **Go** is 4 to 6 times faster.
- **With zeros or missing values** the difference is much larger: 30 times for
  Rust and 19 times for Go.
- **R adds little to Python**: less than a second per call, plus about 10
  seconds once per session. For long runs it makes no real difference.
- **On real lab mixtures** with known proportions, the mean error is 0.04 when
  W is known. When W has to be estimated too, it is 0.07 to 0.14 and depends on
  the random start.

## Speed

Median seconds of 3 runs; lower is better.

| Version | small | medium | medium, 30% zeros | medium, X + Y + Z | large | tumors, X + Y |
|---|---:|---:|---:|---:|---:|---:|
| Python, 1 thread | 0.149 | 1.561 | 6.377 | 2.642 | 4.880 | 4.286 |
| Python | 0.152 | 1.554 | 6.779 | 2.512 | 4.740 | 4.143 |
| R (DecoFlex) | 0.202 | 1.929 | 6.703 | 2.913 | 5.422 | 4.865 |
| Go, 1 thread | 0.120 | 1.585 | 1.491 | 2.604 | 4.278 | 2.877 |
| Go | 0.047 | 0.399 | 0.357 | 0.637 | 0.976 | 0.709 |
| Rust, 1 thread | 0.060 | 0.756 | 0.942 | 1.234 | 1.990 | 1.709 |
| Rust | 0.046 | 0.228 | 0.225 | 0.369 | 0.553 | 0.435 |

Times faster than Python (the "Python" row above); below 1 is slower.

| Version | small | medium | medium, 30% zeros | medium, X + Y + Z | large | tumors, X + Y |
|---|---:|---:|---:|---:|---:|---:|
| Python, 1 thread | 1.0 | 1.0 | 1.1 | 1.0 | 1.0 | 1.0 |
| R (DecoFlex) | 0.8 | 0.8 | 1.0 | 0.9 | 0.9 | 0.9 |
| Go, 1 thread | 1.3 | 1.0 | 4.5 | 1.0 | 1.1 | 1.4 |
| Go | 3.2 | 3.9 | 19.0 | 3.9 | 4.9 | 5.8 |
| Rust, 1 thread | 2.5 | 2.1 | 7.2 | 2.0 | 2.4 | 2.4 |
| Rust | 3.3 | 6.8 | 30.2 | 6.8 | 8.6 | 9.5 |

Rows without "1 thread" use the default of each version, which is every CPU.

![Times faster than Python for each problem](benchmarks/results/speedup.png)

- **Threads** make no difference in Python: only its matrix products use
  them, and most of the time goes to the element-by-element steps.
- **Zeros or missing values** make Python about 4 times slower, because it
  then switches to a separate code path. Go and Rust have a single path.
- Every CPU instead of one makes Go about 4 times faster and Rust 3 to 4 times.
  On the small problem it is only 2.5 and 1.3 times.

## Does R add extra time?

Yes, a little on every call, and more when the session starts:

| | small | medium | medium, 30% zeros | medium, X + Y + Z | large | tumors, X + Y |
|---|---:|---:|---:|---:|---:|---:|
| Extra seconds per call, R against Python | 0.05 | 0.38 | none | 0.40 | 0.68 | 0.72 |

- The extra time goes to copying the matrices from R to Python and the
  results back, so it depends on their size, **not on the number of
  iterations**. In a separate test on the medium problem it was 0.33, 0.16 and
  0.10 s for 10, 50 and 150 iterations; that spread is measurement noise. The
  longer a run, the less it matters.
- Loading DecoFlex and the Python package takes 10.1 s once per R session.
  Loading the package from Python takes 2.7 s.

## Is the result right?

### The full model: X, Y and Z together

X = W·H, Y = A·H and Z = W·B are made from known factors. Each version gets
only the three matrices and random starting values, and has to find all four
factors (1000 iterations, alpha = beta = 1). Mean absolute error, on values
between 0 and 1:

| Data | W | H | A | B |
|---|---:|---:|---:|---:|
| No noise | 0.00001 | 0.00002 | 0.00001 | 0.00002 |
| Up to 10% noise on every value | 0.0035 | 0.0008 | 0.0037 | 0.0040 |

The errors are the same in Python, R, Go and Rust.

![Values found against the true values of W, H, A and B](benchmarks/results/full_model.png)

This works because the data allows only one answer: half of the rows of W and A
belong to a single component, and some columns of H are almost pure. Without
such rows and columns, other factors can fit the three matrices just as well,
and no version could tell which ones are the true ones.

### Real tissues mixed in a lab

[GSE19830](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19830)
([Shen-Orr et al., 2010](https://pubmed.ncbi.nlm.nih.gov/20208531/)) has the
expression of rat liver, brain and lung, pure and in 11 mixtures of known
proportions, each measured three times. X holds the 33 mixtures (31099 probes,
converted from log2) and W the mean of the pure samples.

![Proportions found against those mixed in the lab](benchmarks/results/lab_mixtures.png)

| | Mean error | Largest error | Correlation: liver, brain, lung |
|---|---:|---:|---:|
| W from the pure samples | 0.041 | 0.088 | 0.997, 0.990, 0.996 |
| W unknown, one random start | 0.117 | 0.205 | 0.980, 0.925, 0.994 |

- Python, R, Go and Rust find the same proportions.
- The error is systematic, not random: brain is found 0.056 too high on average,
  liver 0.040 and lung 0.016 too low, while the three repeats of a mixture
  differ by 0.012 at most. Ordinary least squares, another method, has a similar
  mean error on this data (0.048), which points to the data and not to the
  algorithm.
- With W unknown the result depends on the random start. Four other starts gave
  errors from 0.07 to 0.14, and those with the lowest divergence were the
  closest. So try several starts and keep the one with the lowest divergence.

### When part of W or H is known

Often part of the answer is known before starting: the profile of some cell
types, some marker genes, or the proportions that were measured in some
samples. NMMFlex keeps those values and estimates the rest. This was tested on
X, Y and Z together, with two sets of mixtures whose W, H, A and B are known:

- **Simulated:** four cell types, with profiles estimated from the tumors
  described below. X is the methylation and Y the expression of 200 samples,
  and Z the methylation of 50 others, all with up to 10% noise (500 iterations).
- **Lab:** the rat tissues above. X and Y hold different probes of 22 mixtures,
  and Z the probes of X in the other 11 (200 iterations).

![Error of H for each part of W or H that is known](benchmarks/results/partial.png)

The error counts only the values of H that were not given. A and B are always
estimated: NMMFlex takes them whole or not at all, never in part.

- **Python, R, Go and Rust give the same result** in every case.
- **Do not scale W** when only part of it is known, unless the known part was
  scaled the same way. With `scale_w_unfixed_col='partial'` the estimated
  values of a cell type are divided by their root mean square, while the known
  ones stay in the units of the data. The two then no longer fit together, and
  the error was up to 30 times higher here. Python, Go and Rust do not scale
  by default. DecoFlex does, so in R pass `scale_w_unfixed_col = NULL`.
- **On the real mixtures, knowing some proportions helps most.** With the
  liver proportions or 25% of all proportions given, the error of the others
  falls from 0.090 to 0.012 and 0.013. That is even better than knowing all of
  W (0.044), probably because the pure samples do not add up exactly to the
  mixtures, and a W that is estimated can adapt to that.
- **The time stays the same.** In a separate test on one thread, giving a
  quarter of W, of H or of both did not make Go or Rust slower.
- **One cell type of W is not enough** to improve on knowing nothing. All but
  one is.
- **Try several starts.** Some end far from the best answer, most often when
  the known values are scattered over W or H. The results shown are from the
  start with the lowest divergence of 12.

### X alone, with W given

- **Exact data.** With X = W·H and W given, the error of H falls to 0.005 after
  100 iterations and 0.0005 after 300, in every version. Only the time differs:

  ![Error of H against time for each version](benchmarks/results/time_to_answer.png)

  The longest R and Python runs are within measurement noise of each other.

- **Noise.** 200 simulated mixtures of four cell types. W holds the methylation
  profile of each cell type, estimated from the tumors described below:

  | Noise on every value, up to | 0% | 5% | 10% | 20% | 40% |
  |---|---:|---:|---:|---:|---:|
  | Mean error of the proportions | 0.00002 | 0.0014 | 0.0027 | 0.0054 | 0.0108 |

- **Another algorithm.** On 150 real tumors, without the proportion constraint,
  scipy's general optimizer L-BFGS-B reaches a divergence of 1041.14930 and
  every version of NMMFlex 1041.14933. The two H differ by 0.0005 at most.
- **Another method.** With the constraint, the proportions of these tumors
  differ from those EDec estimated by 0.009 on average. EDec's own estimates
  for the other 150 tumors were used to build W, so this is not an independent
  proof.

### Do the versions agree?

In all of these checks, no value of any factor differs between two versions by
more than 1e-10 of its largest value. The tests of the Go and Rust versions also
compare 25 small problems with Python, covering fixed and partly known factors,
missing values, regularization and every scaling option.

## Which data can prove a result right?

Only data whose answer is known beforehand can. This is what was used, and
what could still be added:

| Data | Answer known? | What it shows |
|---|---|---|
| Generated X, Y and Z | Yes, all four factors | That the full model finds W, H, A and B |
| Generated and lab mixtures as X, Y and Z | Yes, all four factors | What it helps to know part of W or H |
| Generated X = W·H, no noise | Yes, H | How fast each version gets to the right H |
| Generated mixtures of cell profiles | Yes, the proportions | How noise in X changes the error |
| 300 tumors in `NMMFlexPy/tests/data` | No | Speed on real data, and agreement with other methods |
| [GSE19830](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19830), rat tissues | Yes, mixed in the lab | How close the result gets on real expression data |
| [GSE110554](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE110554), not used yet | Yes, mixed in the lab | Methylation of 6 blood cell types and 12 mixtures (218 MB) |

The proportions stored with the 300 tumors look like an answer, but they are
not measured: they are what EDec, another method, estimated from the same
methylation. A least-squares fit to that methylation gives them back to 7
digits. So they can only show that two methods agree.

## How it was measured

| Problem | X | Y | Z | k | Iterations |
|---|---|---|---|---:|---:|
| small | 500 × 50 | – | – | 4 | 200 |
| medium | 5000 × 200 | – | – | 8 | 50 |
| medium, 30% zeros | 5000 × 200 | – | – | 8 | 50 |
| medium, X + Y + Z | 5000 × 200 | 2000 × 200 | 5000 × 50 | 8 | 50 |
| large | 20000 × 300 | – | – | 10 | 20 |
| tumors, X + Y | 500 × 300 | 20466 × 300 | – | 4 | 20 |

- Every version reads the same files, starts from the same W, H, A and B, and
  runs the same number of iterations. The speed benchmark stops if any version
  finds different factors (relative difference above 1e-6), and the accuracy
  checks stop above 1e-6 of the largest value of a factor.
- The time covers one call to the main function, without reading files. A first
  run that is not counted warms everything up.
- Python and R use the same Python installation, so the difference between them
  is only what R adds.
- The tumors are the methylation (X) and gene expression (Y) of the test data.
  The other speed problems are simulated: random factors multiplied, plus 10%
  noise.

Measured on 26 December 2026 on a MacBook with an Intel Core i5-1038NG7 (4
cores, 8 threads) and 16 GB of memory, macOS 26.7.3, in normal use. Python
3.9.16 with numpy 1.24.3 (OpenBLAS) and pandas 2.0.2; R 4.2.1 with reticulate
1.30 and DecoFlex 0.1.0; Go 1.27.4; Rust 1.101.0. Expect other numbers on other
machines. The PyTorch backend is not included; see the
[NMMFlexPy README](NMMFlexPy/src/README.md#backend-performance) for it.

## Run it yourself

```shell
pip install -r NMMFlexPy/requirements.txt matplotlib
python benchmarks/run.py        # speed, about 8 minutes
curl --create-dirs -O --output-dir benchmarks/data \
  https://ftp.ncbi.nlm.nih.gov/geo/series/GSE19nnn/GSE19830/matrix/GSE19830_series_matrix.txt.gz
python benchmarks/accuracy.py   # accuracy, about 20 minutes
python benchmarks/plots.py
```

The file from NCBI (7 MB) has the lab mixtures and is not part of this
repository. The numbers and plots go to `benchmarks/results`. Go, Rust and R
take part when `go`, `cargo`, and `Rscript` with DecoFlex are installed. Use
`--python PATH` to choose the interpreter for Python and R; the installed
reticulate has to support its version (reticulate 1.30 failed with Python 3.12).
Give `run.py` problem names, such as `small medium`, to time only those, and
`accuracy.py` names of checks, such as `lab`, to redo only those.
