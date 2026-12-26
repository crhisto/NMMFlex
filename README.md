[![Python package](https://github.com/crhisto/NMMFlex/actions/workflows/python-app.yml/badge.svg)](https://github.com/crhisto/NMMFlex/actions/workflows/python-app.yml)
[![Go package](https://github.com/crhisto/NMMFlex/actions/workflows/go.yml/badge.svg)](https://github.com/crhisto/NMMFlex/actions/workflows/go.yml)
[![Rust package](https://github.com/crhisto/NMMFlex/actions/workflows/rust.yml/badge.svg)](https://github.com/crhisto/NMMFlex/actions/workflows/rust.yml)

# NMMFlex: A Comprehensive Non-negative Multiple Matrix Factorization (NMMF) Solution

<!-- Diagram with NMMFlex -->
<br />
<div align="center">
    <img src="images/NMMFlex.png" alt="Logo" width="300" height="150">
</div>

## Overview
Welcome to NMMFlex, a repository designed to house a robust implementation of the Non-negative Multiple Matrix Factorization (NMMF) algorithm. The original version, proposed by Takeuchi et al. in 2013, has been meticulously refined and enhanced to augment its potential.

The NMMF algorithm excels at factoring a specified matrix into two non-negative matrices, enabling efficient matrix approximation within non-negativity constraints. With applicability in diverse areas such as image processing, recommendation systems, and text mining, NMMF continues to prove its relevance and value.

<!-- Diagram with NMMFlex generic configuration -->
<br />
<div align="center">
    <img src="images/NMMFlex_matrix.jpg" alt="Logo" width="500" height="300">
</div>

## Languages
The same model is available in several languages. The Go and Rust versions are tested against the answers of the Python package.

| Language | Where | When to use it |
|---|---|---|
| Python | [NMMFlexPy](NMMFlexPy/src) | The reference version, with every feature, grid search and an optional PyTorch backend. |
| R | [DecoFlex](https://github.com/crhisto/DecoFlex) (separate project) | Cell-type deconvolution from R. It runs the Python package through `reticulate`. |
| Go | [NMMFlexGo](NMMFlexGo) | Inside Go programs, using only the standard library. |
| Rust | [NMMFlexRust](NMMFlexRust) | The fastest version, without dependencies. |

<!-- Diagram with NMMFlexPy -->
<br />
<div align="center">
    <img src="images/NMMFlexPy.png" alt="Logo" width="300" height="150">
</div>

An R interface to NMMFlexPy is maintained as a separate project,
[**DecoFlex**](https://github.com/crhisto/DecoFlex), which wraps this
package via `reticulate` and adds the cell-type deconvolution workflow
on top of it. If you want to use the algorithm from R, start there.

<!-- Diagram with DecoFlex (R interface) -->
<br />
<div align="center">
    <img src="images/NMMFlexR.png" alt="DecoFlex (R interface)" width="300" height="150">
</div>

[**NMMFlexGo**](NMMFlexGo) is the same model written in Go, using only the
standard library. It gives the same answers as NMMFlexPy and is 4 to 6 times
faster on medium and larger problems. If you want to use the algorithm from Go,
start there.

<!-- Diagram with NMMFlexGo -->
<br />
<div align="center">
    <img src="images/NMMFlexGo.png" alt="NMMFlexGo" width="344" height="150">
</div>

[**NMMFlexRust**](NMMFlexRust) is the same model written in Rust, without
dependencies. It gives the same answers as NMMFlexPy and is the fastest version,
7 to 10 times faster on medium and larger problems. If you want to use the
algorithm from Rust, start there.

<!-- Diagram with NMMFlexRust -->
<br />
<div align="center">
    <img src="images/NMMFlexRust.png" alt="NMMFlexRust" width="396" height="150">
</div>

The algorithm factorizes a given matrix into two non-negative matrices that approximate the original matrix. NMMF has proven effective in various applications such as deconvolution of omic data (see [DecoFlex](https://github.com/crhisto/DecoFlex)), image processing, recommendation systems, and text mining.

## Installation and Guidance
- [NMMFlexPy](NMMFlexPy/src): Python implementation — see the package README for installation and usage examples.
- [NMMFlexGo](NMMFlexGo): Go implementation — see its README for installation, usage and differences from Python.
- [NMMFlexRust](NMMFlexRust): Rust implementation — see its README for installation, usage and differences from Python.
- [DecoFlex](https://github.com/crhisto/DecoFlex): R interface and deconvolution workflow — installation instructions live in that repository.

Please navigate to the specific README files in these subdirectories for step-by-step installation guidelines and detailed usage instructions.

## Benchmarks
Median seconds for the same factorization, from the same starting values, using every CPU (4 cores). All versions give the same result.

| Problem | Python | R (DecoFlex) | Go | Rust |
|---|---:|---:|---:|---:|
| 5000 × 200, 50 iterations | 1.55 | 1.93 | 0.40 | 0.23 |
| Same, with 30% zeros | 6.78 | 6.70 | 0.36 | 0.22 |
| 20000 × 300, 20 iterations | 4.74 | 5.42 | 0.98 | 0.55 |

On medium and larger problems, Rust is 7 to 10 times faster than Python and Go 4 to 6 times; with zeros or missing values, 30 and 19 times. Using the package through R adds a small cost per call for copying the data, which does not grow with the number of iterations. On data made from known factors, every version recovers W, H, A and B from X, Y and Z, and on real tissues mixed in a lab the proportions are off by 0.04 on average when W is known. The checks also cover W or H known only in part. See [BENCHMARKS.md](BENCHMARKS.md) for the plots, the accuracy checks, the method and how to run it yourself.

## Citing our Work
If this NMMF implementation proves valuable for your research or projects, we kindly ask you to cite the original work in your publications and also our publication, as per the following:
- Cardona, C., & Schweikert, G. et al (2023). DecoFlex: a flexible joined cell-type decomposition with multiomic epigenetic data. (Manuscript in the process of review for submission and forthcoming publication).
- Takeuchi, M., Igarashi, Y., & Tanaka, T. (2013). [Non-Negative Multiple Matrix Factorization](https://www.ijcai.org/Proceedings/13/Papers/254.pdf). Proceedings of the Twenty-Third International Joint Conference on Artificial Intelligence. 2013

## Contributing
We warmly welcome contributions to the development of our NMMF algorithm implementation. If you discover any issues, have recommendations for enhancements, or wish to contribute new features, please feel free to open an issue or submit a pull request.

## Licensing
This project falls under the GNU General Public License (GPL). The full license text can be found within the [LICENSE](./LICENSE) file.

## Reach Out
Should you have any inquiries or require further assistance, we encourage you to get in touch:
- Crhistian Cardona: [crhisto@gmail.com](mailto:crhisto@gmail.com)

We truly appreciate your interest in our NMMF algorithm implementation and eagerly look forward to your feedback.

Happy multiple matrix factorizing!
