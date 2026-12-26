//! Flexible Non-negative Multiple Matrix Factorization, the model behind
//! the Python package NMMFlex.
//!
//! It finds non-negative factors with
//!
//! ```text
//! X ≈ W·H,  Y ≈ A·H,  Z ≈ W·B
//! ```
//!
//! that lower `gamma·D(X|WH) + alpha·D(Y|AH) + beta·D(Z|WB)`, where `D` is
//! the generalized Kullback-Leibler divergence (Takeuchi et al., IJCAI
//! 2013).
//!
//! ```
//! use nmmflex::{deconvolve, Matrix, Options};
//!
//! let x = Matrix::from_vec(3, 2, vec![0.9, 0.2, 0.4, 0.5, 0.1, 0.8]);
//! let result = deconvolve(&x, None, None, 2, &Options::default())?;
//! let first_sample: f64 = (0..2).map(|k| result.h[(k, 0)]).sum();
//! assert!((first_sample - 1.0).abs() < 1e-9);
//! # Ok::<(), nmmflex::Error>(())
//! ```

mod matrix;
mod term;

use matrix::add_scaled;
pub use matrix::Matrix;
use term::Term;

/// How the estimated cells of W are scaled when `partial_w` is used.
/// Scaling divides cells by their root mean square. Columns with no known
/// value are scaled in every mode except `None`, the default, which keeps W in
/// the units of X. The others only fit if the known columns were scaled that
/// way too.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ScaleMode {
    /// Unknown cells of a known column, by those cells.
    Partial,
    /// Unknown cells of a known column, by the whole column.
    Complete,
    /// Only columns with no known value.
    JustUnknown,
    /// No scaling.
    #[default]
    None,
}

/// A transformation applied to every column of W or A after each update.
/// All of them first map the column to [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    /// `1 / (1 + e^-v)`
    Sigmoid,
    /// `v` to this power
    Power(f64),
    /// `e^(v - 0.5)`, mapped to [0, 1] again
    Exp,
    /// `v`
    ZeroOne,
}

/// Settings of [`deconvolve`]. The defaults are those of the Python package.
#[derive(Clone, Debug)]
pub struct Options {
    /// Weight of the X term.
    pub gamma: f64,
    /// Weight of the Y term.
    pub alpha: f64,
    /// Weight of the Z term.
    pub beta: f64,
    pub max_iterations: usize,
    /// Stop when the divergence changes by this or less.
    pub delta_threshold: f64,
    /// Make every column of H sum to 1.
    pub proportions_h: bool,
    /// Pushes W towards 0 and 1.
    pub alpha_regularizer_w: f64,
    /// Factors that are kept as given.
    pub fixed_w: Option<Matrix>,
    pub fixed_h: Option<Matrix>,
    pub fixed_a: Option<Matrix>,
    pub fixed_b: Option<Matrix>,
    /// Starting values; random when `None`.
    pub initial_w: Option<Matrix>,
    pub initial_h: Option<Matrix>,
    pub initial_a: Option<Matrix>,
    pub initial_b: Option<Matrix>,
    /// Known values of W, with NaN in the cells to estimate.
    pub partial_w: Option<Matrix>,
    /// Known values of H, with NaN in the cells to estimate.
    pub partial_h: Option<Matrix>,
    /// Iterations between restoring the known values.
    pub partial_every: usize,
    pub scale_w: ScaleMode,
    pub constraint_w: Option<Constraint>,
    pub constraint_a: Option<Constraint>,
    /// For the random starting values.
    pub seed: u64,
    /// 0 uses every CPU; results do not depend on it.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            alpha: 0.0,
            beta: 0.0,
            max_iterations: 200,
            delta_threshold: 1e-10,
            proportions_h: true,
            alpha_regularizer_w: 0.0,
            fixed_w: None,
            fixed_h: None,
            fixed_a: None,
            fixed_b: None,
            initial_w: None,
            initial_h: None,
            initial_a: None,
            initial_b: None,
            partial_w: None,
            partial_h: None,
            partial_every: 1,
            scale_w: ScaleMode::None,
            constraint_w: None,
            constraint_a: None,
            seed: 0,
            threads: 0,
        }
    }
}

/// The divergence at the start of one iteration. Terms with weight 0 are
/// not computed and stay 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Step {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub total: f64,
    pub delta: f64,
}

/// The factors. `a`, `b` and the estimates of Y and Z are `None` when their
/// term has weight 0. The estimates are the ones the last divergence was
/// computed from, as in the Python package.
#[derive(Clone, Debug)]
pub struct Deconvolution {
    pub w: Matrix,
    pub h: Matrix,
    pub a: Option<Matrix>,
    pub b: Option<Matrix>,
    pub x_hat: Option<Matrix>,
    pub y_hat: Option<Matrix>,
    pub z_hat: Option<Matrix>,
    pub iterations: usize,
    pub divergence: f64,
    pub delta: f64,
    pub history: Vec<Step>,
}

/// Input that cannot be used, with the reason.
#[derive(Clone, Debug, PartialEq)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "nmmflex: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// A term of the model together with its weight and its other factor.
type Weighted<'a> = Option<(&'a Term, f64, &'a Matrix)>;

/// Factorizes X, and optionally Y (same columns as X) and Z (same rows as
/// X), into `k` components. NaN marks a missing value in X, Y or Z.
pub fn deconvolve(
    x: &Matrix,
    y: Option<&Matrix>,
    z: Option<&Matrix>,
    k: usize,
    options: &Options,
) -> Result<Deconvolution, Error> {
    let o = options;
    check(x, y, z, k, o)?;
    let threads = match o.threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    let mut rng = SplitMix64(o.seed);
    let mut start = |fixed: &Option<Matrix>, initial: &Option<Matrix>, rows, cols| {
        fixed
            .as_ref()
            .or(initial.as_ref())
            .cloned()
            .unwrap_or_else(|| {
                Matrix::from_vec(rows, cols, (0..rows * cols).map(|_| rng.next()).collect())
            })
    };

    let mut w = start(&o.fixed_w, &o.initial_w, x.rows(), k);
    let mut h = start(&o.fixed_h, &o.initial_h, k, x.cols());
    let y = y.filter(|_| o.alpha != 0.0);
    let z = z.filter(|_| o.beta != 0.0);
    let mut a = y.map(|y| start(&o.fixed_a, &o.initial_a, y.rows(), k));
    let mut b = z.map(|z| start(&o.fixed_b, &o.initial_b, k, z.cols()));
    let mut term_x = (o.gamma != 0.0).then(|| Term::new(x, k, threads));
    let mut term_y = y.map(|y| Term::new(y, k, threads));
    let mut term_z = z.map(|z| Term::new(z, k, threads));
    restore_known(&mut w, &o.partial_w);
    restore_known(&mut h, &o.partial_h);

    let mut empty_samples = Vec::new();
    let mut history: Vec<Step> = Vec::new();
    let mut previous = 1.0;
    let (x_hat, y_hat, z_hat) = loop {
        let mut step = Step::default();
        if let Some(t) = &mut term_x {
            t.evaluate(&w, &h);
            step.x = t.divergence;
        }
        if let (Some(t), Some(a)) = (&mut term_y, &a) {
            t.evaluate(a, &h);
            step.y = t.divergence;
        }
        if let (Some(t), Some(b)) = (&mut term_z, &b) {
            t.evaluate(&w, b);
            step.z = t.divergence;
        }
        step.total = o.gamma * step.x + o.alpha * step.y + o.beta * step.z;
        step.delta = (step.total - previous).abs();
        previous = step.total;
        let iteration = history.len();
        history.push(step);

        // A NaN also stops the loop.
        let last = step.delta.is_nan()
            || step.delta <= o.delta_threshold
            || iteration + 1 == o.max_iterations;
        let estimates = last.then(|| {
            (
                term_x.as_ref().map(|_| w.mul(&h)),
                a.as_ref().map(|a| a.mul(&h)),
                b.as_ref().map(|b| w.mul(b)),
            )
        });

        // Every update uses the factors from before this iteration.
        let in_x = |weight| term_x.as_ref().map(|t| (t, weight));
        let in_y = |weight| term_y.as_ref().zip(a.as_ref()).map(|(t, a)| (t, weight, a));
        let in_z = |weight| term_z.as_ref().zip(b.as_ref()).map(|(t, b)| (t, weight, b));
        let new_w = o.fixed_w.is_none().then(|| {
            let from_x = in_x(o.gamma).map(|(t, weight)| (t, weight, &h));
            let mut w = update_left(&w, o.alpha_regularizer_w, [from_x, in_z(o.beta)]);
            apply_constraint(&mut w, o.constraint_w);
            if let Some(known) = &o.partial_w {
                scale_unknown(&mut w, known, o.scale_w);
            }
            w
        });
        let new_h = o.fixed_h.is_none().then(|| {
            let from_x = in_x(o.gamma).map(|(t, weight)| (t, weight, &w));
            let mut h = update_right(&h, [from_x, in_y(o.alpha)]);
            if o.proportions_h {
                empty_samples = to_proportions(&mut h);
            }
            h
        });
        let new_a = a
            .as_ref()
            .zip(term_y.as_ref())
            .filter(|_| o.fixed_a.is_none());
        let new_a = new_a.map(|(a, t)| {
            let mut a = update_left(a, 0.0, [Some((t, 1.0, &h)), None]);
            apply_constraint(&mut a, o.constraint_a);
            a
        });
        let new_b = b
            .as_ref()
            .zip(term_z.as_ref())
            .filter(|_| o.fixed_b.is_none());
        let new_b = new_b.map(|(b, t)| update_right(b, [Some((t, 1.0, &w)), None]));

        w = new_w.unwrap_or(w);
        h = new_h.unwrap_or(h);
        a = new_a.or(a);
        b = new_b.or(b);
        if iteration % o.partial_every == 0 {
            restore_known(&mut w, &o.partial_w);
            restore_known(&mut h, &o.partial_h);
        }
        if let Some(estimates) = estimates {
            break estimates;
        }
    };

    // A sample without any signal has no defined proportions.
    for j in (0..empty_samples.len()).filter(|&j| empty_samples[j]) {
        for i in 0..k {
            if o.partial_h
                .as_ref()
                .map_or(true, |known| known[(i, j)].is_nan())
            {
                h[(i, j)] = f64::NAN;
            }
        }
    }
    Ok(Deconvolution {
        w,
        h,
        a,
        b,
        x_hat,
        y_hat,
        z_hat,
        iterations: history.len(),
        divergence: previous,
        delta: history[history.len() - 1].delta,
        history,
    })
}

/// The result for one pair of weights.
#[derive(Clone, Debug)]
pub struct GridResult {
    pub alpha: f64,
    pub beta: f64,
    pub result: Deconvolution,
}

/// Runs [`deconvolve`] for every pair of alpha and beta. An empty list
/// stands for a weight of 0. Random starting values are the same for every
/// pair.
pub fn grid_search(
    x: &Matrix,
    y: Option<&Matrix>,
    z: Option<&Matrix>,
    k: usize,
    alphas: &[f64],
    betas: &[f64],
    options: &Options,
) -> Result<Vec<GridResult>, Error> {
    let or_zero = |list: &[f64]| {
        if list.is_empty() {
            vec![0.0]
        } else {
            list.to_vec()
        }
    };
    let mut results = Vec::new();
    for &alpha in &or_zero(alphas) {
        for &beta in &or_zero(betas) {
            let options = Options {
                alpha,
                beta,
                ..options.clone()
            };
            let result = deconvolve(x, y, z, k, &options)?;
            results.push(GridResult {
                alpha,
                beta,
                result,
            });
        }
    }
    Ok(results)
}

/// The multiplicative update of the factor on the left of one or two terms.
/// Without any term the factor has no data and stays as it is.
fn update_left(m: &Matrix, regularizer: f64, terms: [Weighted; 2]) -> Matrix {
    let mut out = m.clone();
    if terms.iter().all(Option::is_none) {
        return out;
    }
    let mut up = Matrix::new(m.rows(), m.cols());
    let mut down = vec![0.0; m.cols()];
    for (term, weight, right) in terms.into_iter().flatten() {
        add_scaled(up.data_mut(), term.left_num.data(), weight);
        add_scaled(&mut down, &right.row_sums(), weight);
    }
    for i in 0..m.rows() {
        for ((v, &up), &down) in out.row_mut(i).iter_mut().zip(up.row(i)).zip(&down) {
            *v *= ratio_or_zero(up, down + regularizer * *v * (1.0 - *v));
        }
    }
    out
}

/// `update_left` for the factor on the right.
fn update_right(m: &Matrix, terms: [Weighted; 2]) -> Matrix {
    let mut out = m.clone();
    if terms.iter().all(Option::is_none) {
        return out;
    }
    let mut up = Matrix::new(m.rows(), m.cols());
    let mut down = vec![0.0; m.rows()];
    for (term, weight, left) in terms.into_iter().flatten() {
        add_scaled(up.data_mut(), term.right_num.data(), weight);
        add_scaled(&mut down, &left.col_sums(), weight);
    }
    for (k, &down) in down.iter().enumerate() {
        for (v, &up) in out.row_mut(k).iter_mut().zip(up.row(k)) {
            *v *= ratio_or_zero(up, down);
        }
    }
    out
}

fn ratio_or_zero(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        0.0
    } else {
        a / b
    }
}

/// Makes the columns sum to 1 and reports the columns that are all zero,
/// which it leaves unchanged.
fn to_proportions(h: &mut Matrix) -> Vec<bool> {
    let sums = h.col_sums();
    for i in 0..h.rows() {
        for (v, &sum) in h.row_mut(i).iter_mut().zip(&sums) {
            *v = ratio_or_zero(*v, sum);
        }
    }
    sums.iter().map(|&sum| sum == 0.0).collect()
}

fn restore_known(m: &mut Matrix, known: &Option<Matrix>) {
    if let Some(known) = known {
        for (v, &known) in m.data_mut().iter_mut().zip(known.data()) {
            if !known.is_nan() {
                *v = known;
            }
        }
    }
}

fn scale_unknown(w: &mut Matrix, known: &Matrix, mode: ScaleMode) {
    if mode == ScaleMode::None {
        return;
    }
    let rms = |sum_of_squares: f64, count: usize| (sum_of_squares / count as f64).sqrt();
    for k in 0..w.cols() {
        let mut unknown = 0;
        let (mut all, mut open) = (0.0, 0.0); // sums of squares
        for i in 0..w.rows() {
            let square = w[(i, k)] * w[(i, k)];
            all += square;
            if known[(i, k)].is_nan() {
                unknown += 1;
                open += square;
            }
        }
        let has_known = unknown < w.rows();
        if unknown == 0 || (has_known && mode == ScaleMode::JustUnknown) {
            continue;
        }
        let scale = if has_known && mode == ScaleMode::Complete {
            rms(all, w.rows())
        } else {
            rms(open, unknown)
        };
        for i in 0..w.rows() {
            if known[(i, k)].is_nan() {
                w[(i, k)] = ratio_or_zero(w[(i, k)], scale);
            }
        }
    }
}

fn apply_constraint(m: &mut Matrix, constraint: Option<Constraint>) {
    let Some(constraint) = constraint else { return };
    to_zero_one(m);
    for v in m.data_mut() {
        *v = match constraint {
            Constraint::Sigmoid => 1.0 / (1.0 + (-*v).exp()),
            Constraint::Power(power) => v.powf(power),
            Constraint::Exp => (*v - 0.5).exp(),
            Constraint::ZeroOne => *v,
        };
    }
    if constraint == Constraint::Exp {
        to_zero_one(m);
    }
}

/// Maps every column to [0, 1]; a constant column becomes 0.
fn to_zero_one(m: &mut Matrix) {
    for k in 0..m.cols() {
        let column = (0..m.rows()).map(|i| m[(i, k)]);
        let (low, high) = column.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
            (low.min(v), high.max(v))
        });
        for i in 0..m.rows() {
            m[(i, k)] = ratio_or_zero(m[(i, k)] - low, high - low);
        }
    }
}

fn check(
    x: &Matrix,
    y: Option<&Matrix>,
    z: Option<&Matrix>,
    k: usize,
    o: &Options,
) -> Result<(), Error> {
    let fail = |message: String| Err(Error(message));
    if k == 0 {
        return fail("k must be at least 1".into());
    }
    for (name, weight) in [("gamma", o.gamma), ("alpha", o.alpha), ("beta", o.beta)] {
        if !weight.is_finite() || weight < 0.0 {
            return fail(format!("{name} must be 0 or more, got {weight}"));
        }
    }
    if o.gamma == 0.0 && o.alpha == 0.0 && o.beta == 0.0 {
        return fail("gamma, alpha and beta are all 0".into());
    }
    if o.alpha != 0.0 && y.is_none() {
        return fail("alpha is set but Y is missing".into());
    }
    if o.beta != 0.0 && z.is_none() {
        return fail("beta is set but Z is missing".into());
    }
    if o.delta_threshold.is_nan() || o.delta_threshold <= 0.0 {
        return fail(format!(
            "the delta threshold must be above 0, got {}",
            o.delta_threshold
        ));
    }
    if o.max_iterations == 0 || o.partial_every == 0 {
        return fail("max_iterations and partial_every must be at least 1".into());
    }
    let (i, j) = (x.rows(), x.cols());
    let n = y.map_or(0, Matrix::rows);
    let m = z.map_or(0, Matrix::cols);
    let (data, factor, partial) = ((true, true), (false, false), (true, false));
    for (name, matrix, rows, cols, (may_have_nan, needs_signal)) in [
        ("X", Some(x), i, j, data),
        ("Y", y, n, j, data),
        ("Z", z, i, m, data),
        ("fixed_w", o.fixed_w.as_ref(), i, k, factor),
        ("fixed_h", o.fixed_h.as_ref(), k, j, factor),
        ("fixed_a", o.fixed_a.as_ref(), n, k, factor),
        ("fixed_b", o.fixed_b.as_ref(), k, m, factor),
        ("initial_w", o.initial_w.as_ref(), i, k, factor),
        ("initial_h", o.initial_h.as_ref(), k, j, factor),
        ("initial_a", o.initial_a.as_ref(), n, k, factor),
        ("initial_b", o.initial_b.as_ref(), k, m, factor),
        ("partial_w", o.partial_w.as_ref(), i, k, partial),
        ("partial_h", o.partial_h.as_ref(), k, j, partial),
    ] {
        let Some(matrix) = matrix else { continue };
        if (matrix.rows(), matrix.cols()) != (rows, cols) {
            let (r, c) = (matrix.rows(), matrix.cols());
            return fail(format!("{name} is {r}x{c}, expected {rows}x{cols}"));
        }
        let bad = |v: &&f64| **v < 0.0 || v.is_infinite() || (v.is_nan() && !may_have_nan);
        if let Some(v) = matrix.data().iter().find(bad) {
            return fail(format!("{name} contains {v}"));
        }
        if needs_signal && !matrix.data().iter().any(|&v| v > 0.0) {
            return fail(format!("{name} has no value above 0"));
        }
    }
    Ok(())
}

/// A small random generator; the Go version uses the same one, so equal
/// seeds give equal starting values.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((v ^ (v >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn seed_gives_the_same_start_as_the_go_version() {
        let mut rng = SplitMix64(42);
        let got = format!("{:.6} {:.6}", rng.next(), rng.next());
        assert_eq!(got, "0.741565 0.159910");
    }
}
