use nmmflex::{deconvolve, grid_search, Matrix, Options};

fn random(rows: usize, cols: usize, seed: u64) -> Matrix {
    let mut state = seed;
    let values = (0..rows * cols).map(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        0.1 + (state >> 40) as f64 / (1u64 << 24) as f64
    });
    Matrix::from_vec(rows, cols, values.collect())
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::new(a.rows(), b.cols());
    for i in 0..a.rows() {
        for j in 0..b.cols() {
            out[(i, j)] = (0..a.cols()).map(|k| a[(i, k)] * b[(k, j)]).sum();
        }
    }
    out
}

fn column_sum(m: &Matrix, j: usize) -> f64 {
    (0..m.rows()).map(|i| m[(i, j)]).sum()
}

#[test]
fn threads_do_not_change_the_result() {
    let (x, y, z) = (random(400, 90, 1), random(300, 90, 2), random(400, 80, 3));
    let run = |threads| {
        let options = Options {
            alpha: 0.5,
            beta: 0.5,
            max_iterations: 10,
            threads,
            ..Options::default()
        };
        deconvolve(&x, Some(&y), Some(&z), 5, &options).unwrap()
    };
    let (one, many) = (run(1), run(7));
    assert_eq!(one.w, many.w);
    assert_eq!(one.h, many.h);
    assert_eq!(one.divergence, many.divergence);
}

#[test]
fn recovers_an_exact_factorization() {
    let mut h = random(3, 30, 5);
    for j in 0..30 {
        let sum = column_sum(&h, j);
        (0..3).for_each(|k| h[(k, j)] /= sum);
    }
    let x = product(&random(60, 3, 4), &h);
    let options = Options {
        max_iterations: 3000,
        ..Options::default()
    };
    let got = deconvolve(&x, None, None, 3, &options).unwrap();
    for (g, w) in got.x_hat.unwrap().data().iter().zip(x.data()) {
        assert!((g - w).abs() < 0.02 * (1.0 + w), "got {g}, want {w}");
    }
    for j in 0..30 {
        assert!((column_sum(&got.h, j) - 1.0).abs() < 1e-12);
    }
    assert!(got.a.is_none() && got.b.is_none());
    assert!(got.y_hat.is_none() && got.z_hat.is_none());
}

/// X is exact and the start is the answer, so nothing may move.
#[test]
fn unknown_columns_of_w_keep_the_units_of_x_by_default() {
    let (w, mut h) = (random(60, 3, 4), random(3, 30, 5));
    for j in 0..h.cols() {
        let sum = column_sum(&h, j);
        (0..3).for_each(|k| h[(k, j)] /= sum);
    }
    let mut known = w.clone();
    (0..w.rows()).for_each(|i| known[(i, 2)] = f64::NAN);
    let options = Options {
        initial_w: Some(w.clone()),
        initial_h: Some(h.clone()),
        partial_w: Some(known),
        ..Options::default()
    };
    let result = deconvolve(&product(&w, &h), None, None, 3, &options).unwrap();
    for i in 0..w.rows() {
        for k in 0..3 {
            assert!((result.w[(i, k)] - w[(i, k)]).abs() < 1e-9);
        }
    }
}

#[test]
fn sample_without_signal_has_no_proportions() {
    let mut x = random(8, 4, 1);
    (0..8).for_each(|i| x[(i, 2)] = 0.0);
    let got = deconvolve(&x, None, None, 2, &Options::default()).unwrap();
    for j in 0..4 {
        assert_eq!(got.h[(0, j)].is_nan(), j == 2);
    }
    assert!(got.w.data().iter().all(|v| v.is_finite()));
}

#[test]
fn grid_search_runs_every_pair() {
    let (x, y, z) = (random(10, 6, 1), random(7, 6, 2), random(10, 5, 3));
    let options = Options {
        max_iterations: 5,
        ..Options::default()
    };
    let results = grid_search(
        &x,
        Some(&y),
        Some(&z),
        2,
        &[0.0, 0.5],
        &[0.1, 0.2, 0.3],
        &options,
    )
    .unwrap();
    assert_eq!(results.len(), 6);
    let last = &results[5];
    assert_eq!((last.alpha, last.beta), (0.5, 0.3));
    let options = Options {
        alpha: 0.5,
        beta: 0.3,
        ..options
    };
    assert_eq!(
        last.result.w,
        deconvolve(&x, Some(&y), Some(&z), 2, &options).unwrap().w
    );
}

#[test]
fn invalid_input_is_an_error() {
    let (x, y, z) = (random(6, 5, 1), random(4, 5, 2), random(6, 3, 3));
    let mut negative = x.clone();
    negative[(1, 1)] = -1.0;
    let mut holes = random(6, 2, 4);
    holes[(0, 0)] = f64::NAN;
    let base = Options::default;
    let cases = [
        ("k must be", &x, None, None, 0, base()),
        ("X contains -1", &negative, None, None, 2, base()),
        ("X has no value", &Matrix::new(6, 5), None, None, 2, base()),
        (
            "all 0",
            &x,
            None,
            None,
            2,
            Options {
                gamma: 0.0,
                ..base()
            },
        ),
        (
            "gamma must be",
            &x,
            None,
            None,
            2,
            Options {
                gamma: f64::NAN,
                ..base()
            },
        ),
        (
            "Y is missing",
            &x,
            None,
            Some(&z),
            2,
            Options {
                alpha: 1.0,
                ..base()
            },
        ),
        (
            "Z is missing",
            &x,
            Some(&y),
            None,
            2,
            Options {
                beta: 1.0,
                ..base()
            },
        ),
        (
            "Y is 6x3",
            &x,
            Some(&z),
            None,
            2,
            Options {
                alpha: 1.0,
                ..base()
            },
        ),
        (
            "fixed_h is 6x2",
            &x,
            None,
            None,
            2,
            Options {
                fixed_h: Some(random(6, 2, 1)),
                ..base()
            },
        ),
        (
            "initial_w contains NaN",
            &x,
            None,
            None,
            2,
            Options {
                initial_w: Some(holes),
                ..base()
            },
        ),
        (
            "threshold must be",
            &x,
            None,
            None,
            2,
            Options {
                delta_threshold: 0.0,
                ..base()
            },
        ),
        (
            "at least 1",
            &x,
            None,
            None,
            2,
            Options {
                max_iterations: 0,
                ..base()
            },
        ),
    ];
    for (want, x, y, z, k, options) in cases {
        let error = deconvolve(x, y, z, k, &options).unwrap_err().to_string();
        assert!(
            error.contains(want),
            "want an error with {want:?}, got {error:?}"
        );
    }
}
