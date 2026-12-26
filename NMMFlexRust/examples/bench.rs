//! Times the Rust version for ../benchmarks/run.py.
//!
//! Usage: bench FOLDER REPEATS THREADS

use nmmflex::{deconvolve, Matrix, Options, ScaleMode};
use std::{env, error::Error, fs, path::Path, time::Instant};

/// Returns `None` when the problem does not have the matrix.
fn read(folder: &Path, name: &str, rows: usize, cols: usize) -> Option<Matrix> {
    let raw = fs::read(folder.join(name).with_extension("bin")).ok()?;
    let values = raw
        .chunks_exact(8)
        .map(|v| f64::from_le_bytes(v.try_into().unwrap()));
    Some(Matrix::from_vec(rows, cols, values.collect()))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [folder, repeats, threads] = &args[..] else {
        return Err("usage: bench FOLDER REPEATS THREADS".into());
    };
    let folder = Path::new(folder);
    let text = fs::read_to_string(folder.join("problem.txt"))?;
    let p: Vec<&str> = text.split_whitespace().collect();
    let size = |at: usize| p[at].parse::<usize>();
    let (i, j, n, m, k) = (size(0)?, size(1)?, size(2)?, size(3)?, size(4)?);

    let x = read(folder, "x", i, j).ok_or("x.bin is missing")?;
    let (y, z) = (read(folder, "y", n, j), read(folder, "z", i, m));
    let options = Options {
        alpha: p[5].parse()?,
        beta: p[6].parse()?,
        max_iterations: size(7)?,
        proportions_h: p[8] == "1",
        fixed_w: read(folder, "fixed_w", i, k),
        partial_w: read(folder, "partial_w", i, k),
        partial_h: read(folder, "partial_h", k, j),
        scale_w: match p[9] {
            "0" => ScaleMode::Partial,
            "1" => ScaleMode::Complete,
            "2" => ScaleMode::JustUnknown,
            _ => ScaleMode::None,
        },
        delta_threshold: 1e-300,
        initial_w: read(folder, "w", i, k),
        initial_h: read(folder, "h", k, j),
        initial_a: read(folder, "a", n, k),
        initial_b: read(folder, "b", k, m),
        threads: threads.parse()?,
        ..Options::default()
    };

    let mut found = Vec::new();
    // The first run only warms up.
    for repeat in 0..=repeats.parse::<usize>()? {
        let start = Instant::now();
        let result = deconvolve(&x, y.as_ref(), z.as_ref(), k, &options)?;
        if repeat > 0 {
            println!("seconds {}", start.elapsed().as_secs_f64());
        }
        found = vec![
            ("w", Some(result.w)),
            ("h", Some(result.h)),
            ("a", result.a),
            ("b", result.b),
        ];
    }
    for (name, matrix) in found {
        if let Some(matrix) = matrix {
            let bytes: Vec<u8> = matrix.data().iter().flat_map(|v| v.to_le_bytes()).collect();
            fs::write(folder.join(format!("result_{name}.bin")), bytes)?;
        }
    }
    Ok(())
}
