use crate::matrix::{add_scaled, Matrix};
use std::sync::Mutex;

/// Fixed, not tied to the number of threads, so results are identical
/// whatever the number of threads.
const MAX_BLOCKS: usize = 16;
/// Below this many multiplications, starting threads costs more than it
/// saves.
const PARALLEL_WORK: usize = 100_000;

/// One part of the model, `target ≈ left · right`.
pub(crate) struct Term {
    /// Missing values replaced by 0.
    target: Matrix,
    pub divergence: f64,
    /// `(target / estimate) · rightᵀ`
    pub left_num: Matrix,
    /// `leftᵀ · (target / estimate)`
    pub right_num: Matrix,
    blocks: Vec<Block>,
    threads: usize,
}

/// Work space for a range of rows.
struct Block {
    first_row: usize,
    rows: usize,
    estimate: Vec<f64>,
    right_num: Matrix,
    divergence: f64,
}

impl Term {
    pub fn new(target: &Matrix, k: usize, threads: usize) -> Self {
        let (rows, cols) = (target.rows(), target.cols());
        let mut target = target.clone();
        for v in target.data_mut() {
            if v.is_nan() {
                *v = 0.0;
            }
        }
        let count = MAX_BLOCKS.min(rows);
        let blocks = (0..count)
            .map(|b| {
                let first_row = b * rows / count;
                Block {
                    first_row,
                    rows: (b + 1) * rows / count - first_row,
                    estimate: vec![0.0; cols],
                    right_num: Matrix::new(k, cols),
                    divergence: 0.0,
                }
            })
            .collect();
        let small = rows * cols * k < PARALLEL_WORK;
        Self {
            target,
            divergence: 0.0,
            left_num: Matrix::new(rows, k),
            right_num: Matrix::new(k, cols),
            blocks,
            threads: if small { 1 } else { threads.min(count) },
        }
    }

    /// Computes the divergence and the numerators of the updates in one
    /// pass over the target.
    pub fn evaluate(&mut self, left: &Matrix, right: &Matrix) {
        let target = &self.target;
        let k = left.cols();
        let mut rest = self.left_num.data_mut();
        let mut work = Vec::with_capacity(self.blocks.len());
        for block in &mut self.blocks {
            let (mine, others) = rest.split_at_mut(block.rows * k);
            rest = others;
            work.push((block, mine));
        }
        if self.threads <= 1 {
            for (block, left_num) in work {
                block.run(target, left, right, left_num);
            }
        } else {
            let queue = Mutex::new(work.into_iter());
            let next = || queue.lock().unwrap().next();
            std::thread::scope(|scope| {
                for _ in 0..self.threads {
                    scope.spawn(|| {
                        while let Some((block, left_num)) = next() {
                            block.run(target, left, right, left_num);
                        }
                    });
                }
            });
        }
        self.divergence = 0.0;
        self.right_num.data_mut().fill(0.0);
        for block in &self.blocks {
            self.divergence += block.divergence;
            add_scaled(self.right_num.data_mut(), block.right_num.data(), 1.0);
        }
    }
}

impl Block {
    fn run(&mut self, target: &Matrix, left: &Matrix, right: &Matrix, left_num: &mut [f64]) {
        let k = left.cols();
        let row = &mut self.estimate[..];
        self.right_num.data_mut().fill(0.0);
        let mut sum = 0.0;
        for (offset, numerators) in left_num.chunks_exact_mut(k).enumerate() {
            let i = self.first_row + offset;
            let weights = left.row(i);
            row.fill(0.0);
            for (k, &weight) in weights.iter().enumerate() {
                add_scaled(row, right.row(k), weight);
            }
            // From here on, row holds target / estimate.
            for (value, &x) in row.iter_mut().zip(target.row(i)) {
                let estimate = *value;
                sum += estimate - x;
                *value = if x == 0.0 || estimate == 0.0 {
                    0.0
                } else {
                    let ratio = x / estimate;
                    sum += x * ratio.ln();
                    ratio
                };
            }
            for (k, &weight) in weights.iter().enumerate() {
                numerators[k] = dot(row, right.row(k));
                add_scaled(self.right_num.row_mut(k), row, weight);
            }
        }
        self.divergence = sum;
    }
}

/// Sums in four lanes, which lets the compiler use vector instructions.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0; 4];
    let (a4, b4) = (a.chunks_exact(4), b.chunks_exact(4));
    let tail: f64 = a4
        .remainder()
        .iter()
        .zip(b4.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in a4.zip(b4) {
        for lane in 0..4 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    lanes.iter().sum::<f64>() + tail
}
