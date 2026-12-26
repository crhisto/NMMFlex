//! The answers of the Python library, from ../reference_cases/cases.txt,
//! which generate.py writes.

use nmmflex::{deconvolve, Constraint, Matrix, Options, ScaleMode};
use std::collections::HashMap;

#[derive(Clone, Default)]
struct Case {
    name: String,
    settings: HashMap<String, String>,
    matrices: HashMap<String, Matrix>,
}

fn read_cases() -> Vec<Case> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../reference_cases/cases.txt");
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let mut shared = Case::default();
    let mut cases: Vec<Case> = Vec::new();
    while let Some(line) = lines.next() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields[0] {
            "case" => cases.push(Case {
                name: fields[1].into(),
                ..shared.clone()
            }),
            "set" => {
                let case = cases.last_mut().unwrap();
                case.settings.insert(fields[1].into(), fields[2].into());
            }
            "matrix" => {
                let (rows, cols) = (fields[2].parse().unwrap(), fields[3].parse().unwrap());
                let values = lines.by_ref().take(rows).flat_map(str::split_whitespace);
                let values = values.map(|v| v.parse().unwrap()).collect();
                let case = cases.last_mut().unwrap_or(&mut shared);
                case.matrices
                    .insert(fields[1].into(), Matrix::from_vec(rows, cols, values));
            }
            _ => {}
        }
    }
    cases
}

impl Case {
    fn number(&self, name: &str) -> f64 {
        self.settings.get(name).map_or(0.0, |v| v.parse().unwrap())
    }

    fn constraint(&self, factor: &str) -> Option<Constraint> {
        let name = format!("constraint_{factor}");
        Some(match self.settings.get(&name)?.as_str() {
            "sigmoid" => Constraint::Sigmoid,
            "power" => Constraint::Power(self.number(&format!("{name}_value"))),
            "exp" => Constraint::Exp,
            "zero_one" => Constraint::ZeroOne,
            other => panic!("unknown constraint {other}"),
        })
    }

    fn options(&self) -> Options {
        let matrix = |name: &str| self.matrices.get(name).cloned();
        Options {
            gamma: self.number("gamma"),
            alpha: self.number("alpha"),
            beta: self.number("beta"),
            max_iterations: self.number("max_iterations") as usize,
            delta_threshold: self.number("delta_threshold"),
            proportions_h: self.number("proportions_h") == 1.0,
            alpha_regularizer_w: self.number("alpha_regularizer_w"),
            fixed_w: matrix("fixed_w"),
            fixed_h: matrix("fixed_h"),
            fixed_a: matrix("fixed_a"),
            fixed_b: matrix("fixed_b"),
            initial_w: matrix("w"),
            initial_h: matrix("h"),
            initial_a: matrix("a"),
            initial_b: matrix("b"),
            partial_w: matrix("partial_w"),
            partial_h: matrix("partial_h"),
            partial_every: self.number("partial_every") as usize,
            scale_w: match self.settings["scale_w"].as_str() {
                "partial" => ScaleMode::Partial,
                "complete" => ScaleMode::Complete,
                "just_unknown" => ScaleMode::JustUnknown,
                "none" => ScaleMode::None,
                other => panic!("unknown scale {other}"),
            },
            constraint_w: self.constraint("w"),
            constraint_a: self.constraint("a"),
            ..Options::default()
        }
    }
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-10 * (1.0 + want.abs())
}

#[test]
fn same_answers_as_python() {
    let cases = read_cases();
    assert_eq!(cases.len(), 25);
    for case in cases {
        let m = &case.matrices;
        let k = m["w"].cols();
        let got = deconvolve(&m["x"], m.get("y"), m.get("z"), k, &case.options()).unwrap();
        let factors = [
            ("want_w", Some(&got.w)),
            ("want_h", Some(&got.h)),
            ("want_a", got.a.as_ref()),
            ("want_b", got.b.as_ref()),
            ("want_x_hat", got.x_hat.as_ref()),
        ];
        let mut compared = 0;
        for (name, got) in factors {
            let Some(want) = m.get(name) else { continue };
            let got = got.unwrap_or_else(|| panic!("{}: no {name}", case.name));
            assert_eq!((got.rows(), got.cols()), (want.rows(), want.cols()));
            for (g, w) in got.data().iter().zip(want.data()) {
                assert!(close(*g, *w), "{}: {name}: got {g}, want {w}", case.name);
            }
            compared += 1;
        }
        assert!(
            compared >= 3,
            "{}: only {compared} matrices compared",
            case.name
        );
        assert_eq!(
            got.iterations as f64,
            case.number("want_iterations"),
            "{}",
            case.name
        );
        assert!(
            close(got.divergence, case.number("want_divergence")),
            "{}",
            case.name
        );
    }
}
