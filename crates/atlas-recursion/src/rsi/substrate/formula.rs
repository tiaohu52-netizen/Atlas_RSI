use crate::rsi::tasks::{atlas_programs, close, program_solves};

use super::contract::{FormulaReading, SubstrateRequest, GRAMMAR_LIBRARY, GRAMMAR_SCALED};
use super::examples::Example;

pub(super) fn formula_reading(
    train: &[Example],
    sealed: &[Example],
    request: &SubstrateRequest,
) -> FormulaReading {
    let allow_scale = request.grammar == GRAMMAR_SCALED;
    let programs = atlas_programs();
    let scales: &[f64] = if allow_scale { &request.scales } else { &[] };
    let mut evaluations = 0usize;
    let mut found: Option<(&crate::rsi::tasks::RsiProgram, Option<f64>)> = None;
    'search: for program in programs {
        if scales.is_empty() {
            let mut ok = true;
            for example in train {
                evaluations += 1;
                if !program_solves(program, &example.task()) {
                    ok = false;
                    break;
                }
            }
            if ok {
                found = Some((program, None));
                break;
            }
        } else {
            for &scale in scales {
                let mut ok = true;
                for example in train {
                    evaluations += 1;
                    let hit = program
                        .eval(&example.tensor)
                        .is_some_and(|value| close(scale * value, example.truth));
                    if !hit {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    found = Some((program, Some(scale)));
                    break 'search;
                }
            }
        }
    }
    let sealed_exact = match found {
        Some((program, scale)) => sealed
            .iter()
            .filter(|example| {
                program.eval(&example.tensor).is_some_and(|value| {
                    close(scale.unwrap_or(1.0) * value, example.truth)
                })
            })
            .count() as f64
            / sealed.len() as f64,
        None => 0.0,
    };
    let program = found.map(|(program, _)| program.formulas.clone());
    let scale = found.and_then(|(_, scale)| scale);
    let mut bits = match program.as_ref() {
        Some(names) => names.len() as u32 * request.accounting.opcode_bits,
        None => 0,
    };
    if scale.is_some() {
        bits += request.accounting.scale_bits;
    }
    FormulaReading {
        found: found.is_some(),
        tier: if allow_scale { GRAMMAR_SCALED } else { GRAMMAR_LIBRARY }.into(),
        program,
        scale,
        bits,
        train_exact: found.is_some(),
        sealed_exact,
        evaluations,
    }
}

pub(super) fn baseline_program_solved(train: &[Example], sealed: &[Example]) -> usize {
    train
        .iter()
        .chain(sealed.iter())
        .filter(|example| {
            atlas_programs()
                .iter()
                .any(|program| program_solves(program, &example.task()))
        })
        .count()
}
