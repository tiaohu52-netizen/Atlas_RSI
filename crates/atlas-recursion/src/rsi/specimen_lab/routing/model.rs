//! Physical storage and the executable forward. No access to trial answers or forecasts.

use super::{finite, RoutingCase, RoutingRound, RoutingRun};

#[derive(Clone, Copy)]
pub(super) struct Parameter {
    weight: f64,
    version: u64,
}

impl Parameter {
    pub(super) fn from_case(spec: &RoutingCase) -> Self {
        Self {
            weight: spec.shared_weight,
            version: spec.base_version,
        }
    }

    pub(super) fn unroll(self) -> [Self; 2] {
        [self; 2]
    }

    pub(super) fn edit(self, spec: &RoutingCase) -> Result<Self, String> {
        Ok(Self {
            weight: finite(self.weight + spec.weight_delta, "edited shared_weight")?,
            version: spec.edited_version,
        })
    }
}

pub(super) enum Binding<'a> {
    Shared(&'a Parameter),
    Copies(&'a [Parameter; 2]),
}

impl Binding<'_> {
    fn call(
        &self,
        spec: &RoutingCase,
        call: usize,
        input: f64,
        clamp: Option<usize>,
    ) -> Result<RoutingRound, String> {
        let (slot, parameter) = match self {
            Self::Shared(p) => (0, *p), // Both calls dereference this one parameter.
            Self::Copies(copies) => (call, &copies[call]),
        };
        let natural_expert = usize::from(input >= spec.threshold);
        let executed_expert = clamp.unwrap_or(natural_expert);
        let gain = finite(
            parameter.weight + spec.expert_weights[executed_expert],
            "executed expert gain",
        )?;
        let output = finite(gain * input, "executed expert output")?;
        Ok(RoutingRound {
            slot,
            version: parameter.version,
            weight: parameter.weight,
            input,
            natural_expert,
            executed_expert,
            output,
        })
    }
}

pub(super) fn run(
    spec: &RoutingCase,
    binding: Binding<'_>,
    fixed_second_expert: Option<usize>,
) -> Result<RoutingRun, String> {
    let first = binding.call(spec, 0, spec.input, None)?;
    let second = binding.call(spec, 1, first.output, fixed_second_expert)?;
    Ok(RoutingRun {
        fixed_second_expert,
        rounds: [first, second],
    })
}
