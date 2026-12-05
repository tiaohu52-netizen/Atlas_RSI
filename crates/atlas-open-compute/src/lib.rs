//! Native kernels for Atlas open computation providers.
//!
//! Python owns discovery, routing, provenance policy, and debugging. This crate
//! owns deterministic mathematics and the JSON wire contract executed by Rust.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod artifact;
pub mod contract;
pub mod dag;
pub mod interval;
pub mod oracle;
pub mod pointer;
mod rational;

pub use contract::{ComputeIssue, ComputeRequest, ComputeResult, ComputeStatus};
pub use rational::{parse as parse_rational, wire as wire_rational};

/// Invoke one declared open-computation capability without hiding failure.
pub fn invoke(request: ComputeRequest) -> ComputeResult {
    match request.capability.as_str() {
        "interval.evaluate" => interval::evaluate(&request),
        "artifact.profile" => artifact::profile(&request),
        "json.pointer" => pointer::lookup(&request),
        "dag.execute" => dag::execute(&request),
        "oracle.study" => oracle::evaluate(&request),
        other => request.issue(
            "<unresolved>",
            ComputeStatus::Error,
            "unknown_capability",
            other,
        ),
    }
}
