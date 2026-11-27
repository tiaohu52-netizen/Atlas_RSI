//! Wire contracts for binding object fields to mathematical formulas. A formula signature
//! carries types, not the meaning of an estimator; that meaning belongs to an explicit method.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// A pack of method definitions and optional inline `.atlas` sources.
pub const SCHEMA_MATH_METHOD_MANIFEST: &str = "atlas.math_method_manifest/1";
/// Reusable object schema for methods without a more specific domain result contract.
pub const SCHEMA_MATH_METHOD_VALUE: &str = "atlas.math_method_value/1";
/// A non-executing, budget-accounted formula signature survey.
pub const SCHEMA_MATH_SIGNATURE_SURVEY: &str = "atlas.math_signature_survey/1";

/// The caller owns file I/O. Sources are contents, never filenames to resolve at invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MathMethodManifest {
    /// Must be [`SCHEMA_MATH_METHOD_MANIFEST`].
    pub schema: String,
    /// Additional sources compiled together with the shipped library. No shadowing.
    #[serde(default)]
    pub formula_sources: Vec<String>,
    /// Only these explicit methods become catalog operations.
    pub methods: Vec<MathMethod>,
}

/// A named interpretation of one formula over existing typed objects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MathMethod {
    /// Stable, globally unique operation id.
    pub id: String,
    /// Name of a real formula with an evaluable body, not a declare-only operation.
    pub formula: String,
    /// Required object inputs keyed by catalog port name (not by schema).
    pub ports: BTreeMap<String, MathObjectPort>,
    /// One selection per formal parameter, in formula call order.
    pub args: Vec<MathArgument>,
    /// Declared meaning and expected type of the result. Not inferred from shape.
    pub output: MathOutput,
}

/// One source object with its own explicit physical identity and optional preconditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MathObjectPort {
    /// Versioned schema of the object (inner and outer tags must agree).
    pub schema: String,
    /// RFC 6901 pointer to a nonmissing subject, e.g. a full physical condition digest.
    pub subject_pointer: String,
    /// Required physical coordinates outside the subject. All ports declare the same keys;
    /// each uses its own pointers. Missing or unequal coordinates prevent calculation.
    #[serde(default)]
    pub context_pointers: BTreeMap<String, String>,
    /// RFC 6901 pointer -> required literal JSON value (e.g. a unit, frame or calibration).
    #[serde(default)]
    pub requires: BTreeMap<String, Value>,
    /// Other input port -> pointer in this object to the expected digest of that whole
    /// TypedValue. Checks common-source lineage even if two objects claim the same subject.
    #[serde(default)]
    pub source_digests: BTreeMap<String, String>,
}

/// Ordered signature operand. Roles distinguish uses (e.g. edited/base); `quantity` and
/// `estimator` name the underlying quantity and its convention (e.g. expert weight/direct).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MathSignatureInput {
    /// Conceptual use of this operand, not necessarily the formula's formal parameter name.
    pub role: String,
    /// Measured or defined quantity.
    pub quantity: String,
    /// Exact estimator/convention; same-shaped estimators are not interchangeable.
    pub estimator: String,
    /// Concrete element unit, without implicit conversion.
    pub unit: String,
    /// Actual operand rank: 0 scalar, 1 vector, 2 matrix, etc.
    pub rank: usize,
    /// Physical axis names in payload order; empty list for a scalar.
    pub axes: Vec<String>,
}

/// Source address and declared interpretation of one operand. Plain domain fields derive
/// meaning from their schema + pointer contract. A canonical `/value` additionally requires
/// and checks its sibling quantity, estimator, unit and axes at invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MathArgument {
    /// Key in `ports` (one object can supply multiple arguments).
    pub port: String,
    /// RFC 6901 pointer relative to the object's payload, not to the TypedValue wrapper.
    pub pointer: String,
    /// Conceptual use in this call (may differ from the formal parameter name).
    pub role: String,
    /// Quantity of the selected value.
    pub quantity: String,
    /// Exact estimator of the selected value.
    pub estimator: String,
    /// Concrete unit of each selected element.
    pub unit: String,
    /// Exact rank of the selected value.
    pub rank: usize,
    /// Physical axes in payload order.
    pub axes: Vec<String>,
}

impl MathArgument {
    /// Drop the source address without losing any operand semantics or type information.
    pub fn signature_input(&self) -> MathSignatureInput {
        MathSignatureInput {
            role: self.role.clone(), quantity: self.quantity.clone(), estimator: self.estimator.clone(),
            unit: self.unit.clone(), rank: self.rank, axes: self.axes.clone(),
        }
    }
}

/// The canonical output layout always puts the computed number/array at `/value`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MathOutput {
    /// Domain output schema or [`SCHEMA_MATH_METHOD_VALUE`].
    pub schema: String,
    /// Quantity being reported, independent of the estimator.
    pub quantity: String,
    /// Method-specific estimator, not an implicit semantic alias of the formula.
    pub estimator: String,
    /// Required instantiated return unit.
    pub unit: String,
    /// Required instantiated return rank.
    pub rank: usize,
    /// Result axes in order. Named formula axes must agree.
    pub axes: Vec<String>,
}

/// Reproducible address of an entire input, including its independent identity selectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MathSource {
    /// Exact schema of the typed input.
    pub schema: String,
    /// Content address using assembly's `digest_typed`, including any upstream derivation.
    pub digest: String,
    /// Pointer used to read this object's physical subject.
    pub subject_pointer: String,
    /// Subject read at `subject_pointer`, not a caller-supplied output label.
    pub subject: Value,
    /// Per-port addresses of any additional physical coordinates.
    pub context_pointers: BTreeMap<String, String>,
}

/// A compact replay record. Fetch the exact typed objects by digest and the method/library
/// by their content digests. Ordered arguments retain their source addresses and meanings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MathLineage {
    /// Operation actually invoked.
    pub method: String,
    /// Catalog operation version used in shared-cache keys and composition locks.
    pub operation_version: String,
    /// Hash of the serialized method, including guards, selections, and output semantics.
    pub method_digest: String,
    /// Formula actually evaluated.
    pub formula: String,
    /// Hash of the complete source universe, including all imported helper bodies.
    pub library_digest: String,
    /// Typed input content addresses, keyed by port, not by subject or schema.
    pub inputs: BTreeMap<String, MathSource>,
    /// Operands in order, independent of port iteration order.
    pub args: Vec<MathArgument>,
}

/// One computed value, not an observation or a claim that a forecast is true.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MathMethodValue {
    /// Exact output schema of the method.
    pub schema: String,
    /// Common subject as read independently from every input.
    pub subject: Value,
    /// Additional agreed physical coordinates (if any).
    pub context: BTreeMap<String, Value>,
    /// Declared output quantity.
    pub quantity: String,
    /// Explicit estimator for this result.
    pub estimator: String,
    /// Checked element unit.
    pub unit: String,
    /// Checked rank.
    pub rank: usize,
    /// Checked axis names, in row-major layout order.
    pub axes: Vec<String>,
    /// Actual axis lengths (not inferred by factoring a flat element count).
    pub shape: Vec<usize>,
    /// Scalar number or nested rectangular arrays of numbers.
    pub value: Value,
    /// No independent comparison reference is supplied by formula evaluation.
    pub reference: String,
    /// No propagated error bound is supplied by formula evaluation.
    pub uncertainty: String,
    /// Content-addressed inputs, ordered selections and version-bound method/formula.
    pub lineage: MathLineage,
}

/// A formula with an instantiated signature. It is not a registered semantic operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CompatibleSignature {
    /// `Library::names()` entry.
    pub formula: String,
    /// Formal names and types from the compiled signature, in declaration order.
    pub parameters: Vec<String>,
    /// Original result type including polymorphic units and named axes.
    pub declared_return: String,
    /// Concrete return unit for this call.
    pub return_unit: String,
    /// Instantiated result rank (including elementwise lifting).
    pub return_rank: usize,
    /// Known return axis labels; an empty label is anonymous, not a guessed physical axis.
    pub return_axes: Vec<String>,
    /// Whether the formula requires a common input quantity and estimator.
    pub same_quantity: bool,
}

/// A named exclusion with the actual reason an attempted signature failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SignatureExclusion {
    /// Examined formula name.
    pub formula: String,
    /// Diagnostic (arity, unit, rank, axis, same-quantity obligation, etc.).
    pub reason: String,
}

/// Exact partition of the library names for one non-executing survey.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SignatureSurvey {
    /// [`SCHEMA_MATH_SIGNATURE_SURVEY`].
    pub schema: String,
    /// Input in call order, including physical role, quantity and estimator.
    pub inputs: Vec<MathSignatureInput>,
    /// Requested maximum number of signatures to inspect; None examines all.
    pub budget: Option<usize>,
    /// Total number of distinct formula definitions (never fabricated schema types).
    pub total: usize,
    /// Number actually checked, successful and unsuccessful combined.
    pub checked: usize,
    /// Signature matches only. Numeric domains and estimator equivalence are not certified.
    pub compatible: Vec<CompatibleSignature>,
    /// Named checked exclusions.
    pub excluded: Vec<SignatureExclusion>,
    /// Names deferred solely by budget, not claimed to be incompatible.
    pub deferred: Vec<String>,
    /// Explicit boundary for consumers that render or export the report.
    pub interpretation: String,
}
