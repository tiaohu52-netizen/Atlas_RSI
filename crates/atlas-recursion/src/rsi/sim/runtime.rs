//! Native operations on the BF16 specimen. Inference opens the stored payloads.

use atlas_store::Store;
use atlas_weights::model::{
    read_tensor, write_tensor, MeasuredInputRow, ModelError, ModelInputRows, ModelRef,
    ModelVersion, WeightDtype, SCHEMA_MODEL_INPUT_ROWS, SCHEMA_MODEL_VERSION,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{softmax, DequantizedParams, SimConfig, SimModel};
use decoder::Decoder;

mod decoder;
mod search;
mod trajectory;
pub use decoder::DecoderConfig;
pub use search::*;
pub use trajectory::*;

/// Versioned identifier of a model creation request.
pub const SCHEMA_MODEL_CREATE_REQUEST: &str = "atlas.model_create_request/1";
/// Versioned identifier of a capture request.
pub const SCHEMA_MODEL_CAPTURE_REQUEST: &str = "atlas.model_capture_request/1";
/// Versioned identifier of a measure request.
pub const SCHEMA_MODEL_MEASURE_REQUEST: &str = "atlas.model_measure_request/1";
/// Schema identifier written into every model measurement.
pub const SCHEMA_MODEL_MEASUREMENT: &str = "atlas.model_measurement/1";

const CLASSIFIER: &str = "atlas.bf16_classifier/1";

/// Create one native model from a declared configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelCreateRequest {
    /// Version tag carried by the request; creation dispatches on `config`.
    pub schema: String,
    /// Backend configuration; selects the classifier or decoder and fixes its tensor layout.
    pub config: ModelConfig,
}

/// Native backends a create request can instantiate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelConfig {
    /// BF16 classifier: token embedding, one hidden layer and a class readout.
    Bf16Classifier(SimConfig),
    /// BF16 decoder: one causal self-attention block with BF16 parameters.
    Bf16Decoder(DecoderConfig),
}

/// One inference case: an identifier plus the token sequence to run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelCase {
    /// Case identifier; prefixes per-position row ids in captures.
    pub id: String,
    /// Token ids in presentation order; each must fall inside the vocabulary.
    pub tokens: Vec<usize>,
    /// Expected class index, or next-token ID for a decoder.
    pub expected_class: Option<usize>,
}

/// Request for one tensor's input activations over declared cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelCaptureRequest {
    /// Version tag carried by the capture request.
    pub schema: String,
    /// Tensor key whose input activations are requested; it must exist in the stored version.
    pub target: String,
    /// Cases to replay; each yields rows keyed by case id and position.
    pub cases: Vec<ModelCase>,
}

/// Read logits for declared cases on one stored model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelMeasureRequest {
    /// Version tag carried by the measure request.
    pub schema: String,
    /// Cases measured in order; one measurement entry per case.
    pub cases: Vec<ModelCase>,
}

/// Measurement payload over one model, optionally beside a baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelMeasurement {
    /// Schema identifier of the measurement; fixed to `SCHEMA_MODEL_MEASUREMENT`.
    pub schema: String,
    /// One entry per requested case, in request order.
    pub value: Vec<CaseMeasurement>,
    /// Baseline model that the `baseline` readouts refer to; absent when no baseline was compared.
    pub reference: Option<ModelRef>,
    /// Stated measurement limitation of this backend.
    pub uncertainty: String,
    /// Which model and backend produced the readouts.
    pub provenance: MeasurementProvenance,
}

/// Readout of one case, optionally beside the baseline model's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CaseMeasurement {
    /// The case as declared in the request.
    pub case: ModelCase,
    /// Target model readout for this case.
    pub observed: Readout,
    /// Baseline readout for the same case; present only when a baseline was supplied.
    pub baseline: Option<Readout>,
}

/// Logits and derived probability for one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Readout {
    /// Raw logits over the model label space; length equals the model output size.
    pub logits: Vec<f64>,
    /// Softmax probability of `expected_class`; absent when the case declares no class.
    pub expected_probability: Option<f64>,
}

/// Identity of the model and backend that produced a measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementProvenance {
    /// Reference to the measured model version.
    pub model: ModelRef,
    /// Backend identifier string of that version.
    pub backend: String,
}

/// Instantiate a native model, store its initial BF16 tensors and return the new version reference.
pub fn create(store: &Store, request: &ModelCreateRequest) -> Result<ModelRef, ModelError> {
    let config = match &request.config {
        ModelConfig::Bf16Classifier(config) => config,
        ModelConfig::Bf16Decoder(config) => return decoder::create(store, config),
    };
    let model = SimModel::new(config.clone())
        .map_err(|err| ModelError::Invalid(err.reason().to_owned()))?;
    let values = model.dequantized();
    save_initialized(
        store,
        CLASSIFIER,
        config,
        classifier_layout(config),
        [values.embed, values.w1, values.b1, values.w2, values.b2],
    )
}

fn save_initialized<const N: usize>(
    store: &Store,
    backend: &str,
    config: &impl Serialize,
    layout: [(&str, Vec<u64>); N],
    values: [Vec<f64>; N],
) -> Result<ModelRef, ModelError> {
    let tensors = layout
        .into_iter()
        .zip(values)
        .map(|((key, shape), values)| {
            let tensor = write_tensor(
                store,
                key,
                &format!("{backend}/{key}"),
                shape,
                WeightDtype::Bf16,
                &values,
            )?;
            Ok((key.into(), tensor))
        })
        .collect::<Result<_, ModelError>>()?;
    ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: backend.into(),
        configuration: serde_json::to_value(config)?,
        tensors,
        parent: None,
        edit: None,
    }
    .save(store)
}

/// Replay the model forward over each case and emit the requested tensor's input rows.
pub fn capture(
    store: &Store,
    reference: &ModelRef,
    request: &ModelCaptureRequest,
) -> Result<ModelInputRows, ModelError> {
    let (version, model) = load(store, reference)?;
    let target = request.target.as_str();
    let tensor = version
        .tensors
        .get(target)
        .ok_or_else(|| ModelError::Invalid(format!("model has no tensor {target}")))?;
    let mut rows = Vec::new();
    for case in &request.cases {
        for (position, value) in model.inputs(target, &case.tokens)? {
            rows.push(MeasuredInputRow {
                id: position.map_or_else(|| case.id.clone(), |i| format!("{}@{i}", case.id)),
                tokens: case.tokens.clone(),
                position,
                value,
            });
        }
    }
    Ok(ModelInputRows {
        schema: SCHEMA_MODEL_INPUT_ROWS.into(),
        model: reference.clone(),
        tensor: tensor.clone(),
        rows,
    })
}

/// Run the deterministic forward for each case and, given a baseline, read the same cases on it.
pub fn measure(
    store: &Store,
    reference: &ModelRef,
    baseline: Option<&ModelRef>,
    request: &ModelMeasureRequest,
) -> Result<ModelMeasurement, ModelError> {
    let (version, model) = load(store, reference)?;
    let baseline_model = baseline
        .map(|reference| {
            let (other, baseline) = load(store, reference)?;
            if version.backend != other.backend || model.output_size() != baseline.output_size() {
                return Err(ModelError::Invalid(
                    "comparison requires the same output space on both models".into(),
                ));
            }
            Ok(baseline)
        })
        .transpose()?;
    let value = request
        .cases
        .iter()
        .map(|case| {
            Ok(CaseMeasurement {
                case: case.clone(),
                observed: readout(&model, case)?,
                baseline: baseline_model
                    .as_ref()
                    .map(|model| readout(model, case))
                    .transpose()?,
            })
        })
        .collect::<Result<_, ModelError>>()?;
    Ok(ModelMeasurement {
        schema: SCHEMA_MODEL_MEASUREMENT.into(),
        value,
        reference: baseline.cloned(),
        uncertainty: "deterministic CPU forward; numerical error not estimated".into(),
        provenance: MeasurementProvenance {
            model: reference.clone(),
            backend: version.backend,
        },
    })
}

fn readout(model: &NativeModel, case: &ModelCase) -> Result<Readout, ModelError> {
    let logits = model.logits(&case.tokens)?;
    let expected_probability = case
        .expected_class
        .map(|class| {
            softmax(&logits).get(class).copied().ok_or_else(|| {
                ModelError::Invalid(format!(
                    "expected class {class} is outside the label space for {}",
                    case.id
                ))
            })
        })
        .transpose()?;
    Ok(Readout {
        logits,
        expected_probability,
    })
}

enum NativeModel {
    Classifier(SimModel),
    Decoder(Decoder),
}

impl NativeModel {
    fn logits(&self, tokens: &[usize]) -> Result<Vec<f64>, ModelError> {
        match self {
            Self::Classifier(model) => model
                .logits(tokens)
                .map_err(|err| ModelError::Invalid(err.reason().to_owned())),
            Self::Decoder(model) => model.logits(tokens),
        }
    }

    fn output_size(&self) -> usize {
        match self {
            Self::Classifier(model) => model.config().classes,
            Self::Decoder(model) => model.vocab(),
        }
    }

    fn inputs(
        &self,
        target: &str,
        tokens: &[usize],
    ) -> Result<Vec<(Option<usize>, Vec<f64>)>, ModelError> {
        let model = match self {
            Self::Classifier(model) => model,
            Self::Decoder(model) => return model.inputs(target, tokens),
        };
        let forward = model
            .forward_tokens(tokens)
            .map_err(|err| ModelError::Invalid(err.reason().to_owned()))?;
        let value = match target {
            "w1" => forward.h,
            "w2" => forward.a,
            _ => {
                return Err(ModelError::NeedsBackend(format!(
                    "{CLASSIFIER} does not expose input activations for {target}"
                )))
            }
        };
        Ok(vec![(None, value)])
    }
}

fn load(store: &Store, reference: &ModelRef) -> Result<(ModelVersion, NativeModel), ModelError> {
    let version = ModelVersion::load(store, reference)?;
    let model = match version.backend.as_str() {
        CLASSIFIER => NativeModel::Classifier(load_classifier(store, &version)?),
        decoder::BACKEND => NativeModel::Decoder(Decoder::load(store, &version)?),
        backend => {
            return Err(ModelError::NeedsBackend(format!(
                "no native forward for {backend}"
            )))
        }
    };
    Ok((version, model))
}

fn load_classifier(store: &Store, version: &ModelVersion) -> Result<SimModel, ModelError> {
    let config: SimConfig = serde_json::from_value(version.configuration.clone())?;
    let [embed, w1, b1, w2, b2] =
        classifier_layout(&config).map(|(key, shape)| parameter(store, version, key, &shape));
    SimModel::from_dequantized(
        config,
        DequantizedParams {
            embed: embed?,
            w1: w1?,
            b1: b1?,
            w2: w2?,
            b2: b2?,
        },
    )
    .map_err(|err| ModelError::Invalid(err.reason().to_owned()))
}

fn parameter(
    store: &Store,
    version: &ModelVersion,
    key: &str,
    shape: &[u64],
) -> Result<Vec<f64>, ModelError> {
    let tensor = version
        .tensors
        .get(key)
        .ok_or_else(|| ModelError::Invalid(format!("model has no tensor {key}")))?;
    if tensor.shape != shape || tensor.dtype != "bf16" {
        return Err(ModelError::Invalid(format!(
            "{key} does not match the BF16 model layout"
        )));
    }
    read_tensor(store, tensor)
}

fn classifier_layout(config: &SimConfig) -> [(&'static str, Vec<u64>); 5] {
    let hidden = config.hidden as u64;
    let classes = config.classes as u64;
    [
        ("embed_tokens", vec![config.vocab as u64, hidden]),
        ("w1", vec![hidden, hidden]),
        ("b1", vec![hidden]),
        ("w2", vec![classes, hidden]),
        ("b2", vec![classes]),
    ]
}
