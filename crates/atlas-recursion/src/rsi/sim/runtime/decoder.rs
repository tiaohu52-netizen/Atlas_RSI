//! A single causal self-attention block with BF16 parameters and a residual connection.

use atlas_store::Store;
use atlas_weights::model::{ModelError, ModelRef, ModelVersion};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::super::{softmax, uniform, Rng};
use super::{parameter, save_initialized};

pub const BACKEND: &str = "atlas.bf16_decoder/1";

/// Weights and shape of one BF16 causal decoder block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecoderConfig {
    /// Seed of the parameter initializer; fixing it reproduces the initial weights.
    pub seed: u64,
    /// Token vocabulary size; at least two.
    pub vocab: usize,
    /// Residual stream width, which is also every projection's output size.
    pub width: usize,
    /// Number of learned positions, and the maximum prefix length.
    pub context: usize,
    /// Half-width of the uniform initialization interval; finite and positive.
    pub init_scale: f64,
}

impl DecoderConfig {
    fn layout(&self) -> [(&'static str, [usize; 2]); 7] {
        let d = self.width;
        [
            ("token_embedding", [self.vocab, d]),
            ("position_embedding", [self.context, d]),
            ("q_proj", [d, d]),
            ("k_proj", [d, d]),
            ("v_proj", [d, d]),
            ("o_proj", [d, d]),
            ("unembed", [self.vocab, d]),
        ]
    }

    fn validate(&self) -> Result<(), ModelError> {
        if self.vocab < 2 || self.context == 0 || self.width == 0 {
            return Err(ModelError::Invalid(
                "decoder needs at least two tokens and positive context and width".into(),
            ));
        }
        if !self.init_scale.is_finite() || self.init_scale <= 0.0 {
            return Err(ModelError::Invalid(
                "decoder init_scale must be finite and positive".into(),
            ));
        }
        if self
            .layout()
            .iter()
            .any(|(_, [rows, cols])| rows.checked_mul(*cols).is_none())
        {
            return Err(ModelError::Invalid(
                "decoder tensor shape exceeds the address space".into(),
            ));
        }
        Ok(())
    }
}

pub(super) fn create(store: &Store, config: &DecoderConfig) -> Result<ModelRef, ModelError> {
    config.validate()?;
    let mut rng = Rng::new(config.seed);
    let layout = config.layout();
    let values = layout.map(|(_, [rows, cols])| {
        (0..rows * cols)
            .map(|_| uniform(&mut rng, config.init_scale))
            .collect()
    });
    let named_shapes = layout.map(|(key, shape)| (key, shape.map(|axis| axis as u64).to_vec()));
    save_initialized(store, BACKEND, config, named_shapes, values)
}

pub(super) struct Decoder {
    config: DecoderConfig,
    token_embedding: Vec<f64>,
    position_embedding: Vec<f64>,
    query: Vec<f64>,
    key: Vec<f64>,
    value: Vec<f64>,
    output: Vec<f64>,
    unembed: Vec<f64>,
}

struct Activation {
    embedded: Vec<Vec<f64>>,
    attended: Vec<f64>,
    residual: Vec<f64>,
}

impl Decoder {
    pub(super) fn vocab(&self) -> usize {
        self.config.vocab
    }

    pub(super) fn load(store: &Store, version: &ModelVersion) -> Result<Self, ModelError> {
        let config: DecoderConfig = serde_json::from_value(version.configuration.clone())?;
        config.validate()?;
        let [token_embedding, position_embedding, query, key, value, output, unembed] = config
            .layout()
            .map(|(key, shape)| parameter(store, version, key, &shape.map(|axis| axis as u64)));
        Ok(Self {
            config,
            token_embedding: token_embedding?,
            position_embedding: position_embedding?,
            query: query?,
            key: key?,
            value: value?,
            output: output?,
            unembed: unembed?,
        })
    }

    pub(super) fn logits(&self, tokens: &[usize]) -> Result<Vec<f64>, ModelError> {
        Ok(multiply(&self.unembed, &self.activate(tokens)?.residual))
    }

    pub(super) fn inputs(
        &self,
        target: &str,
        tokens: &[usize],
    ) -> Result<Vec<(Option<usize>, Vec<f64>)>, ModelError> {
        let active = self.activate(tokens)?;
        let position = Some(tokens.len() - 1);
        match target {
            "q_proj" => Ok(vec![(
                position,
                active.embedded.into_iter().last().unwrap(),
            )]),
            "k_proj" | "v_proj" => Ok(active
                .embedded
                .into_iter()
                .enumerate()
                .map(|(i, value)| (Some(i), value))
                .collect()),
            "o_proj" => Ok(vec![(position, active.attended)]),
            "unembed" => Ok(vec![(position, active.residual)]),
            _ => Err(ModelError::NeedsBackend(format!(
                "{BACKEND} does not expose input activations for {target}"
            ))),
        }
    }

    fn activate(&self, prefix: &[usize]) -> Result<Activation, ModelError> {
        if prefix.is_empty() || prefix.len() > self.config.context {
            return Err(ModelError::Invalid(format!(
                "prefix length must be between 1 and {}",
                self.config.context
            )));
        }
        let width = self.config.width;
        let embedded = prefix
            .iter()
            .enumerate()
            .map(|(position, &token)| {
                if token >= self.config.vocab {
                    return Err(ModelError::Invalid(format!(
                        "token {token} is outside the decoder vocabulary"
                    )));
                }
                let token = &self.token_embedding[token * width..(token + 1) * width];
                let position = &self.position_embedding[position * width..(position + 1) * width];
                Ok(token
                    .iter()
                    .zip(position)
                    .map(|(x, p)| x + p)
                    .collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let last = embedded.last().unwrap();
        let query = multiply(&self.query, last);
        let scale = (width as f64).sqrt().recip();
        let scores: Vec<_> = embedded
            .iter()
            .map(|row| scale * dot(&query, &multiply(&self.key, row)))
            .collect();
        let mut attended = vec![0.0; width];
        for (row, weight) in embedded.iter().zip(softmax(&scores)) {
            for (output, value) in attended.iter_mut().zip(multiply(&self.value, row)) {
                *output += weight * value;
            }
        }
        let residual = last
            .iter()
            .zip(multiply(&self.output, &attended))
            .map(|(x, update)| x + update)
            .collect();
        Ok(Activation {
            embedded,
            attended,
            residual,
        })
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn multiply(matrix: &[f64], input: &[f64]) -> Vec<f64> {
    matrix
        .chunks_exact(input.len())
        .map(|row| dot(row, input))
        .collect()
}
