//! `EvidenceProvider`：证据来源接口。
//!
//! 一次测量请求 → 一条 `(value, reference, uncertainty, provenance)` 读数。
//! 真实前向（`real_forward`）与 fixture 是它的两个实现；缺读数只能返回
//! `missing`，provenance 缺 sha256 记 `undetermined`，不得补 0。

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Mutex;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::Target;

/// 提交给证据来源的一次测量请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementRequest {
    /// 对应候选的 probe id。
    pub probe: String,
    /// 改动的确切对象。
    pub target: Target,
    /// 对目标做了什么改动。
    pub change: String,
    /// 要观测的量名（开放词表）。
    pub observable: String,
}

/// 证据来源标识。真实 provider 必须能让一条读数被追溯到具体权重与具体前向。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// provider 标识。
    pub provider: String,
    /// provider 内部使用的操作名。
    pub operation: String,
    /// 输入摘要；真实 provider 应给出，fixture 可缺省。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_digest: Option<String>,
    /// 权重目录（真实 provider 必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_path: Option<String>,
    /// 全部权重文件的组合 sha256（真实 provider 必填；缺此字段读数不可追溯）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    /// 参与前向的 token 数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    /// 执行设备。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// torch 版本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torch_version: Option<String>,
    /// 测量时间戳（ISO-8601）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// 实际执行前向的脚本路径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
}

/// 一次读数的四元组；缺项保持 `None`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Measurement {
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// 记 `missing` / `undetermined` 的原因；`ready` 时可缺省。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl Measurement {
    /// 没有读数：所有数字一律 `None`，不补 0。
    pub fn missing(reason: impl Into<String>) -> Self {
        Self {
            status: "missing".into(),
            value: None,
            reference: None,
            uncertainty: None,
            provenance: None,
            reason: Some(reason.into()),
        }
    }
}

/// 证据来源。真实前向落地后实现这个 trait 即可，不需要改本 crate 的契约。
pub trait EvidenceProvider {
    /// 批量预处理：真实 provider 在这里一次性跑完所有前向；默认什么都不做。
    fn prepare(&self, _requests: &[MeasurementRequest]) {}
    /// 取一条读数；无法测量时必须返回 `missing` / `undetermined`。
    fn measure(&self, request: &MeasurementRequest) -> Measurement;
}

/// 合成响应 provider：用声明好的读数跑通契约、单测与 CLI。
pub struct FixtureProvider {
    readings: BTreeMap<String, Measurement>,
}

impl FixtureProvider {
    /// 由「probe id → 读数」表构造。未声明的 probe 一律按 `missing` 处理。
    pub fn new(readings: BTreeMap<String, Measurement>) -> Self {
        Self { readings }
    }
}

impl EvidenceProvider for FixtureProvider {
    fn measure(&self, request: &MeasurementRequest) -> Measurement {
        self.readings
            .get(&request.probe)
            .cloned()
            .unwrap_or_else(|| {
                Measurement::missing(format!(
                    "fixture 未为 probe `{}` 声明读数；不补 0",
                    request.probe
                ))
            })
    }
}

fn tokens_default() -> u64 {
    512
}

fn device_default() -> String {
    "cpu".into()
}

fn dtype_default() -> String {
    "bfloat16".into()
}

fn repeats_default() -> u64 {
    2
}

/// 真实前向 provider 的运行参数：解释器、脚本、权重、语料窗口。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RealForwardConfig {
    /// Python 解释器路径。
    pub python: String,
    /// 前向脚本路径（`forward_measure.py`）。
    pub script: String,
    /// 物化权重目录（含 manifest.json 与逐张量 npy）。
    pub models: String,
    /// token 化后的语料窗口目录。
    pub corpus: String,
    /// 权重摘要缓存文件；缺省则不缓存（每次重算）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_cache: Option<String>,
    /// 参与前向的 token 数。
    #[serde(default = "tokens_default")]
    pub tokens: u64,
    /// 语料窗口序号。
    #[serde(default)]
    pub window: u64,
    /// 执行设备（`cpu` / `cuda`）。
    #[serde(default = "device_default")]
    pub device: String,
    /// 计算 dtype（`bfloat16` / `float32`）。
    #[serde(default = "dtype_default")]
    pub compute_dtype: String,
    /// CPU 线程数；缺省用 torch 默认。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u64>,
    /// 每条 probe 重复前向次数（两次之差即 uncertainty）。
    #[serde(default = "repeats_default")]
    pub repeats: u64,
}

/// 真实前向 provider：把测量请求交给脚本跑一次前向，读回四元组。
pub struct RealForwardProvider {
    config: RealForwardConfig,
    cache: Mutex<BTreeMap<String, Measurement>>,
}

impl RealForwardProvider {
    /// 由运行参数构造；`prepare` 之前缓存为空。
    pub fn new(config: RealForwardConfig) -> Self {
        Self {
            config,
            cache: Mutex::new(BTreeMap::new()),
        }
    }

    fn run(&self, requests: &[MeasurementRequest]) -> Result<BTreeMap<String, Measurement>, String> {
        if requests.is_empty() {
            return Ok(BTreeMap::new());
        }
        let probes: Vec<Value> = requests
            .iter()
            .map(|request| {
                json!({
                    "id": request.probe,
                    "target": request.target,
                    "change": request.change,
                    "observable": request.observable,
                })
            })
            .collect();
        let payload = json!({
            "models": self.config.models,
            "corpus": self.config.corpus,
            "sha256_cache": self.config.sha256_cache,
            "window": self.config.window,
            "tokens": self.config.tokens,
            "device": self.config.device,
            "compute_dtype": self.config.compute_dtype,
            "threads": self.config.threads,
            "repeats": self.config.repeats,
            "probes": probes,
        });
        let mut child = Command::new(&self.config.python)
            .arg(&self.config.script)
            .arg("--request")
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("启动前向脚本失败：{error}"))?;
        {
            let stdin = child
                .stdin
                .as_mut()
                .ok_or_else(|| "前向脚本 stdin 不可写".to_string())?;
            stdin
                .write_all(payload.to_string().as_bytes())
                .map_err(|error| format!("写入测量请求失败：{error}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|error| format!("等待前向脚本失败：{error}"))?;
        if !output.status.success() {
            return Err(format!(
                "前向脚本退出码 {:?}；stdout 为空或不是四元组，不补 0",
                output.status.code()
            ));
        }
        let value: Value = serde_json::from_slice(&output.stdout)
            .map_err(|error| format!("前向脚本输出不是 JSON：{error}"))?;
        Ok(read_measurements(&value))
    }
}

fn read_measurements(value: &Value) -> BTreeMap<String, Measurement> {
    let provenance = provenance_of(value);
    let digest_missing = provenance
        .as_ref()
        .and_then(|provenance| provenance.weights_sha256.as_deref())
        .map(|digest| digest.trim().is_empty())
        .unwrap_or(true);
    let mut out = BTreeMap::new();
    let Some(items) = value.get("measurements").and_then(|items| items.as_array()) else {
        return out;
    };
    for item in items {
        let Some(id) = item.get("id").and_then(|id| id.as_str()) else {
            continue;
        };
        let status = item
            .get("status")
            .and_then(|status| status.as_str())
            .unwrap_or("missing");
        if status != "ready" {
            out.insert(
                id.to_string(),
                Measurement::missing(
                    item.get("reason")
                        .and_then(|reason| reason.as_str())
                        .unwrap_or("前向脚本未给出该 probe 的读数；不补 0")
                        .to_string(),
                ),
            );
            continue;
        }
        let mut measurement = Measurement {
            status: "ready".into(),
            value: item.get("value").and_then(Value::as_f64),
            reference: item.get("reference").and_then(Value::as_f64),
            uncertainty: item.get("uncertainty").and_then(Value::as_f64),
            provenance: provenance.clone(),
            reason: None,
        };
        if digest_missing {
            measurement.status = "undetermined".into();
            measurement.reason = Some(
                "provenance 缺 weights_sha256：读数真实但不可追溯，按 undetermined 记".into(),
            );
        }
        out.insert(id.to_string(), measurement);
    }
    out
}

fn provenance_of(value: &Value) -> Option<Provenance> {
    let field = |path: &[&str]| -> Option<String> {
        let mut cursor = value;
        for key in path {
            cursor = cursor.get(*key)?;
        }
        cursor.as_str().map(str::to_string)
    };
    let tokens = value
        .get("window")
        .and_then(|window| window.get("tokens"))
        .and_then(Value::as_u64);
    Some(Provenance {
        provider: "real_forward".into(),
        operation: format!(
            "forward_nll/{}tokens",
            tokens.map(|tokens| tokens.to_string()).unwrap_or_else(|| "?".into())
        ),
        input_digest: field(&["weights", "sha256"]),
        weights_path: field(&["weights", "path"]),
        weights_sha256: field(&["weights", "sha256"]),
        tokens,
        device: field(&["device"]),
        torch_version: field(&["torch_version"]),
        timestamp: field(&["timestamp"]),
        script: field(&["script"]),
    })
}

impl EvidenceProvider for RealForwardProvider {
    fn prepare(&self, requests: &[MeasurementRequest]) {
        let mut cache = match self.cache.lock() {
            Ok(cache) => cache,
            Err(poisoned) => poisoned.into_inner(),
        };
        match self.run(requests) {
            Ok(results) => cache.extend(results),
            Err(reason) => {
                for request in requests {
                    cache.insert(
                        request.probe.clone(),
                        Measurement::missing(format!("真实前向未接通：{reason}")),
                    );
                }
            }
        }
    }

    fn measure(&self, request: &MeasurementRequest) -> Measurement {
        let cache = match self.cache.lock() {
            Ok(cache) => cache,
            Err(poisoned) => poisoned.into_inner(),
        };
        cache.get(&request.probe).cloned().unwrap_or_else(|| {
            Measurement::missing(format!(
                "真实前向没有返回 probe `{}` 的读数；不补 0",
                request.probe
            ))
        })
    }
}

#[cfg(test)]
mod tests;
