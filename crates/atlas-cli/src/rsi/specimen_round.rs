//! `atlas rsi specimen-round`: open one specimen round, or judge the round that
//! came back from the observation side.
//!
//! The round itself is proposed by `atlas_recursion::rsi::specimen_round`, so
//! the CLI does not carry a second implementation of the selection law. What
//! this command adds is the end-to-end proof the round needs: the instrument
//! certificate behind the round is checked on the observation side as well, so
//! a broken instrument cannot open a round whose effect claim it will produce,
//! and a round without a certificate is refused instead of being given one.

use atlas_recursion::rsi::specimen_round::{
    feedback, instrument, propose, propose_certified, violations, RoundRequest, SpecimenRound,
    SCHEMA_ROUND_REQUEST,
};
use serde_json::{json, Value};
use std::path::Path;

use crate::{jsonio, Args, Fault};

const USAGE: &str = "specimen-round 提议一个标本回合；--certificate 给它带上 F3 仪器证书（判据是 Rust 侧的\nInstrumentCertificate::violations，与 Python 侧同一套规则）。没有证书的回合，效果主张就没有\n仪器背书——观测端会照实说它没有证书，不会默认补一张；\n每个产物落盘前过复算自检，不过即拒绝。";

/// The Python program that checks the instrument on the observation side.
const INSTRUMENT_CHECK: &str = "import json,sys\nfrom atlas_runtime.specimens.instrument_check import check_round_instrument\ndoc=json.load(sys.stdin)\nprint(json.dumps(check_round_instrument(doc.get('observation'), doc.get('receipt')), ensure_ascii=False))\n";

/// The subcommand entry point.
pub(super) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &["json"])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage("specimen-round 需要 <request.json>".into()))?;
    match args.flag("observe") {
        Some(observation) => judge(&args, path, observation),
        None => open(&args, path),
    }
}

/// Propose one round from a request.
fn open(args: &Args, request_path: &str) -> Result<(), Fault> {
    let request: RoundRequest = read_json(request_path)?;
    if request.schema != SCHEMA_ROUND_REQUEST {
        return Err(Fault::Usage(format!(
            "请求的 schema 必须是 {SCHEMA_ROUND_REQUEST}，收到 {}",
            request.schema
        )));
    }
    let certificate = match args.flag("certificate") {
        Some(path) => Some(certificate(path)?),
        None => None,
    };
    let round = match &certificate {
        Some(certificate) => propose_certified(&request, None, certificate)
            .map_err(|error| Fault::Runtime(format!("specimen-round 提案失败：{error}")))?,
        None => propose(&request, None)
            .map_err(|error| Fault::Runtime(format!("specimen-round 提案失败：{error}")))?,
    };
    let problems = violations(&round);
    if !problems.is_empty() {
        return Err(Fault::Runtime(format!(
            "specimen-round 复算自检失败：{}",
            problems.join("；")
        )));
    }
    emit(args, &round)?;
    eprintln!(
        "rsi specimen-round propose: round={} instrument={:?} challenge={:?}",
        round.request.frame.round,
        round.value.instrument,
        round.value.challenge
    );
    Ok(())
}

/// Judge the round the observation side measured.
fn judge(args: &Args, round_path: &str, observation_path: &str) -> Result<(), Fault> {
    let round: SpecimenRound = read_json(round_path)?;
    // The instrument is checked on the observation side, against the round that
    // actually came back: a round without a certificate is refused here.
    check_instrument(&round)?;
    let observation: feedback::RoundObservation = read_json(observation_path)?;
    let report = feedback::observe(&round, &observation).map_err(|error| {
        Fault::Runtime(format!("specimen-round 观测反馈失败：{error}"))
    })?;
    let problems = feedback::violations(&report);
    if !problems.is_empty() {
        return Err(Fault::Runtime(format!(
            "specimen-round 反馈复算自检失败：{}",
            problems.join("；")
        )));
    }
    emit(args, &report)?;
    eprintln!(
        "rsi specimen-round observe: counterexample_certified={} needs={} next_instrument={:?}",
        report.value.counterexample_certified,
        report.value.needs.len(),
        report.value.next_instrument
    );
    Ok(())
}

/// Read one instrument certificate and refuse a broken one.
fn certificate(path: &str) -> Result<instrument::InstrumentCertificate, Fault> {
    let mut value: Value = read_json(path)?;
    // The certificate file carries its schema id; the certificate itself does
    // not carry one, so the id is dropped before the receipt is read.
    if let Some(object) = value.as_object_mut() {
        object.remove("schema");
    }
    let certificate: instrument::InstrumentCertificate = serde_json::from_value(value)
        .map_err(|error| Fault::Runtime(format!("{path} 不是一张仪器证书：{error}")))?;
    let problems = instrument::certificate_violations(&certificate);
    if !problems.is_empty() {
        return Err(Fault::Runtime(format!(
            "specimen-round 观测端的仪器证书不合规：{}",
            problems.join("；")
        )));
    }
    Ok(certificate)
}

/// Check the instrument on the observation side.
fn check_instrument(round: &SpecimenRound) -> Result<(), Fault> {
    let worker_runtime = crate::worker::runtime_root()?;
    let root = worker_runtime.path;
    let mut command = crate::commands::python_module(
        &root,
        "specimens/instrument_check",
        INSTRUMENT_CHECK,
    )?;
    command.current_dir(&root);
    let payload = json!({"observation": round, "receipt": Value::Null});
    let mut child = command
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(runtime)?;
    {
        use std::io::Write;
        let stdin = child
            .stdin
            .as_mut()
            .ok_or_else(|| Fault::Runtime("仪器检查失败：没有可写的标准输入".into()))?;
        stdin
            .write_all(payload.to_string().as_bytes())
            .map_err(|error| Fault::Runtime(format!("仪器检查失败：{error}")))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|error| Fault::Runtime(format!("仪器检查失败：{error}")))?;
    if !output.status.success() {
        return Err(Fault::Runtime(format!(
            "仪器检查失败：{}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let problems: Vec<String> = serde_json::from_str(text.trim()).map_err(|error| {
        Fault::Runtime(format!("仪器检查失败：无法解析仪器检查结果：{error}"))
    })?;
    if !problems.is_empty() {
        return Err(Fault::Runtime(format!(
            "specimen-round 观测端的仪器证书不合规：{}",
            problems.join("；")
        )));
    }
    Ok(())
}

/// Write the result to --out when the caller asked for a file, and print it.
fn emit<T: serde::Serialize>(args: &Args, value: &T) -> Result<(), Fault> {
    if let Some(out) = args.flag("out") {
        jsonio::write_json(Path::new(out), value)?;
    }
    jsonio::emit(args, value)
}

/// Turn an IO error into a runtime fault.
fn runtime(error: impl std::fmt::Display) -> Fault {
    Fault::Runtime(error.to_string())
}

/// Read one JSON document from a file.
fn read_json<T: serde::de::DeserializeOwned>(path: &str) -> Result<T, Fault> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| Fault::Runtime(format!("读 {} 失败：{error}", path)))?;
    serde_json::from_str(&text)
        .map_err(|error| Fault::Runtime(format!("解析 {} 失败：{error}", path)))
}
