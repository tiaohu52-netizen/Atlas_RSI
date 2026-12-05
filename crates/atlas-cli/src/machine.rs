//! `atlas machine` runs the combined experiment or compares predictions with specimen measurements.

use std::collections::BTreeMap;
use std::path::Path;

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use atlas_recursion::rsi::specimen_lab::{
    attach_observations, attach_predictions, cooperative, LabRequest, SCHEMA_SPECIMEN_LAB_REQUEST,
};
use atlas_recursion::rsi::{machine_violations, run_machine, MachineRequest};

use crate::args::Args;
use crate::Fault;

const USAGE: &str = "\
用法：
  atlas machine run [<request.json>] [--seed N] [--out <报告.json>]
  atlas machine specimen <request.json> [--predictions <预测文件.json>] [--observations <观测文件.json>] [--discover-cooperation <config.json>] [--out <报告.json>]

run 执行压缩与重构、尺度公式发现、标本与 Atlas 的共同改进实验。
压缩方案在开发集上选择。尺度公式分别用校准集拟合、开发集选择、封存集评估。报告分项给出结果和开销。
缺省运行小规模实验。也可用 request.json 声明实验配置。

specimen 比较标本的事前预测与独立测量，保留逐题读数。输入为 atlas.specimen_lab_request/1。
它调用 recursion.specimen_lab，输出 atlas.specimen_lab_report/1，默认写到标准输出。--out 指定文件。
--predictions 读取 mode=predict 产出的预报，不覆盖请求中已有的 transfer；可单独使用，未观测时保留待验证状态。
--observations 把独立观测装入已有预报的请求；两个文件一起给时先装预报、再装观测，无需预填 transfer。
两者都接受裸 atlas.specimen_transfer/1 或顶层含 anchor 的报告，不启动 worker。
--discover-cooperation 为每个路由标本寻找并执行预测所需的计算，将报告加入实验请求。
用 atlas schema --kind specimen_lab_request 查看请求，用 atlas check <报告.json> 复核。";

/// 顶层整机入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.into()));
    };
    match command.as_str() {
        "run" => run_command(&argv[1..]),
        "specimen" => specimen_command(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 machine 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn specimen_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let [path] = args.positional.as_slice() else {
        return Err(Fault::Usage(USAGE.into()));
    };
    if let Some(flag) = args.flags.keys().find(|k| {
        !matches!(
            k.as_str(),
            "out" | "store" | "predictions" | "observations" | "discover-cooperation"
        )
    }) {
        return Err(Fault::Usage(format!(
            "machine specimen 不支持 --{flag}\n{USAGE}"
        )));
    }
    let (catalog, _) = crate::catalog::discover()?;
    let store = crate::component::open_store(args.flag("store").map(Path::new))?;
    let value = match (
        args.flag("predictions"),
        args.flag("observations"),
        args.flag("discover-cooperation"),
    ) {
        (None, None, None) => crate::jsonio::read_json(path)?,
        (predictions, observations, config) => {
            let mut request: LabRequest = crate::jsonio::read_json(path)?;
            if let Some(file) = predictions {
                let anchor = crate::jsonio::read_json(file)?;
                attach_predictions(&mut request, &anchor)
                    .map_err(|reason| Fault::Runtime(format!("--predictions {file}：{reason}")))?;
            }
            if let Some(file) = observations {
                let anchor = crate::jsonio::read_json(file)?;
                attach_observations(&mut request, &anchor)
                    .map_err(|reason| Fault::Runtime(format!("--observations {file}：{reason}")))?;
            }
            if let Some(file) = config {
                attach_cooperation(&catalog, store.as_ref(), &mut request, file)?;
            }
            serde_json::to_value(request).map_err(|error| Fault::Runtime(error.to_string()))?
        }
    };
    let inputs = BTreeMap::from([(
        "request".into(),
        TypedValue {
            schema: SCHEMA_SPECIMEN_LAB_REQUEST.into(),
            value,
        },
    )]);
    let result = catalog.invoke_with_store("recursion.specimen_lab", &inputs, store.as_ref());
    match (result.status, result.output) {
        (ResultStatus::Ready, Some(report)) => crate::jsonio::emit(&args, &report.value),
        (status, _) => {
            let details = result
                .issues
                .iter()
                .map(|issue| {
                    format!(
                        "{}@{}: {} ({})",
                        issue.code, issue.path, issue.message, issue.unlock
                    )
                })
                .collect::<Vec<_>>()
                .join("；");
            Err(Fault::Runtime(format!(
                "{} 未产生报告（{status:?}）：{details}",
                result.operation
            )))
        }
    }
}

fn attach_cooperation(
    catalog: &Catalog,
    store: Option<&atlas_store::Store>,
    request: &mut LabRequest,
    file: &str,
) -> Result<(), Fault> {
    let config = crate::jsonio::read_json(file)?;
    cooperative::discover_panel(request, &config, |case| {
        atlas_assembly::cooperate::run_with_store(catalog, case, store)
    })
    .and_then(|panel| cooperative::attach_cooperations(request, panel))
    .map_err(|reason| Fault::Runtime(format!("--discover-cooperation {file}：{reason}")))
}

fn run_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    if args.positional.len() > 1 {
        return Err(Fault::Usage(USAGE.into()));
    }
    if args.positional.first().is_some() && args.flag("seed").is_some() {
        return Err(Fault::Usage(
            "显式 request.json 与 --seed 不能同时使用；请直接修改请求中的种子".into(),
        ));
    }
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<MachineRequest, _>(Path::new(path))?
    } else {
        let seed = args
            .flag("seed")
            .map(|value| {
                value
                    .parse::<u64>()
                    .map_err(|_| Fault::Usage(format!("无效种子 `{value}`")))
            })
            .transpose()?
            .unwrap_or(0xA71A5);
        MachineRequest::standard(seed)
    };
    let report = run_machine(&request)
        .map_err(|error| Fault::Runtime(format!("整机运行失败：{}", error.reason())))?;
    let violations = machine_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "整机复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "machine: 存储换代 {} 族；sealed 泛化公式 {} 条；Atlas 接受改进 {}；开放缺口 {}；digest={}",
        report.accepted_storage_families,
        report.accepted_scaling_formulas,
        report.accepted_atlas_improvements,
        report.open_gaps,
        report.machine_digest
    );
    eprintln!(
        "cost: 编码 {}；谱 {}；量化探针 {}；公式拟合 {}；RSI 候选 {}；投影评估 {}",
        report.cost.storage_encodings,
        report.cost.spectral_evaluations,
        report.cost.compression_probes,
        report.cost.formula_fits,
        report.cost.rsi_candidate_evaluations,
        report.cost.projection_likelihood_evaluations
    );
    Ok(())
}
