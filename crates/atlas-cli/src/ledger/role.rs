//! `atlas ledger role`：计算三索引角色卡。

use atlas_ledger::RoleArtifact;

use crate::{Args, Fault};

use super::{out_path, read_json};

pub(super) fn cmd_role(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let paths: Vec<String> = if !args.positional.is_empty() {
        args.positional.clone()
    } else if let Some(value) = args.flag("input") {
        vec![value.to_string()]
    } else {
        return Err(Fault::Usage("缺角色卡输入文件".to_string()));
    };
    let mut inputs = Vec::with_capacity(paths.len());
    for path in &paths {
        let mut artifact: RoleArtifact = read_json(path)?;
        if let Some(raw) = args.flag("cond-threshold") {
            artifact.cond_threshold = raw
                .parse::<f64>()
                .map_err(|err| Fault::Usage(format!("--cond-threshold 不是数：{err}")))?;
        }
        inputs.push(artifact);
    }
    let out = out_path(&args)?;
    let mut artifact = if inputs.len() == 1 {
        atlas_ledger::build_role(inputs.remove(0))
    } else {
        atlas_ledger::aggregate_role(&inputs)
    }
    .map_err(|err| Fault::Runtime(format!("角色卡构建失败：{err}")))?;
    artifact.replicas = paths.clone();
    crate::jsonio::write_json(&out, &artifact)?;
    println!(
        "[ok] {}（cards={} missing={} data_scalars={} replicas={}）",
        out.display(),
        artifact.cards.len(),
        artifact.missing.len(),
        artifact.data_scalars.len(),
        artifact.replicas.len()
    );
    Ok(())
}
