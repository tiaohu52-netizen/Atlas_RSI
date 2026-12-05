//! 目录计数口径：同一次发现结果在 native 面与 worker 挂载面上的两个数字。
//!
//! 同一个「目录有多少操作」被四个出口问过：`atlas capability doctor`、
//! `atlas component catalog`、`atlas agent coverage --json` 与 MCP `atlas_doctor`。
//! 前两个只数 native 目录、后两个数 manifest 全量，而只有后两个带口径标签 ——
//! 读前两个的人会以为 worker.* 那部分不存在。这里把两个数字与它们的关系写成一份
//! 可对账的标签：manifest（worker 已挂载的目录）= native（编译目录）+ worker.*。
//!
//! 默认路径只报 native：worker.* 的登记量只能从 Python worker 的 `operation_index`
//! 读出来，而那份索引的每个字段都是 op 模块的声明 —— 一次真实探测要起独立解释器并
//! 导入 torch 这类重依赖，对一次本机自检来说代价过高。默认因此把 worker / manifest
//! 字段发布成 null，并在 `reason` 里写明缺失与去处；`--probe` 才现场挂一次，把
//! manifest 全量测出来。缺失不折成 0，也不折成 native 数。
//!
//! 数字全部来自**测量**，不是常量：
//! - native：调用方交给本模块的那份目录的操作 / 组件数；
//! - manifest：把 worker.* 真的挂到那份目录的克隆上之后数出来的操作 / 组件数；
//! - worker：挂载后目录里 component == "worker" 的操作数与组件数。
//!
//! 探测没成时（这台机器起不来 worker）worker / manifest 同样是 null，原因写进
//! reason，而不是把「没看见 worker」折成「worker 为 0 且 manifest 就是 native」。
//! 判据与 MCP `atlas_doctor` 的 catalog_scope 相同，两个面对同一份目录给出同一结论。
//!
//! 词表沿用已有的 `catalog_scope` / `count_scope`（MCP `atlas_doctor` 与
//! `atlas agent coverage --json` 在用）：`fields` / `covers` / `excludes` / `reason`，
//! 完整时 reason 为 null。

use atlas_assembly::Catalog;
use serde_json::{json, Value};

/// worker.* 登记量的测量状态。
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProbeState {
    /// 本命令不探测 worker：worker / manifest 字段给 null，原因写进 reason。
    NotRequested,
    /// 探测执行了但没成：worker / manifest 字段同样给 null（缺失不折成 0）。
    Failed(String),
    /// 探测成功：worker / manifest 是从挂载后的目录数出来的。
    Measured,
}

/// 一份目录在两个面上的计数事实。
pub(crate) struct CatalogScope {
    native_operations: usize,
    native_components: usize,
    worker_operations: Option<usize>,
    worker_components: Option<usize>,
    manifest_operations: Option<usize>,
    manifest_components: Option<usize>,
    /// 这份目录里是否真的登记了 `worker.*` 操作；未探测时为 None。
    worker_mounted: Option<bool>,
    probe: ProbeState,
}

/// 默认路径的原因：为什么不在这条命令里测 worker，以及全量数去哪读。
const NOT_PROBED_REASON: &str = "本命令不探测 worker：worker.* 的登记量只能由 Python worker 的 operation_index 报出，一次真实探测要起独立解释器并导入每个 op 模块；worker / manifest 字段因此给 null，而不是把缺失折成 0 或 native 数。manifest 全量 = native + worker.* 见 atlas agent coverage --json（它在同一次运行里真实探测 worker），或给本命令加 --probe 现场测一次";

const MANIFEST_SOURCE: &str =
    "atlas_catalog：把登记进 manifest 的 worker.* 真的挂到同一份目录的克隆上之后量出来的总数";

const IDENTITY: &str =
    "manifest = native + worker.*；components = native +（manifest 登记了 worker.* 时的 1）";

impl CatalogScope {
    /// 只报这份目录的 native 面：不探测 worker，worker / manifest 字段是 null。
    pub(crate) fn native_only(native: &Catalog) -> Self {
        Self {
            native_operations: native.operations().len(),
            native_components: native.components().len(),
            worker_operations: None,
            worker_components: None,
            manifest_operations: None,
            manifest_components: None,
            worker_mounted: None,
            probe: ProbeState::NotRequested,
        }
    }

    /// 同一份目录的 native 面 + 把 worker.* 挂到它的克隆上之后的 manifest 面。
    ///
    /// 这是本模块唯一会起 worker 探测的入口：调用方要显式选择它（`--probe`）。
    pub(crate) fn with_worker_probe(native: &Catalog) -> Self {
        let native_operations = native.operations().len();
        let native_components = native.components().len();
        match mount_worker(native) {
            Ok(mounted) => {
                let operations = mounted.operations();
                let worker_operations = operations
                    .iter()
                    .filter(|operation| operation.component == "worker")
                    .count();
                let worker_components = if worker_operations > 0 { 1 } else { 0 };
                Self {
                    native_operations,
                    native_components,
                    worker_operations: Some(worker_operations),
                    worker_components: Some(worker_components),
                    manifest_operations: Some(operations.len()),
                    manifest_components: Some(mounted.components().len()),
                    worker_mounted: Some(worker_operations > 0),
                    probe: ProbeState::Measured,
                }
            }
            Err(reason) => Self {
                native_operations,
                native_components,
                worker_operations: None,
                worker_components: None,
                manifest_operations: None,
                manifest_components: None,
                worker_mounted: None,
                probe: ProbeState::Failed(reason),
            },
        }
    }

    /// 恒等式：manifest = native + worker.*。
    ///
    /// 没探测过 worker 时返回 None（「没判定」不是「不一致」）。两侧都测过时才是
    /// 布尔值：manifest 来自挂载后的目录，native 来自调用方那份目录，worker 来自
    /// 挂载后目录里 component == "worker" 的操作。
    pub(crate) fn reconciled(&self) -> Option<bool> {
        match (
            self.manifest_operations,
            self.worker_operations,
            self.manifest_components,
            self.worker_components,
        ) {
            (
                Some(manifest_operations),
                Some(worker_operations),
                Some(manifest_components),
                Some(worker_components),
            ) => Some(
                manifest_operations == self.native_operations + worker_operations
                    && manifest_components == self.native_components + worker_components,
            ),
            _ => None,
        }
    }

    fn probe_failed(&self) -> bool {
        matches!(self.probe, ProbeState::Failed(_))
    }

    /// 本命令的口径是否站得住：未探测（口径已写明）或测出来对账一致。
    ///
    /// 显式要求探测却没测成、或测出来对账不一致，都算不自洽。
    pub(crate) fn check_passes(&self) -> bool {
        match &self.probe {
            ProbeState::NotRequested => true,
            ProbeState::Failed(_) => false,
            ProbeState::Measured => self.reconciled() == Some(true),
        }
    }

    fn operations_json(&self) -> Value {
        json!({
            "manifest": self.manifest_operations,
            "native": self.native_operations,
            "worker": self.worker_operations,
        })
    }

    fn components_json(&self) -> Value {
        json!({
            "manifest": self.manifest_components,
            "native": self.native_components,
            "worker": self.worker_components,
        })
    }

    /// 一句话说明两面的关系；没测或没测成时把缺失与原因写在同一句里。
    pub(crate) fn detail(&self) -> String {
        match (&self.probe, self.manifest_operations) {
            (ProbeState::Measured, Some(manifest_operations)) => {
                let verdict = if self.reconciled() == Some(true) {
                    "一致"
                } else {
                    "不一致"
                };
                format!(
                    "manifest {manifest_operations} operations / {} components = native {} + worker.* {}（对账 {verdict}）",
                    self.manifest_components.unwrap_or_default(),
                    self.native_operations,
                    self.worker_operations.unwrap_or_default()
                )
            }
            (ProbeState::Failed(reason), _) => format!(
                "native {} operations / {} components（worker 未挂载：{reason}；manifest 总量不在此声明）",
                self.native_operations, self.native_components
            ),
            _ => format!(
                "native {} operations / {} components（本命令口径只覆盖 native 目录；worker.* 未探测，manifest 总量不在此声明）",
                self.native_operations, self.native_components
            ),
        }
    }

    /// 口径的缺失原因；完整（测过且无缺失）时为 None。
    pub(crate) fn reason(&self) -> Option<String> {
        match &self.probe {
            ProbeState::NotRequested => Some(NOT_PROBED_REASON.to_string()),
            ProbeState::Failed(reason) => Some(format!("worker 未挂载：{reason}")),
            ProbeState::Measured => None,
        }
    }

    fn covers(&self) -> Vec<&'static str> {
        if self.probe_failed() || self.worker_mounted != Some(true) {
            vec!["native"]
        } else {
            vec!["native", "worker"]
        }
    }

    fn excludes(&self) -> Vec<&'static str> {
        if self.probe_failed() || self.worker_mounted != Some(true) {
            vec!["worker"]
        } else {
            Vec::new()
        }
    }

    /// 两面的来源与恒等式：挂在检查上的 `count_scope`（与 MCP 同词表）。
    pub(crate) fn sources(&self, native_source: &str) -> Value {
        let manifest = match &self.probe {
            ProbeState::Measured => MANIFEST_SOURCE.to_string(),
            _ => "未探测：本命令没有把 worker.* 挂到目录上，manifest 面不声明".to_string(),
        };
        json!({
            "manifest": manifest,
            "native": native_source,
            "identity": IDENTITY,
        })
    }

    /// 发布形态：与 MCP `atlas_doctor` 的 catalog_scope 同一份词表。
    ///
    /// 它以元数据发布，不进 `checks`：检查是「通过 / 未通过」，本命令没探测 worker
    /// 就不该替这次对账下任何一端的判定。对账检查留在手里有已挂载 manifest 的
    /// MCP `atlas_doctor` 那一面。
    pub(crate) fn to_json(&self, native_source: &str) -> Value {
        json!({
            "operations": self.operations_json(),
            "components": self.components_json(),
            "worker_mounted": self.worker_mounted,
            "reconciled": self.reconciled(),
            "fields": ["operations", "components"],
            "covers": self.covers(),
            "excludes": self.excludes(),
            "reason": self.reason(),
            "detail": self.detail(),
            "sources": self.sources(native_source),
        })
    }

    /// `atlas component catalog` 的清单口径：这份 JSON 的 operations 数组覆盖什么。
    ///
    /// 清单只列 native 目录，所以 `covers` 是 native、`excludes` 是 worker；数字
    /// 只写本次真的量出来的那些，没测的字段是 null。
    pub(crate) fn listing_count_scope(&self) -> Value {
        // 清单的 operations / components 数组永远只含 native 目录的操作与组件：
        // 这一条的 covers 与测量口径无关，探测过 worker 也不改变数组里有什么。
        json!({
            "fields": ["operations", "components"],
            "covers": ["native"],
            "excludes": ["worker"],
            "reason": self.listing_reason(),
        })
    }

    fn listing_reason(&self) -> String {
        match &self.probe {
            ProbeState::Measured => format!(
                "本 JSON 的 operations / components 数组是 native 目录（{} / {}）；worker.* {} 条挂在同一份目录的 worker 桥上（atlas component invoke 可达，完整清单见 atlas agent coverage --json）；manifest 全量 {} operations / {} components",
                self.native_operations,
                self.native_components,
                self.worker_operations.unwrap_or_default(),
                self.manifest_operations.unwrap_or_default(),
                self.manifest_components.unwrap_or_default()
            ),
            ProbeState::Failed(reason) => format!(
                "本 JSON 的 operations / components 数组是 native 目录（{} / {}）；worker 探测未成（{reason}），worker.* 与 manifest 的数量未知",
                self.native_operations, self.native_components
            ),
            ProbeState::NotRequested => format!(
                "本 JSON 的 operations / components 数组是 native 目录（{} / {}）；worker.* 未探测，worker.* 与 manifest 的数量给 null 而不是 0 或 native 数；manifest 全量 = native + worker.* 见 atlas agent coverage --json，或给本命令加 --probe",
                self.native_operations, self.native_components
            ),
        }
    }

    /// 把对账结果挂到共享检查上：测过时 catalog 报 manifest 全量并列出分解，
    /// availability 的数字标成 native 口径；没测时两个检查都只报 native 并写明
    /// 口径。文字与判据与 MCP `announce_catalog_scope` 相同。
    pub(crate) fn announce(&self, checks: &mut [Value], native_source: &str) {
        let measured = self.probe == ProbeState::Measured;
        for check in checks.iter_mut() {
            match check.get("name").and_then(Value::as_str) {
                Some("catalog") => {
                    if measured {
                        check["detail"] = json!(format!(
                            "{} operations / {} components（manifest 全量 = native {} + worker.* {}）",
                            self.manifest_operations.unwrap_or_default(),
                            self.manifest_components.unwrap_or_default(),
                            self.native_operations,
                            self.worker_operations.unwrap_or_default()
                        ));
                    } else {
                        check["detail"] = json!(format!(
                            "native {} operations / {} components（本命令不探测 worker.*；manifest 全量见 atlas agent coverage --json）",
                            self.native_operations, self.native_components
                        ));
                    }
                    check["operations"] = self.operations_json();
                    check["components"] = self.components_json();
                    check["count_scope"] = self.sources(native_source);
                    check["scope"] = json!({
                        "fields": ["operations", "components"],
                        "covers": self.covers(),
                        "excludes": self.excludes(),
                        "reason": self.reason(),
                    });
                }
                Some("availability") => {
                    let detail = check["detail"].as_str().unwrap_or_default().to_string();
                    check["detail"] = json!(if measured {
                        format!(
                            "native {detail}（worker.* {} 个的可用性见 catalog 检查）",
                            self.worker_operations.unwrap_or_default()
                        )
                    } else {
                        format!("native {detail}（worker.* 不在本命令口径内）")
                    });
                    check["operations"] = json!({"native": self.native_operations});
                    check["count_scope"] =
                        json!("native 目录：与 capability_checks 的 catalog 检查同一份发现结果");
                }
                _ => {}
            }
        }
    }
}

/// 把 worker.* 挂到目录的克隆上并数出来；失败时不改原目录，把原因交给调用方。
fn mount_worker(native: &Catalog) -> Result<Catalog, String> {
    let mut mounted = native.clone();
    crate::catalog::attach_worker_bridge(&mut mounted, None, None, true)
        .map_err(|error| error.to_string())?;
    Ok(mounted)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 用给定计数造一份口径事实：测量本身要 worker 可执行体，判据要能单独钉住。
    fn measured_fixture(
        native_operations: usize,
        native_components: usize,
        manifest_operations: usize,
        manifest_components: usize,
        worker_operations: usize,
        worker_components: usize,
    ) -> CatalogScope {
        CatalogScope {
            native_operations,
            native_components,
            worker_operations: Some(worker_operations),
            worker_components: Some(worker_components),
            manifest_operations: Some(manifest_operations),
            manifest_components: Some(manifest_components),
            worker_mounted: Some(worker_operations > 0),
            probe: ProbeState::Measured,
        }
    }

    fn native_fixture(native_operations: usize, native_components: usize) -> CatalogScope {
        CatalogScope {
            native_operations,
            native_components,
            worker_operations: None,
            worker_components: None,
            manifest_operations: None,
            manifest_components: None,
            worker_mounted: None,
            probe: ProbeState::NotRequested,
        }
    }

    fn failed_fixture(reason: &str) -> CatalogScope {
        CatalogScope {
            native_operations: 424,
            native_components: 75,
            worker_operations: None,
            worker_components: None,
            manifest_operations: None,
            manifest_components: None,
            worker_mounted: None,
            probe: ProbeState::Failed(reason.to_string()),
        }
    }

    /// 契约：挂载后的 542 / 76 必须对得上 native 424 / 75 + worker.* 118 / 1。
    #[test]
    fn the_identity_reads_manifest_as_native_plus_worker() {
        let scope = measured_fixture(424, 75, 542, 76, 118, 1);
        assert_eq!(scope.reconciled(), Some(true), "{}", scope.detail());
        assert_eq!(scope.operations_json()["manifest"], json!(542));
        assert_eq!(scope.operations_json()["native"], json!(424));
        assert_eq!(scope.operations_json()["worker"], json!(118));
        assert_eq!(scope.components_json()["worker"], json!(1));
        assert_eq!(scope.covers(), vec!["native", "worker"]);
        assert!(scope.excludes().is_empty());
        assert_eq!(scope.reason(), None);
        let detail = scope.detail();
        assert!(detail.contains("manifest 542"), "{detail}");
        assert!(detail.contains("native 424"), "{detail}");
        assert!(detail.contains("worker.* 118"), "{detail}");
        assert!(detail.contains("对账 一致"), "{detail}");
    }

    /// 契约：差额不成立时报不一致，而不是把两个数字并排放着。
    /// 把 reconciled 改成常量 Some(true)，这条就红。
    #[test]
    fn a_broken_identity_is_reported_as_a_mismatch() {
        let scope = measured_fixture(424, 75, 542, 76, 100, 1);
        assert_eq!(scope.reconciled(), Some(false), "{}", scope.detail());
        assert!(scope.detail().contains("不一致"), "{}", scope.detail());
        assert_eq!(scope.to_json("test")["reconciled"], json!(false));
        assert!(!scope.check_passes());
    }

    /// 契约：不探测 worker 时 worker / manifest 字段是 null（不是 0、不是 native 数），
    /// 口径用 covers / excludes / reason 写明，并且不给这条检查发 ok。
    /// 把 worker_operations 折成 Some(0) 或把 reconciled 折成 Some(true)，这条就红。
    #[test]
    fn an_unprobed_scope_reports_native_only_without_folding() {
        let scope = native_fixture(424, 75);
        let published = scope.to_json("test");
        assert_eq!(published["operations"]["native"], json!(424));
        assert_eq!(published["operations"]["worker"], Value::Null);
        assert_eq!(published["operations"]["manifest"], Value::Null);
        assert_eq!(published["components"]["worker"], Value::Null);
        assert_eq!(published["worker_mounted"], Value::Null);
        assert_eq!(published["reconciled"], Value::Null);
        assert_eq!(published["covers"], json!(["native"]));
        assert_eq!(published["excludes"], json!(["worker"]));
        assert_eq!(published["fields"], json!(["operations", "components"]));
        let reason = published["reason"].as_str().expect("reason");
        assert!(reason.contains("本命令不探测 worker"), "{reason}");
        assert!(reason.contains("atlas agent coverage --json"), "{reason}");
        let detail = published["detail"].as_str().expect("detail");
        assert!(detail.contains("native 424"), "{detail}");
        assert!(detail.contains("未探测"), "{detail}");
        // 口径以元数据发布：没有 status / ok 这两个「检查」字段。
        assert!(published.get("status").is_none(), "{published}");
        assert!(published.get("ok").is_none(), "{published}");
        assert!(scope.check_passes());
    }

    /// 契约：探测没成时 worker / manifest 同样是 null，原因必须出现在 reason 里；
    /// 显式要求了探测却没测成，本命令的口径不算站得住。
    #[test]
    fn an_unmounted_worker_says_why_the_numbers_are_missing() {
        let scope = failed_fixture("起不来 worker");
        let reason = scope.reason().expect("reason");
        assert!(reason.contains("worker 未挂载"), "{reason}");
        assert!(reason.contains("起不来 worker"), "{reason}");
        assert_eq!(scope.to_json("test")["worker_mounted"], Value::Null);
        assert_eq!(scope.to_json("test")["operations"]["worker"], Value::Null);
        assert_eq!(scope.reconciled(), None);
        let detail = scope.detail();
        assert!(detail.contains("worker 未挂载"), "{detail}");
        assert!(detail.contains("起不来 worker"), "{detail}");
        assert_eq!(scope.to_json("test")["covers"], json!(["native"]));
        assert_eq!(scope.to_json("test")["excludes"], json!(["worker"]));
        assert!(!scope.check_passes());
    }

    /// 契约：清单口径只说清单覆盖 native，并点明 worker.* 的数量与去处。
    #[test]
    fn the_listing_scope_names_what_the_json_does_not_contain() {
        let scope = measured_fixture(424, 75, 542, 76, 118, 1);
        let listing = scope.listing_count_scope();
        assert_eq!(listing["covers"], json!(["native"]));
        assert_eq!(listing["excludes"], json!(["worker"]));
        let reason = listing["reason"].as_str().expect("reason");
        assert!(reason.contains("424 / 75"), "{reason}");
        assert!(reason.contains("worker.* 118"), "{reason}");
        assert!(reason.contains("542"), "{reason}");
    }

    /// 契约：没探测时的清单口径同样给 null 而不是 0，并指出全量数在哪。
    #[test]
    fn the_listing_scope_of_an_unprobed_scope_says_the_numbers_are_null() {
        let scope = native_fixture(424, 75);
        let listing = scope.listing_count_scope();
        assert_eq!(listing["covers"], json!(["native"]));
        assert_eq!(listing["excludes"], json!(["worker"]));
        let reason = listing["reason"].as_str().expect("reason");
        assert!(reason.contains("null"), "{reason}");
        assert!(reason.contains("atlas agent coverage --json"), "{reason}");
    }

    /// 契约：挂在共享检查上的 catalog 数字换成 manifest 全量，availability 标 native。
    /// 撤掉 announce，这条就红。
    #[test]
    fn the_shared_checks_quote_the_same_total() {
        let mut checks = vec![
            json!({"name": "catalog", "ok": true, "status": "ok", "detail": "424 operations / 75 components"}),
            json!({"name": "availability", "ok": true, "status": "ok", "detail": "424 ready / 0 unavailable"}),
        ];
        let scope = measured_fixture(424, 75, 542, 76, 118, 1);
        scope.announce(&mut checks, "test");
        assert_eq!(
            checks[0]["detail"],
            json!("542 operations / 76 components（manifest 全量 = native 424 + worker.* 118）")
        );
        assert_eq!(checks[0]["operations"]["worker"], json!(118));
        assert_eq!(
            checks[1]["detail"],
            json!("native 424 ready / 0 unavailable（worker.* 118 个的可用性见 catalog 检查）")
        );
    }

    /// 契约：没探测时共享检查只报 native，并在 detail 与 scope 里写明口径。
    #[test]
    fn the_shared_checks_of_an_unprobed_scope_stay_native() {
        let mut checks = vec![
            json!({"name": "catalog", "ok": true, "status": "ok", "detail": "424 operations / 75 components"}),
            json!({"name": "availability", "ok": true, "status": "ok", "detail": "424 ready / 0 unavailable"}),
        ];
        let scope = native_fixture(424, 75);
        scope.announce(&mut checks, "test");
        let catalog = checks[0]["detail"].as_str().expect("detail");
        assert!(catalog.contains("native 424"), "{catalog}");
        assert!(!catalog.contains("542"), "{catalog}");
        assert_eq!(checks[0]["operations"]["worker"], Value::Null);
        assert_eq!(checks[0]["scope"]["covers"], json!(["native"]));
        assert_eq!(checks[0]["scope"]["excludes"], json!(["worker"]));
        let availability = checks[1]["detail"].as_str().expect("detail");
        assert!(availability.contains("不在本命令口径内"), "{availability}");
    }

    /// 契约：两个出口发布同一份数字对象，catalog 的 424 与 doctor 的 native 能逐字节对上。
    #[test]
    fn the_published_scope_is_the_same_object_for_both_commands() {
        let scope = native_fixture(424, 75);
        let published = scope.to_json("test");
        assert_eq!(published["operations"]["native"], json!(424));
        assert_eq!(published["components"]["native"], json!(75));
        assert_eq!(published["fields"], json!(["operations", "components"]));
    }
}
