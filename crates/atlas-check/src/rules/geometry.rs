//! Structural consistency for intervention geometry and resolved plans.

use atlas_space::geometry::InterventionGeometry;
use atlas_space::geometry::InterventionPlan;
use atlas_space::geometry::MechanismCandidate;
use atlas_space::geometry::RegionUnit;
use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_GEOMETRY: &str = "space.intervention_geometry_consistency";
pub(crate) const TH_GEOMETRY: &str =
    "schema/model 非空；每层 1 个 index；layer path 唯一；已知 head 几何满足 n_heads×head_dim=output_width";
pub(crate) const FIX_GEOMETRY: &str =
    "重新运行 atlas model geometry；缺失字段保持 missing，不要手填猜测";

pub(crate) const ID_PLAN: &str = "space.intervention_plan_consistency";
pub(crate) const TH_PLAN: &str =
    "schema/model 非空；每个 primitive 有 module、0 ≤ lo < hi、where ∈ {input,output}";
pub(crate) const FIX_PLAN: &str =
    "重新运行 atlas worker resolve；缺几何时先补 atlas model geometry";

pub(crate) const ID_REGION: &str = "space.region_unit_consistent";
pub(crate) const TH_REGION: &str = "schema/id/module 非空；dim 必须满足 0 ≤ lo < hi";
pub(crate) const FIX_REGION: &str =
    "重新运行 atlas space region；切片端点必须显式且 lo < hi";

pub(crate) const ID_MECHANISM: &str = "space.mechanism_candidate_consistent";
pub(crate) const TH_MECHANISM: &str =
    "supported 必须有 1 个 control、control_effect 与 ≥1 条 evidence，且 |effect|>|control_effect|；undetermined/rejected 必须有 reason";
pub(crate) const FIX_MECHANISM: &str =
    "补对照与证据，或把结论降为 undetermined；没有对照不能声称机制";

fn report(errors: Vec<String>, id: &str, threshold: &str, fix: &str) -> Vec<Violation> {
    errors
        .into_iter()
        .map(|message| violation(id, threshold, fix, &message))
        .collect()
}

pub(crate) fn check_intervention_geometry(value: &Value) -> Vec<Violation> {
    let geometry: InterventionGeometry = match serde_json::from_value(value.clone()) {
        Ok(geometry) => geometry,
        Err(error) => {
            return vec![violation(
                ID_GEOMETRY,
                TH_GEOMETRY,
                FIX_GEOMETRY,
                &format!("无法按 atlas.intervention_geometry/1 解析：{error}"),
            )]
        }
    };
    report(geometry.validate(), ID_GEOMETRY, TH_GEOMETRY, FIX_GEOMETRY)
}

pub(crate) fn check_intervention_plan(value: &Value) -> Vec<Violation> {
    let plan: InterventionPlan = match serde_json::from_value(value.clone()) {
        Ok(plan) => plan,
        Err(error) => {
            return vec![violation(
                ID_PLAN,
                TH_PLAN,
                FIX_PLAN,
                &format!("无法按 atlas.intervention_plan/1 解析：{error}"),
            )]
        }
    };
    report(plan.validate(), ID_PLAN, TH_PLAN, FIX_PLAN)
}

pub(crate) fn check_mechanism_candidate(value: &Value) -> Vec<Violation> {
    let candidate: MechanismCandidate = match serde_json::from_value(value.clone()) {
        Ok(candidate) => candidate,
        Err(error) => {
            return vec![violation(
                ID_MECHANISM,
                TH_MECHANISM,
                FIX_MECHANISM,
                &format!("无法按 atlas.mechanism_candidate/1 解析：{error}"),
            )]
        }
    };
    report(candidate.validate(), ID_MECHANISM, TH_MECHANISM, FIX_MECHANISM)
}

pub(crate) fn check_region_unit(value: &Value) -> Vec<Violation> {
    let region: RegionUnit = match serde_json::from_value(value.clone()) {
        Ok(region) => region,
        Err(error) => {
            return vec![violation(
                ID_REGION,
                TH_REGION,
                FIX_REGION,
                &format!("无法按 atlas.region_unit/1 解析：{error}"),
            )]
        }
    };
    report(region.validate(), ID_REGION, TH_REGION, FIX_REGION)
}
