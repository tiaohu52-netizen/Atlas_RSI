//! Comparison 的构造与跨字段自检。
//!
//! 2026-12-05 W156 拆分：正文逐字节搬自 compare.rs（只移动，不重写）。

use super::*;

impl Comparison {
    /// 由两侧与关系生产一条比较；结论与差值都来自 [`verdict`]。
    #[allow(clippy::too_many_arguments)] // Preserve the public comparison constructor.
    pub fn new(
        id: String,
        attempted_operation: String,
        left: ComparisonOperand,
        right: ComparisonOperand,
        relation: RelationRef,
        transport_candidate: TransportCandidateStatus,
        transport_validation: TransportValidationStatus,
        mut provenance: ComparisonProvenance,
    ) -> Self {
        // Every comparison must be replayable and state its claim boundary.
        // Keep caller-supplied metadata when present; otherwise bind the
        // constructor's actual operands and relation.
        provenance
            .meta
            .entry("derivation".to_string())
            .or_insert_with(|| {
                serde_json::json!({
                    "method": "atlas.compute.compare",
                    "left": {
                        "artifact": left.artifact,
                        "output": left.output,
                        "value": left.value,
                    },
                    "right": {
                        "artifact": right.artifact,
                        "output": right.output,
                        "value": right.value,
                    },
                    "relation": relation.relation,
                    "tolerance": relation.tolerance,
                    "domain": relation.domain,
                })
            });
        provenance
            .meta
            .entry("claim_boundary".to_string())
            .or_insert_with(|| {
                serde_json::json!({
                    "level": "l3",
                    "statement": "比较只覆盖两侧已登记读数在声明的关系与领域内的结论；不重新测量，也不把差值外推到其他 scope/estimator",
                    "domain": relation.domain,
                })
            });
        let verdict = verdict(&left, &right, &relation);
        let execution_status = match verdict.outcome {
            ComparisonOutcome::Undetermined => BackendStatus::Undetermined,
            _ => BackendStatus::Ok,
        };
        Self {
            schema: SCHEMA_COMPARISON.to_string(),
            id,
            attempted_operation,
            left,
            right,
            relation,
            execution_status,
            payload_kind: ValueKind::Point,
            difference: verdict.difference,
            relative_difference: verdict.relative_difference,
            relation_outcome: verdict.outcome,
            transport_candidate,
            transport_validation,
            reason: verdict.reason,
            reference: None,
            uncertainty: None,
            unexplained: verdict.unexplained,
            provenance,
            meta: Map::new(),
        }
    }

    /// 读取一份比较产物；不拒绝未知的开放词表名字。
    pub fn from_json_value(value: &Value) -> Result<Self, serde_json::Error> {
        serde_json::from_value(value.clone())
    }

    /// 装入调用方提供的外部证据（参照 / 不确定度）。
    ///
    /// `new` 不替调用方发明统计证据；需要 `validated` 或统计结论时由这里显式装入，
    /// 缺哪一项仍由 [`Comparison::violations`] 拒绝。
    pub fn with_evidence(mut self, reference: Option<Reference>, uncertainty: Option<Uncertainty>) -> Self {
        self.reference = reference;
        self.uncertainty = uncertainty;
        self
    }

    /// 装入调用方声明的关系结论（如外部预注册检验）。
    ///
    /// Atlas 只复算自己认识的关系；其余关系的结论必须由声明方给出，缺证据仍由
    /// [`Comparison::violations`] 拒绝。执行状态表示「这次比较跑成了」，与关系结论分维。
    pub fn with_outcome(mut self, outcome: ComparisonOutcome) -> Self {
        self.execution_status = match outcome {
            ComparisonOutcome::Undetermined => BackendStatus::Undetermined,
            _ => BackendStatus::Ok,
        };
        self.relation_outcome = outcome;
        self
    }

    /// 跨字段违规：闸门用同一个 [`verdict`] 复算，手改的结论过不了第二遍。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_COMPARISON {
            out.push(format!("schema 必须是 `{SCHEMA_COMPARISON}`"));
        }
        for (name, value) in [
            ("id", self.id.as_str()),
            ("attempted_operation", self.attempted_operation.as_str()),
            ("left.artifact", self.left.artifact.as_str()),
            ("left.output", self.left.output.as_str()),
            ("right.artifact", self.right.artifact.as_str()),
            ("right.output", self.right.output.as_str()),
            ("relation.relation", self.relation.relation.as_str()),
            ("relation.domain", self.relation.domain.as_str()),
            ("provenance.produced_by", self.provenance.produced_by.as_str()),
        ] {
            if value.trim().is_empty() {
                out.push(format!("{name} 不能为空"));
            }
        }
        if !self.attempted_operation.contains(self.relation.relation.as_str()) {
            out.push("attempted_operation 必须显式绑定 relation.relation".to_string());
        }
        if self.provenance.argv.is_empty()
            || self.provenance.argv.iter().any(|arg| arg.trim().is_empty())
        {
            out.push("provenance.argv 必须是非空、可回放的完整参数向量".to_string());
        }
        let has_boundary = self.provenance.meta.get("derivation").is_some_and(|value| {
            value.as_str().is_some_and(|text| !text.trim().is_empty())
                || value.as_object().is_some_and(|object| !object.is_empty())
        }) && self.provenance.meta.get("claim_boundary").is_some_and(|value| {
            value.as_str().is_some_and(|text| !text.trim().is_empty())
                || value.as_object().is_some_and(|object| !object.is_empty())
        });
        let has_replay = self.provenance.meta.get("replay_provenance").is_some_and(|value| {
            value.as_str().is_some_and(|text| !text.trim().is_empty())
                || value.as_object().is_some_and(|object| !object.is_empty())
        });
        if !has_boundary && !has_replay {
            out.push("Comparison 必须带可回放 derivation/claim_boundary 或完整 replay_provenance".to_string());
        }
        out.extend(self.left.identity.violations("left.identity"));
        out.extend(self.right.identity.violations("right.identity"));
        out.extend(stray_witnesses(&self.left));
        out.extend(stray_witnesses(&self.right));
        for (side, operand) in [("left", &self.left), ("right", &self.right)] {
            if let Some(value) = operand.value {
                if !value.is_finite() {
                    out.push(format!("{side}.value 必须是有限数"));
                }
            }
        }
        if let Some(tolerance) = self.relation.tolerance {
            if !tolerance.is_finite() || tolerance < 0.0 {
                out.push("relation.tolerance 必须是有限非负数".to_string());
            }
        }
        for (index, gap) in self.unexplained.iter().enumerate() {
            if gap.trim().is_empty() {
                out.push(format!(
                    "unexplained[{index}] 是空字符串；写出来的缺口必须说清缺的是哪个事实"
                ));
            }
        }
        if matches!(
            self.transport_validation,
            TransportValidationStatus::Validated
        ) && self.reference.is_none()
        {
            out.push(
                "transport_validation=validated 必须带 reference（held-out 验证证据）".to_string(),
            );
        }

        let verdict = verdict(&self.left, &self.right, &self.relation);
        let statistical = matches!(
            self.relation_outcome,
            ComparisonOutcome::EmpiricalEquivalenceSupported
                | ComparisonOutcome::NonEquivalent
        );
        if verdict.outcome == ComparisonOutcome::Incomparable {
            if self.relation_outcome != ComparisonOutcome::Incomparable {
                out.push(format!(
                    "两侧身份不可比，relation_outcome 不能声明 `{}`",
                    self.relation_outcome.as_str()
                ));
            }
            if self.difference.is_some() || self.relative_difference.is_some() {
                out.push("incomparable 的比较不得携带差值；不可比就不相减".to_string());
            }
        } else if statistical {
            let proof_input = self.relation.meta.get("proof_input").is_some_and(|value| {
                value.as_object().is_some_and(|object| {
                    object.get("argv").and_then(Value::as_array).is_some_and(|argv| {
                        !argv.is_empty() && argv.iter().all(|item| item.as_str().is_some_and(|text| !text.trim().is_empty()))
                    }) && object.get("dataset").and_then(Value::as_str).is_some_and(|text| !text.trim().is_empty())
                })
            });
            if self.reference.is_none()
                || self.uncertainty.is_none()
                || self.relation.proof.as_deref().unwrap_or("").trim().is_empty()
                || !proof_input
            {
                out.push(format!(
                    "`{}` 必须同时带 reference、uncertainty、非空 proof 与可执行 proof_input（argv + dataset）",
                    self.relation_outcome.as_str()
                ));
            }
        } else if self.relation_outcome != verdict.outcome {
            out.push(format!(
                "relation_outcome `{}` 与按两侧值复算出的 `{}` 不一致",
                self.relation_outcome.as_str(),
                verdict.outcome.as_str()
            ));
        }
        if self.relation_outcome != ComparisonOutcome::Incomparable {
            if !same(self.difference, verdict.difference) {
                out.push("difference 与两侧值复算的结果不一致".to_string());
            }
            if !same(self.relative_difference, verdict.relative_difference) {
                out.push("relative_difference 与两侧值复算的结果不一致".to_string());
            }
        }
        out
    }
}
