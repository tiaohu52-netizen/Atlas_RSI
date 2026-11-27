//! 四类后端产物的语义校验。
//!
//! 契约层（JSON Schema）只保证字段形状；这里检查跨字段规则：
//! identity 是否回显、`ok` 是否真带值、非 `ok` 是否说明原因。
//! `atlas check` 负责契约层；`atlas backend check` / `run` 负责这一层。

use std::collections::BTreeSet;

use crate::contract::{
    BackendManifest, BackendRequest, BackendResult, BackendSelection, CorpusSelector, ModelSelector,
};
use crate::{
    SCHEMA_BACKEND, SCHEMA_BACKEND_REQUEST, SCHEMA_BACKEND_RESULT, SCHEMA_BACKEND_SELECTION,
};

impl BackendManifest {
    /// 校验声明是否自洽；返回全部违规（空 = 通过）。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_BACKEND {
            out.push(format!(
                "schema 必须是 `{SCHEMA_BACKEND}`，收到 `{}`；请写对该版本或升级 Atlas",
                self.schema
            ));
        }
        if self.id.trim().is_empty() {
            out.push("id 为空；后端 id 必须非空且全局唯一".to_string());
        } else if self.id.contains('/')
            || self.id.contains('\\')
            || self.id.starts_with('.')
            || self.id.chars().any(char::is_control)
        {
            out.push(format!(
                "id `{}` 含路径分隔符、控制字符或以点开头；id 会被用作注册文件名，请改成安全的稳定名字",
                self.id
            ));
        }
        if self.kind.as_str().trim().is_empty() {
            out.push("kind 为空；请声明后端种类（开放词表，未知种类也接受）".to_string());
        }
        if self.transport.kind.as_str().trim().is_empty() {
            out.push("transport.kind 为空；请声明传输种类（如 exec）".to_string());
        }
        if self.transport.kind.as_str() == "exec" && self.transport.command.is_empty() {
            out.push(
                "transport.kind=exec 但 command 为空；请给出 argv（command[0] 是程序）".to_string(),
            );
        }
        if self.transport.kind.as_str() == "internal"
            && self
                .transport
                .handler
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
        {
            out.push(
                "transport.kind=internal 但 handler 为空；请给出 Atlas 进程内已注册的处理器名"
                    .to_string(),
            );
        }
        if self
            .transport
            .command
            .iter()
            .any(|part| part.trim().is_empty())
        {
            out.push("transport.command 含空字符串；argv 的每一项都必须非空".to_string());
        }
        if self.transport.timeout_ms == Some(0) {
            out.push(
                "transport.timeout_ms=0 会让每次调用立即失败；请给正数或删掉该字段表示不设超时"
                    .to_string(),
            );
        }
        if self
            .transport
            .cwd
            .as_deref()
            .map(|cwd| cwd.trim().is_empty())
            .unwrap_or(false)
        {
            out.push("transport.cwd 是空字符串；删掉该字段表示继承调用方目录".to_string());
        }
        for key in self.transport.env.keys() {
            if key.trim().is_empty() {
                out.push("transport.env 含空键名；环境变量名必须非空".to_string());
            }
        }
        if self.capabilities.is_empty() {
            out.push(
                "capabilities 为空：该后端不声明任何可计算量，Atlas 无法把任何请求解析到它"
                    .to_string(),
            );
        }
        for (index, selector) in self.models.iter().enumerate() {
            model_selector_violations(&format!("models[{index}]"), selector, &mut out);
        }
        for (index, selector) in self.corpora.iter().enumerate() {
            corpus_selector_violations(&format!("corpora[{index}]"), selector, &mut out);
        }
        for (index, capability) in self.capabilities.iter().enumerate() {
            let at = format!("capabilities[{index}]");
            if capability.quantity.trim().is_empty() {
                out.push(format!("{at}.quantity 为空；每条能力必须声明量名"));
            }
            for (unit_index, unit) in capability.units.iter().enumerate() {
                if unit.as_str().trim().is_empty() {
                    out.push(format!(
                        "{at}.units[{unit_index}] 是空字符串；删掉它，或给出真实单位"
                    ));
                }
            }
            let mut seen = BTreeSet::new();
            for name in &capability.required_parameters {
                if name.trim().is_empty() {
                    out.push(format!("{at}.required_parameters 含空名；请给出真实参数名"));
                } else if !seen.insert(name.as_str()) {
                    out.push(format!(
                        "{at}.required_parameters 重复声明 `{name}`；参数名必须唯一"
                    ));
                }
            }
            for (selector_index, selector) in capability.models.iter().enumerate() {
                model_selector_violations(
                    &format!("{at}.models[{selector_index}]"),
                    selector,
                    &mut out,
                );
            }
            for (selector_index, selector) in capability.corpora.iter().enumerate() {
                corpus_selector_violations(
                    &format!("{at}.corpora[{selector_index}]"),
                    selector,
                    &mut out,
                );
            }
        }
        out
    }
}

fn model_selector_violations(prefix: &str, selector: &ModelSelector, out: &mut Vec<String>) {
    for (field, value) in [
        ("id", &selector.id),
        ("format", &selector.format),
        ("uri_prefix", &selector.uri_prefix),
    ] {
        if value
            .as_deref()
            .map(|text| text.trim().is_empty())
            .unwrap_or(false)
        {
            out.push(format!(
                "{prefix}.{field} 是空字符串；删掉该字段（表示不限）或给出真实值"
            ));
        }
    }
    for key in selector.meta.keys() {
        if key.trim().is_empty() {
            out.push(format!("{prefix}.meta 含空键名；请给出真实键"));
        }
    }
}

fn corpus_selector_violations(prefix: &str, selector: &CorpusSelector, out: &mut Vec<String>) {
    for (field, value) in [
        ("id", &selector.id),
        ("format", &selector.format),
        ("language", &selector.language),
        ("uri_prefix", &selector.uri_prefix),
    ] {
        if value
            .as_deref()
            .map(|text| text.trim().is_empty())
            .unwrap_or(false)
        {
            out.push(format!(
                "{prefix}.{field} 是空字符串；删掉该字段（表示不限）或给出真实值"
            ));
        }
    }
    for key in selector.meta.keys() {
        if key.trim().is_empty() {
            out.push(format!("{prefix}.meta 含空键名；请给出真实键"));
        }
    }
}

impl BackendRequest {
    /// 校验请求是否自洽；返回全部违规。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_BACKEND_REQUEST {
            out.push(format!(
                "schema 必须是 `{SCHEMA_BACKEND_REQUEST}`，收到 `{}`",
                self.schema
            ));
        }
        if self.quantity.trim().is_empty() {
            out.push("quantity 为空；请给出要计算的量名".to_string());
        }
        if self.model.id.trim().is_empty() {
            out.push("model.id 为空；请给出模型身份".to_string());
        }
        for (field, value) in [
            ("model.uri", &self.model.uri),
            ("model.format", &self.model.format),
        ] {
            if value
                .as_deref()
                .map(|text| text.trim().is_empty())
                .unwrap_or(false)
            {
                out.push(format!("{field} 是空字符串；删掉该字段或给出真实值"));
            }
        }
        if let Some(corpus) = &self.corpus {
            if corpus.id.trim().is_empty() {
                out.push("corpus.id 为空；请给出语料身份或删掉 corpus".to_string());
            }
            for (field, value) in [
                ("corpus.uri", &corpus.uri),
                ("corpus.format", &corpus.format),
                ("corpus.language", &corpus.language),
            ] {
                if value
                    .as_deref()
                    .map(|text| text.trim().is_empty())
                    .unwrap_or(false)
                {
                    out.push(format!("{field} 是空字符串；删掉该字段或给出真实值"));
                }
            }
        }
        if let Some(unit) = &self.unit {
            if unit.as_str().trim().is_empty() {
                out.push("unit 是空字符串；删掉该字段（由后端选择）或给出真实单位".to_string());
            }
        }
        for key in self.params.keys() {
            if key.trim().is_empty() {
                out.push("params 含空键名；请给出真实参数名".to_string());
            }
        }
        out
    }
}

impl BackendResult {
    /// 校验结果本身是否自洽；返回全部违规。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_BACKEND_RESULT {
            out.push(format!(
                "schema 必须是 `{SCHEMA_BACKEND_RESULT}`，收到 `{}`",
                self.schema
            ));
        }
        if self.identity.quantity.trim().is_empty() {
            out.push("identity.quantity 为空；请回显请求里的量名".to_string());
        }
        if self.identity.model.trim().is_empty() {
            out.push("identity.model 为空；请回显请求里的模型 id".to_string());
        }
        if self
            .identity
            .corpus
            .as_deref()
            .map(|corpus| corpus.trim().is_empty())
            .unwrap_or(false)
        {
            out.push("identity.corpus 是空字符串；没有语料就删掉该字段".to_string());
        }
        if self.status.is_ok() {
            match &self.value {
                Some(value) if !value.is_null() => {}
                _ => out.push(
                    "status=ok 但 value 缺失或为 null；真实测量必须带非空值，算不出就改报 missing/error"
                        .to_string(),
                ),
            }
            match &self.unit {
                Some(unit) if !unit.as_str().trim().is_empty() => {}
                _ => out.push(
                    "status=ok 但 unit 缺失；真实测量必须带单位（开放词表，未知单位也接受）"
                        .to_string(),
                ),
            }
            if self
                .reason
                .as_deref()
                .map(|reason| !reason.trim().is_empty())
                .unwrap_or(false)
            {
                out.push("status=ok 却带了 reason；成功的测量不该同时声明原因".to_string());
            }
            if self.identity.backend.trim().is_empty() {
                out.push(
                    "status=ok 但 identity.backend 为空；请通过 ATLAS_BACKEND_ID 或请求回显实际后端 id"
                        .to_string(),
                );
            }
        } else {
            if !self
                .reason
                .as_deref()
                .map(|reason| !reason.trim().is_empty())
                .unwrap_or(false)
            {
                out.push(format!(
                    "status={} 但没有 reason；非 ok 结果必须说明缺什么或失败在哪",
                    self.status.as_str()
                ));
            }
            if self.value.is_some() {
                out.push("非 ok 结果却带了 value；失败 / 缺失时不得附带看似可用的数值".to_string());
            }
        }
        if !self.provenance.backend.is_empty() && self.provenance.backend != self.identity.backend {
            out.push(format!(
                "provenance.backend `{}` 与 identity.backend `{}` 不一致；请如实回显",
                self.provenance.backend, self.identity.backend
            ));
        }
        out
    }

    /// 结果与请求逐字段核对；返回全部违规（含结果自身违规）。
    pub fn violations_against(&self, request: &BackendRequest) -> Vec<String> {
        let mut out = self.violations();
        let expected = request.identity();
        if self.identity.quantity != expected.quantity {
            out.push(format!(
                "identity.quantity `{}` 与请求 `{}` 不一致；请原样回显",
                self.identity.quantity, expected.quantity
            ));
        }
        if self.identity.pathway != expected.pathway {
            out.push(format!(
                "identity.pathway `{}` 与请求 `{}` 不一致；请原样回显",
                self.identity.pathway, expected.pathway
            ));
        }
        if self.identity.model != expected.model {
            out.push(format!(
                "identity.model `{}` 与请求 `{}` 不一致；请原样回显",
                self.identity.model, expected.model
            ));
        }
        if self.identity.corpus != expected.corpus {
            out.push(format!(
                "identity.corpus {:?} 与请求 {:?} 不一致；请原样回显",
                self.identity.corpus, expected.corpus
            ));
        }
        // 请求显式指定后端时，结果必须回显同一个；请求留空时，
        // 只有非 ok 的合成结果允许 backend 为空（表示没有任何后端能接）。
        if !expected.backend.is_empty() && self.identity.backend != expected.backend {
            out.push(format!(
                "identity.backend `{}` 与请求 `{}` 不一致；请原样回显",
                self.identity.backend, expected.backend
            ));
        }
        if self.status.is_ok() {
            if let (Some(want), Some(got)) = (&request.unit, &self.unit) {
                if want != got {
                    out.push(format!(
                        "unit `{}` 与请求 `{}` 不一致；后端要么按请求返回，要么在 result 里说明无法换算",
                        got.as_str(),
                        want.as_str()
                    ));
                }
            }
        }
        if expected.backend.is_empty()
            && self.identity.backend.trim().is_empty()
            && self.status.is_ok()
        {
            out.push(
                "请求未指定 backend 且结果 status=ok，但 identity.backend 为空；Atlas 无法记录这条测量来自谁"
                    .to_string(),
            );
        }
        out
    }
}

impl BackendSelection {
    /// 校验选择结果是否自洽。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_BACKEND_SELECTION {
            out.push(format!(
                "schema 必须是 `{SCHEMA_BACKEND_SELECTION}`，收到 `{}`",
                self.schema
            ));
        }
        if self.ok != !self.matches.is_empty() {
            out.push(
                "ok 必须等于 matches 非空；没有匹配就写 ok=false，不要用 ok 冒充解析成功"
                    .to_string(),
            );
        }
        if self.identity.quantity.trim().is_empty() {
            out.push("identity.quantity 为空；请回显请求里的量名".to_string());
        }
        if self.identity.model.trim().is_empty() {
            out.push("identity.model 为空；请回显请求里的模型 id".to_string());
        }
        for (index, item) in self.matches.iter().enumerate() {
            if item.backend.trim().is_empty() {
                out.push(format!("matches[{index}].backend 为空；请给出后端 id"));
            }
            if item.quantity != self.identity.quantity {
                out.push(format!(
                    "matches[{index}].quantity `{}` 与请求 `{}` 不一致",
                    item.quantity, self.identity.quantity
                ));
            }
            if item.pathway != self.identity.pathway {
                out.push(format!(
                    "matches[{index}].pathway `{}` 与请求 `{}` 不一致",
                    item.pathway, self.identity.pathway
                ));
            }
        }
        for (index, item) in self.misses.iter().enumerate() {
            if item.backend.trim().is_empty() {
                out.push(format!("misses[{index}].backend 为空；请给出后端 id"));
            }
            if item.reason.trim().is_empty() {
                out.push(format!("misses[{index}].reason 为空；缺失必须说明原因"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;
