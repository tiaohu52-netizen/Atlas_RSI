use std::collections::BTreeMap;

use atlas_recursion::rsi::sim::runtime::{
    self, SCHEMA_MODEL_CAPTURE_REQUEST, SCHEMA_MODEL_CREATE_REQUEST, SCHEMA_MODEL_MEASUREMENT,
    SCHEMA_MODEL_MEASURE_REQUEST, SCHEMA_MODEL_SEARCH_REPORT, SCHEMA_MODEL_SEARCH_REQUEST,
    SCHEMA_MODEL_TRAJECTORY, SCHEMA_MODEL_TRAJECTORY_REQUEST,
};
use atlas_store::{Store, StoreError};
use atlas_weights::model::safetensors::{self, SCHEMA_MODEL_ARTIFACT, SCHEMA_MODEL_IMPORT_REQUEST};
use atlas_weights::model::{
    self, ModelError, ModelRef, ModelTensorAddressRequest, ModelVersion,
    SCHEMA_MODEL_CROSSOVER_REQUEST, SCHEMA_MODEL_EDIT_REQUEST, SCHEMA_MODEL_EDIT_RESULT,
    SCHEMA_MODEL_INPUT_ROWS, SCHEMA_MODEL_LINEAGE_REPORT, SCHEMA_MODEL_MUTATE_REQUEST,
    SCHEMA_MODEL_REF, SCHEMA_MODEL_SCALE_EDIT_REQUEST, SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST,
    SCHEMA_MODEL_TENSOR_REF, SCHEMA_MODEL_VERSION,
};

use crate::{Catalog, Component, Operation, OperationResult, ResultStatus, TypedValue};

use super::adapter::{failure, operation, operation_with_optional, parse, ready, serialize};

pub(crate) struct ModelComponents;

const MODEL: (&str, &str, &str) = ("model", SCHEMA_MODEL_REF, "模型版本清单的内容摘要");

impl super::adapter::ComponentAdapter for ModelComponents {
    fn component(&self) -> Component {
        let mut create = operation(
            "model",
            "create",
            &[(
                "request",
                SCHEMA_MODEL_CREATE_REQUEST,
                "Rust BF16 分类器或因果解码器的初始化参数",
            )],
            ("model", SCHEMA_MODEL_REF, "已保存权重的模型版本"),
            true,
            None,
        );
        create.read_only = false;
        let mut edit = operation_with_optional(
            "model",
            "edit",
            &[
                MODEL,
                (
                    "target",
                    SCHEMA_MODEL_TENSOR_REF,
                    "与父版本绑定的目标张量地址",
                ),
                (
                    "request",
                    SCHEMA_MODEL_EDIT_REQUEST,
                    "低秩编辑程序与保留约束",
                ),
            ],
            &[(
                "preserve",
                SCHEMA_MODEL_INPUT_ROWS,
                "在该模型版本与张量上实测的保留输入",
            )],
            (
                "edit",
                SCHEMA_MODEL_EDIT_RESULT,
                "派生版本与实际写入后的漂移",
            ),
            true,
            None,
        );
        edit.version = "2".into();
        edit.read_only = false;
        let mut scale_edit = operation(
            "model",
            "scale_edit",
            &[(
                "request",
                SCHEMA_MODEL_SCALE_EDIT_REQUEST,
                "对已存编辑按因子缩放 α，从子版本派生新候选",
            )],
            (
                "edit",
                SCHEMA_MODEL_EDIT_RESULT,
                "派生版本与实际写入后的漂移",
            ),
            true,
            None,
        );
        scale_edit.version = "2".into();
        scale_edit.read_only = false;
        let mut mutate = operation(
            "model",
            "mutate",
            &[(
                "request",
                SCHEMA_MODEL_MUTATE_REQUEST,
                "按声明指令扰动已存编辑（α 缩放与追加秩一项）",
            )],
            (
                "edit",
                SCHEMA_MODEL_EDIT_RESULT,
                "派生版本与实际写入后的漂移",
            ),
            true,
            None,
        );
        mutate.version = "2".into();
        mutate.read_only = false;
        let mut crossover = operation(
            "model",
            "crossover",
            &[(
                "request",
                SCHEMA_MODEL_CROSSOVER_REQUEST,
                "在声明断点重组同父版本的两个已存编辑程序",
            )],
            (
                "edit",
                SCHEMA_MODEL_EDIT_RESULT,
                "派生版本与实际写入后的漂移",
            ),
            true,
            None,
        );
        crossover.version = "2".into();
        crossover.read_only = false;
        let mut search = operation(
            "model",
            "search",
            &[(
                "request",
                SCHEMA_MODEL_SEARCH_REQUEST,
                "从种子编辑派生声明臂位并以种子为参照测轨迹适应度",
            )],
            (
                "report",
                SCHEMA_MODEL_SEARCH_REPORT,
                "逐臂回执、适应度与失败记录；不裁定赢家",
            ),
            true,
            None,
        );
        search.version = "2".into();
        search.read_only = false;
        let mut import = operation(
            "model",
            "import",
            &[(
                "request",
                SCHEMA_MODEL_IMPORT_REQUEST,
                "本地 safetensors 文件路径",
            )],
            ("model", SCHEMA_MODEL_REF, "带实际存储张量的权重版本"),
            true,
            None,
        );
        import.read_only = false;
        let mut export = operation(
            "model",
            "export",
            &[MODEL],
            (
                "artifact",
                SCHEMA_MODEL_ARTIFACT,
                "可供其他程序读取的 safetensors 存储对象",
            ),
            true,
            None,
        );
        export.read_only = false;
        Component {
            id: "model".into(),
            version: "1".into(),
            operations: vec![
                create,
                import,
                operation(
                    "model",
                    "inspect",
                    &[MODEL],
                    (
                        "version",
                        SCHEMA_MODEL_VERSION,
                        "模型配置、张量地址和父版本",
                    ),
                    true,
                    None,
                ),
                operation(
                    "model",
                    "lineage",
                    &[MODEL],
                    (
                        "lineage",
                        SCHEMA_MODEL_LINEAGE_REPORT,
                        "从链根到该版本的完整清单序列",
                    ),
                    true,
                    None,
                ),
                operation(
                    "model",
                    "tensor",
                    &[
                        MODEL,
                        (
                            "request",
                            SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST,
                            "按调用方声明的 key 寻址该模型版本中的张量",
                        ),
                    ],
                    (
                        "target",
                        SCHEMA_MODEL_TENSOR_REF,
                        "与不可变模型版本绑定的完整张量地址",
                    ),
                    true,
                    None,
                ),
                operation(
                    "model",
                    "capture",
                    &[
                        MODEL,
                        (
                            "request",
                            SCHEMA_MODEL_CAPTURE_REQUEST,
                            "目标张量和 token 样本",
                        ),
                    ],
                    (
                        "inputs",
                        SCHEMA_MODEL_INPUT_ROWS,
                        "目标张量收到的实际输入行",
                    ),
                    true,
                    None,
                ),
                edit,
                scale_edit,
                mutate,
                crossover,
                search,
                export,
                operation_with_optional(
                    "model",
                    "measure",
                    &[
                        MODEL,
                        (
                            "request",
                            SCHEMA_MODEL_MEASURE_REQUEST,
                            "用同口径测量的 token 样本",
                        ),
                    ],
                    &[("baseline", SCHEMA_MODEL_REF, "可选的对照版本")],
                    (
                        "measurement",
                        SCHEMA_MODEL_MEASUREMENT,
                        "由已保存权重计算的 logits 和目标概率",
                    ),
                    true,
                    None,
                ),
                operation_with_optional(
                    "model",
                    "trajectory",
                    &[
                        MODEL,
                        (
                            "request",
                            SCHEMA_MODEL_TRAJECTORY_REQUEST,
                            "前缀与明确的合格续写集合",
                        ),
                    ],
                    &[("baseline", SCHEMA_MODEL_REF, "可选的对照版本")],
                    (
                        "probability",
                        SCHEMA_MODEL_TRAJECTORY,
                        "合格续写总概率与成功条件下的分布",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "overwriting existing model versions".into(),
                "selecting a winner without a supplied criterion".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        _inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        failure(
            operation,
            ResultStatus::NeedsInput,
            "needs_store",
            "store",
            "model operations need the Atlas content-addressed store",
            "use an Atlas agent task or pass --store to atlas component invoke",
        )
    }

    fn invoke_with_store(
        &self,
        _catalog: &Catalog,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
        store: Option<&Store>,
    ) -> OperationResult {
        let Some(store) = store else {
            return self.invoke(operation, inputs);
        };
        let result = (|| match operation.id.as_str() {
            "model.create" => encode(
                operation,
                runtime::create(store, &parse(operation, inputs, "request")?),
            ),
            "model.import" => encode(
                operation,
                safetensors::import(store, &parse(operation, inputs, "request")?),
            ),
            "model.export" => encode(
                operation,
                safetensors::export(store, &parse(operation, inputs, "model")?),
            ),
            "model.inspect" => encode(
                operation,
                ModelVersion::load(store, &parse(operation, inputs, "model")?),
            ),
            "model.lineage" => encode(
                operation,
                model::model_lineage(store, &parse(operation, inputs, "model")?),
            ),
            "model.tensor" => encode(
                operation,
                model::address_tensor(
                    store,
                    &parse(operation, inputs, "model")?,
                    &parse::<ModelTensorAddressRequest>(operation, inputs, "request")?,
                ),
            ),
            "model.capture" => encode(
                operation,
                runtime::capture(
                    store,
                    &parse(operation, inputs, "model")?,
                    &parse(operation, inputs, "request")?,
                ),
            ),
            "model.edit" => {
                let preserve = optional(operation, inputs, "preserve")?;
                encode(
                    operation,
                    model::edit_model(
                        store,
                        &parse(operation, inputs, "model")?,
                        &parse(operation, inputs, "target")?,
                        &parse(operation, inputs, "request")?,
                        preserve.as_ref(),
                    ),
                )
            }
            "model.scale_edit" => encode(
                operation,
                model::scale_edit(store, &parse(operation, inputs, "request")?),
            ),
            "model.mutate" => encode(
                operation,
                model::mutate_edit(store, &parse(operation, inputs, "request")?),
            ),
            "model.crossover" => encode(
                operation,
                model::crossover_edit(store, &parse(operation, inputs, "request")?),
            ),
            "model.search" => encode(
                operation,
                runtime::search_models(store, &parse(operation, inputs, "request")?),
            ),
            "model.measure" => {
                let baseline: Option<ModelRef> = optional(operation, inputs, "baseline")?;
                encode(
                    operation,
                    runtime::measure(
                        store,
                        &parse(operation, inputs, "model")?,
                        baseline.as_ref(),
                        &parse(operation, inputs, "request")?,
                    ),
                )
            }
            "model.trajectory" => {
                let baseline: Option<ModelRef> = optional(operation, inputs, "baseline")?;
                encode(
                    operation,
                    runtime::measure_trajectory(
                        store,
                        &parse(operation, inputs, "model")?,
                        baseline.as_ref(),
                        &parse(operation, inputs, "request")?,
                    ),
                )
            }
            _ => Err(failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                "operation",
                "unknown model operation",
                "use the operation catalog",
            )),
        })();
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(result) => result,
        }
    }
}

fn optional<T: serde::de::DeserializeOwned>(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
    port: &str,
) -> Result<Option<T>, OperationResult> {
    inputs
        .contains_key(port)
        .then(|| parse(operation, inputs, port))
        .transpose()
}

fn encode<T: serde::Serialize>(
    operation: &Operation,
    value: Result<T, ModelError>,
) -> Result<serde_json::Value, OperationResult> {
    match value {
        Ok(value) => serialize(value),
        Err(error) => {
            let (status, code, unlock) = match &error {
                ModelError::NeedsBackend(_) => (
                    ResultStatus::NeedsComponent,
                    "needs_backend",
                    "supply a backend supporting this model or tensor",
                ),
                ModelError::Store(StoreError::NotFound(_)) => (
                    ResultStatus::NeedsInput,
                    "missing_artifact",
                    "use the store containing the model manifest and its weights",
                ),
                _ => (
                    ResultStatus::Error,
                    "model_operation_failed",
                    "check the model reference and operation inputs",
                ),
            };
            Err(failure(
                operation,
                status,
                code,
                &operation.id,
                error.to_string(),
                unlock,
            ))
        }
    }
}
