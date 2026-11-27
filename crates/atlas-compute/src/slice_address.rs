//! 切片寻址操作数：把 `atlas.computation/2` 的一条输入解释成一个**切片声明**。
//!
//! `parameter.*` / `vector.*` 的操作数不是裸数组，而是 `atlas-space` 定义的切片
//! （`atlas.model_space/1` 的 `ParameterSlice` / `VectorSlice`）或指向它的地址。
//! 本模块只回答两件事：
//!
//! 1. **这个切片声明了什么**（`id` / `shape` / `dtype` / `n` / `frame` / `transforms` /
//!    `digest` / `store`）——图级可比性规则只读这些声明；
//! 2. **它的数值载荷在哪里**——内联就解成数字，不在就如实报告缺哪条边。
//!
//! 数学不在这里：解出数字之后一律交给 `atlas-formula` 的工程公式库（见
//! [`crate::evaluate::slice_ops`]）；本模块只搬运表示形式（base64 字节 → 数字），不做算术。
//!
//! # 声明住在哪儿（契约决定，不是我挑的）
//!
//! [`crate::validate`] 要求 `inputs[].value` 是**数字或同构数字数组**，所以切片对象本身
//! 不能直接当内联值写。三个合法的落点，按优先级从高到低：
//!
//! 1. `inputs[].meta.slice` —— 原样嵌入的切片对象，字段集见 [`SliceFamily::contract`]
//!    （`id / shape / dtype / n / frame / transforms / value / digest / store / meta`）；
//! 2. `inputs[].meta` —— 宿主输入的自由区，用同一组键名平铺声明；
//! 3. `inputs[].tensor` —— [`atlas_core::tensor::TensorRef`]：契约里真实存在的张量地址，
//!    自带 `source`（store 根）/ `key` / `digest` / `dtype` / `shape` / `frame`。
//!
//! 载荷的落点：`slice.value`（数字数组或 ValueRef）→ `inputs[].value`（数字数组，
//! 现有 `atlas.slice_*` 包一直用的就是这个槽位）→ 都没有就是「没内联载荷」。
//!
//! 同一个维度在两个落点里声明成**不同**的值时，本模块不挑一个：那是误写，直接报错。
//!
//! # frame / transforms 读的是契约字段
//!
//! DESIGN_INTERNAL_SPACE_20261025 §2.3 / §2.4 / §3.1–§3.3 要求切片自带坐标系身份与有序变换链，
//! 这两个字段今天**在契约里**：`atlas-space` 的 `ParameterSlice` 与 `VectorSlice` 都声明了
//! `frame: Option<String>` 与 `transforms: Option<Vec<String>>`（serde `default` +
//! `skip_serializing_if`，纯增字段，旧产物照常通过校验）。本模块读的就是这组声明字段：
//! 落点 1 / 2 用同名键，落点 3 用 `TensorRef.frame`（张量地址自己声明的字段）。
//!
//! [`atlas_core::tensor::TensorRef`] 的 `meta` 是宿主自由区，**不**承担身份声明：设计没有把
//! `transforms` 放在张量地址上，本模块也就不去那里读它——要声明变换链，就写在切片声明里。
//! 字段名的唯一权威是 `atlas-space` 的两个类型；那边序列化出来的切片会被
//! `crates/atlas-space/src/lib.rs` 的 `slice_declaration_fields_reach_the_reader` 喂回本模块，
//! 任何一侧改名都会在那里失败，而不是等到求值时静默变成「未声明」。
//!
//! 三态照设计执行：空字符串 frame 按 §2.3 / §3.3 视为**未声明**（「Atlas 不猜两个空 frame
//! 是否同系」）；`transforms` 的 `[]` 是「声明了没有变换」，缺键是「没声明」。未声明既不冒充
//! 相等也不冒充不等——交给 `graph.parameter_frame_comparability` /
//! `graph.vector_frame_comparability` 记 `undetermined`。

use atlas_core::{DType, Unit};
use serde_json::{Map, Value};

use crate::contract::ComputationInput;
use crate::slice_bytes::{decode_value_ref, read_from_store};

/// 切片属于哪一族：决定报错时指回哪份契约，以及图级用哪条可比性规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceFamily {
    /// `atlas-space::ParameterSlice`：权重块。
    Parameter,
    /// `atlas-space::VectorSlice`：激活 / 向量。
    Vector,
}

impl SliceFamily {
    /// 契约里的类型名（报错时指回产物契约，不让人猜）。
    pub fn contract(self) -> &'static str {
        match self {
            Self::Parameter => "ParameterSlice（atlas.model_space/1）",
            Self::Vector => "VectorSlice（atlas.model_space/1）",
        }
    }
}

/// 数值载荷在哪里。
#[derive(Debug, Clone)]
pub enum Payload {
    /// 切片自带内联值，已解成一维 `f64`（与声明的 shape / n 核对过）。
    Inline(Vec<f64>),
    /// 声明了地址，但 Atlas 取不回来。两种情形，理由里点名是哪一种：
    ///
    /// - **地址不完整**：`ParameterSlice.store` + `digest` + `dtype` 缺一段。补齐声明即可，
    ///   Atlas 会自己按 `store` + `digest` 取字节、按 `dtype` 解码（见 `read_from_store`）。
    /// - **地址指向容器内部**：`TensorRef.key` 在，说明载荷在 safetensors 等容器里的某个名字
    ///   下。Atlas 读容器 header / index，但不解码容器内的张量 payload——这是**真边界**，
    ///   不是没接线。
    Addressed,
    /// 包里既没有内联值，也没有可取回的数字或地址。
    Absent,
    /// 声明了内联字节，但 Atlas 解不开且**不打算猜**（例如 dtype 不在宽度表里）。
    ///
    /// 载荷在产物里，缺的只是解码能力——这是延迟状态，不是执行失败，理由原样带出。
    Opaque(String),
}

/// 载荷缺口的种类——决定结果是 `missing` 还是 `needs_backend`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gap {
    /// 产物里没有声明任何载荷（既不内联，也没有地址）：这条边不存在。
    Missing,
    /// 载荷在产物里（store / digest / 已声明但 Atlas 不认识的 dtype），
    /// 缺的是取回与解码能力：这是延迟状态，后端补上后可继续。
    NeedsBackend,
}

/// 一个切片操作数的已声明事实。
#[derive(Debug, Clone)]
pub struct SliceOperand {
    /// 它在计算包里的位置（输入 id），用于报错定位。
    pub locator: String,
    /// 切片自己的 id。
    pub slice_id: Option<String>,
    /// 声明形状；未声明为 `None`（空数组按未声明处理，与 serde 默认值同源）。
    pub shape: Option<Vec<u64>>,
    /// 声明 dtype 的原样字符串（开放词表，未知名也保留）。
    pub dtype: Option<String>,
    /// 声明元素数（`VectorSlice` 没有 `n` 字段，只能由 shape 推出）。
    pub n: Option<u64>,
    /// 声明的 frame（空字符串按未声明）。
    pub frame: Option<String>,
    /// 声明的有序变换链；缺键为 `None`，空列表为 `Some(vec![])`。
    pub transforms: Option<Vec<String>>,
    /// 载荷摘要。
    pub digest: Option<String>,
    /// store 根（`ParameterSlice.store` 或 `TensorRef.source`）。
    pub store: Option<String>,
    /// 张量容器内的名字（`TensorRef.key`）。
    pub key: Option<String>,
    /// 载荷单位（来自宿主输入的 `unit`；单位是类型，Atlas 不补默认值）。
    pub unit: Option<Unit>,
    /// 载荷位置。
    pub payload: Payload,
}

impl SliceOperand {
    /// 内联载荷的数字；没有内联载荷返回缺口（调用方据此产出延迟状态）。
    pub(crate) fn values_or_gap(&self, op: &str) -> Result<&[f64], (Gap, String)> {
        match &self.payload {
            Payload::Inline(values) => Ok(values),
            Payload::Absent => Err((Gap::Missing, self.deferred_reason(op))),
            Payload::Addressed => Err((Gap::NeedsBackend, self.deferred_reason(op))),
            Payload::Opaque(reason) => Err((Gap::NeedsBackend, format!("`{op}`：{reason}"))),
        }
    }

    /// 是不是同一个切片的自比较。
    ///
    /// 设计 §3.3：未声明 frame 的切片「只允许同 id 自比较，不允许跨 id 相减」。
    /// 切片自己声明了 `id` 就以它为准（两个输入可以是同一份切片的两个别名），
    /// 否则退到包内的输入 id。
    pub(crate) fn same_reference(&self, other: &Self) -> bool {
        match (self.slice_id.as_deref(), other.slice_id.as_deref()) {
            (Some(left), Some(right)) => left == right,
            _ => self.locator == other.locator,
        }
    }

    /// dtype 的可解释性：认识的名字给出字节宽度，不认识的不猜宽度。
    fn dtype_note(&self) -> String {
        match &self.dtype {
            None => "dtype 未声明（宽度与解码方式都未知）".to_string(),
            Some(name) => match DType::from_name(name).byte_len() {
                Some(width) => format!("dtype=`{name}`（{width} 字节/元素）"),
                None => format!(
                    "dtype=`{name}` 不在 Atlas 认识的宽度表里；不猜元素宽度，\
                     需要后端按声明的量化口径先反量化（dequant）成浮点"
                ),
            },
        }
    }

    /// frame / transforms / shape 的声明状况，写进延迟状态，便于后端对齐口径。
    fn identity_note(&self) -> String {
        format!(
            "frame={}；transforms={}；shape={}",
            self.frame
                .clone()
                .unwrap_or_else(|| "未声明".to_string()),
            match &self.transforms {
                Some(list) if list.is_empty() => "空链（声明为未变换）".to_string(),
                Some(list) => list.join("→"),
                None => "未声明".to_string(),
            },
            self.shape
                .as_ref()
                .map(|shape| join_shape(shape))
                .unwrap_or_else(|| "未声明".to_string()),
        )
    }

    /// 延迟状态的理由：点名缺的是哪一条边，以及补齐方式。
    ///
    /// 这不是失败：节点保留在图上，外部执行器补齐这条边后同一包可以继续（设计 §1.1）。
    pub(crate) fn deferred_reason(&self, op: &str) -> String {
        let slice = match &self.slice_id {
            Some(id) => format!("输入 `{}` 的切片 `{id}`", self.locator),
            None => format!("输入 `{}` 的切片", self.locator),
        };
        match &self.payload {
            Payload::Inline(_) => {
                return format!("`{op}`：{slice} 已有内联载荷，不该走延迟状态（这是 Atlas 的 bug）")
            }
            Payload::Opaque(reason) => format!("`{op}`：{reason}"),
            Payload::Addressed => {
                if let (Some(root), Some(key)) = (self.store.as_deref(), self.key.as_deref()) {
                    // 真边界：Atlas 读容器 header / index，但不解码容器内的张量 payload。
                    return format!(
                        "`{op}` 延后：{slice} 的地址指向容器 `{root}` 内的张量 `{key}`；\
                         Atlas 读容器 header / index，但不解码容器内的张量 payload——\
                         取回字节是后端的边。\
                         补齐方式：后端按 `{key}` 从 `{root}` 取出该张量、按 {} 解码后回喂，\
                         或直接把内联 `value` 写成数字数组 / ValueRef。{identity}",
                        self.dtype_note(),
                        identity = self.identity_note(),
                    );
                }
                // 地址不完整：逐条点名缺哪一段。Atlas 自己能取完整地址（store + digest +
                // dtype），所以这里缺的一定是**声明**没写全，不是能力不够。
                let mut missing = Vec::new();
                if self.store.is_none() {
                    missing.push("store 根（`store`）".to_string());
                }
                if self.digest.is_none() {
                    missing.push("digest".to_string());
                }
                if self.dtype.is_none() {
                    missing.push("dtype（解码需要元素宽度）".to_string());
                }
                if missing.is_empty() {
                    missing.push("取回切片载荷字节".to_string());
                }
                format!(
                    "`{op}` 延后：{slice} 的地址不完整——缺{missing}。\
                     补齐方式：把缺的地址字段写全（Atlas 会自己按 `store` + `digest` 取字节、\
                     按 `dtype` 解码），或直接把内联 `value` 写成数字数组 / ValueRef。{identity}",
                    missing = missing.join("、"),
                    identity = self.identity_note(),
                )
            }
            Payload::Absent => format!(
                "`{op}` 缺数值载荷：{slice} 既没有内联 `value`，也没有 `digest` / `store` \
                 或张量地址——没有可取的边，Atlas 不猜。补齐方式：声明 `value`（数字数组或 \
                 ValueRef），或给出 `digest` + `store` / `tensor` 让外部执行器取数。{identity}",
                identity = self.identity_note(),
            ),
        }
    }
}

/// 一次声明读取的三个落点。
struct Sources<'a> {
    /// `inputs[].meta.slice`：原样嵌入的切片对象。
    slice: Option<&'a Map<String, Value>>,
    /// `inputs[].meta`：宿主输入的自由区（同一组键名平铺）。
    meta: &'a Map<String, Value>,
    /// `inputs[].tensor`：契约里的张量地址。
    tensor: Option<&'a atlas_core::tensor::TensorRef>,
}

impl<'a> Sources<'a> {
    fn of(input: &'a ComputationInput) -> Self {
        Self {
            slice: input.meta.get("slice").and_then(Value::as_object),
            meta: &input.meta,
            tensor: input.tensor.as_ref(),
        }
    }

    /// 逐个落点收集同一个维度的声明（用于「两处都声明就必须一致」的检查）。
    fn texts(&self, key: &str, from_tensor: impl Fn(&atlas_core::tensor::TensorRef) -> String) -> Vec<String> {
        let mut out = Vec::new();
        for value in [read_text(self.slice, key), read_text(Some(self.meta), key)] {
            if let Some(text) = value {
                out.push(text);
            }
        }
        if let Some(tensor) = self.tensor {
            let text = from_tensor(tensor);
            if !text.trim().is_empty() {
                out.push(text);
            }
        }
        out
    }

    fn shapes(&self, key: &str) -> Vec<Vec<u64>> {
        let mut out = Vec::new();
        for shape in [read_shape(self.slice, key), read_shape(Some(self.meta), key)] {
            if let Some(shape) = shape {
                out.push(shape);
            }
        }
        if let Some(shape) = self.tensor.map(|tensor| tensor.shape.clone()).filter(|shape| !shape.is_empty()) {
            out.push(shape);
        }
        out
    }
}

/// 多个落点声明同一维度时必须一致；不一致是误写，不挑一个。
fn agreed(at: &str, facet: &str, values: Vec<String>) -> Result<Option<String>, String> {
    let Some(first) = values.first().cloned() else {
        return Ok(None);
    };
    if let Some(other) = values.iter().find(|value| **value != first) {
        return Err(format!(
            "输入 `{at}` 的 `{facet}` 在两处声明成不同值（`{first}` 与 `{other}`）；\
             同一维度只能有一个答案，请删掉一处或改成一致"
        ));
    }
    Ok(Some(first))
}

fn agreed_shapes(at: &str, facet: &str, values: Vec<Vec<u64>>) -> Result<Option<Vec<u64>>, String> {
    let Some(first) = values.first().cloned() else {
        return Ok(None);
    };
    if let Some(other) = values.iter().find(|shape| **shape != first) {
        return Err(format!(
            "输入 `{at}` 的 `{facet}` 在两处声明成不同形状（{} 与 {}）；不一致时无法判断切片形状",
            join_shape(&first),
            join_shape(other)
        ));
    }
    Ok(Some(first))
}

/// 切片声明是否自己说明了载荷的去向：内联 `value`，或 `digest` / `store` 这类可取回的地址。
///
/// [`crate::validate`] 的输入接地检查用它：一份切片声明就是一条数据边，作者不必把同一个
/// 数组再抄进 `inputs[].value`（设计 §2.2「大切片走 store + digest」的切片根本没有内联值）。
/// 只声明了 `shape` / `dtype` 而没有任何载荷去向的切片**不算**接地——那既没有值也没有可取的边。
pub fn declares_payload(input: &ComputationInput) -> bool {
    let sources = Sources::of(input);
    let slots = [sources.slice, Some(sources.meta)];
    let inline = slots
        .into_iter()
        .flatten()
        .any(|fields| matches!(fields.get("value"), Some(value) if !value.is_null()));
    let addressed = ["digest", "store"].iter().any(|key| {
        slots
            .into_iter()
            .flatten()
            .any(|fields| read_text(Some(fields), key).is_some())
    });
    // `tensor` 引用本身就是寻址声明（契约要求 digest 非空）：指向 atlas-store 的
    // 载荷能被 read_payload 真读（R11 张量通道），指向普通容器的走 needs_backend。
    let tensor_addressed = input
        .tensor
        .as_ref()
        .is_some_and(|tensor| !tensor.digest.trim().is_empty());
    inline || addressed || tensor_addressed
}

/// 非切片算子眼里的切片载荷。
///
/// 切片算子走 [`declare`]：那里要核对 frame / transforms / shape 的落点一致性，因为切片
/// 身份参与可比性。非切片算子（`atlas.length` 之类）只消费数值，所以只看载荷本身。
#[derive(Debug, Clone)]
pub(crate) enum SliceLoad {
    /// 读出来了，已按声明 shape 还原成 JSON 数组。
    Inline(Value),
    /// 取不回来：`missing`（没有任何可取的边）或 `needs_backend`（地址不完整 / 容器边界），
    /// 理由点名缺的是哪一条。
    Deferred(Gap, String),
}

/// 读一条输入的切片声明载荷，供**非切片算子**消费。
///
/// `Ok(None)` = 这条输入没有切片声明（调用方按原来的方式处理）；
/// `Err(_)` = 声明本身写错了（不是「缺」）。
pub(crate) fn payload_of(input: &ComputationInput) -> Result<Option<SliceLoad>, String> {
    if !declares_payload(input) {
        return Ok(None);
    }
    let sources = Sources::of(input);
    let at = input.id.as_str();
    let shape = agreed_shapes(at, "shape", sources.shapes("shape"))?;
    let dtype = agreed(at, "dtype", sources.texts("dtype", |tensor| tensor.dtype.clone()))?;
    let digest = agreed(at, "digest", sources.texts("digest", |tensor| tensor.digest.clone()))?;
    let store = agreed(at, "store", sources.texts("store", |tensor| tensor.source.clone()))?;
    let payload = read_payload(input, None, &sources, shape.as_ref(), &dtype, &digest, &store)?;
    Ok(Some(match payload {
        Payload::Inline(values) => {
            let dims: Vec<usize> = shape
                .unwrap_or_default()
                .iter()
                .map(|dim| *dim as usize)
                .collect();
            match crate::slice::rebuild(&dims, &values) {
                Some(value) => SliceLoad::Inline(value),
                // read_payload 已经核对过元素数，走到这里说明 Atlas 内部不一致。
                None => SliceLoad::Deferred(
                    Gap::Missing,
                    "声明 shape 与载荷元素数不一致（Atlas 的 bug，请报告）".to_string(),
                ),
            }
        }
        Payload::Absent => SliceLoad::Deferred(
            Gap::Missing,
            "切片声明既没有内联 `value`，也没有 `digest` / `store` 地址——没有可取的边，\
             Atlas 不猜"
                .to_string(),
        ),
        Payload::Addressed => {
            // 契约（见 SliceLoad::Deferred 文档）：理由须点名具体地址，后端才知道取哪条。
            // 与切片路径 deferred_reason 一致——非切片算子消费张量引用时同样逐条点名，
            // 不退回泛化措辞（那会丢失 store/key/dtype/frame，后端无法对齐）。
            let key = sources.texts("key", |tensor| tensor.key.clone()).first().cloned();
            let frame = sources.texts("frame", |tensor| tensor.frame.clone()).first().cloned();
            let mut named = Vec::new();
            if let Some(value) = &store {
                named.push(format!("store `{value}`"));
            }
            if let Some(value) = &key {
                named.push(format!("key `{value}`"));
            }
            if let Some(value) = &digest {
                named.push(format!("digest `{value}`"));
            }
            if let Some(value) = &dtype {
                named.push(format!("dtype `{value}`"));
            }
            if let Some(value) = &frame {
                named.push(format!("frame `{value}`"));
            }
            SliceLoad::Deferred(
                Gap::NeedsBackend,
                format!(
                    "切片声明的地址指向容器内张量或地址不完整（{}）；Atlas 读容器 header / index，\
                     但不解码容器内的张量 payload——取回字节是后端的边；补齐 store + digest + dtype 后\
                     Atlas 自己按 `atlas-store` 取",
                    named.join("、")
                ),
            )
        }
        Payload::Opaque(reason) => SliceLoad::Deferred(Gap::NeedsBackend, reason),
    }))
}

/// 把一条输入读成切片声明；`Err` 表示声明本身不合契约（写错了），不是「缺」。
///
/// 公开给 `atlas-space` 的契约漂移锁：那边序列化出来的切片要能被这里读回同样的
/// `frame` / `transforms`，否则字段改名会在校验期失败，而不是在求值时静默降级成「未声明」。
pub fn declare(
    input: &ComputationInput,
    family: SliceFamily,
) -> Result<SliceOperand, String> {
    let at = input.id.as_str();
    let sources = Sources::of(input);

    let frame = agreed(
        at,
        "frame",
        sources.texts("frame", |tensor| tensor.frame.clone()),
    )?;
    let transforms = read_transforms(at, &sources)?;
    let shape = agreed_shapes(at, "shape", sources.shapes("shape"))?;
    let dtype = agreed(at, "dtype", sources.texts("dtype", |tensor| tensor.dtype.clone()))?;
    let digest = agreed(at, "digest", sources.texts("digest", |tensor| tensor.digest.clone()))?;
    let store = agreed(at, "store", sources.texts("store", |tensor| tensor.source.clone()))?;
    let slice_id = agreed(at, "id", sources.texts("id", |tensor| tensor.key.clone()))?;
    let key = input.tensor.as_ref().map(|tensor| tensor.key.clone());

    let declared_count = sources
        .slice
        .and_then(|fields| fields.get("n"))
        .and_then(Value::as_u64)
        .or_else(|| sources.meta.get("n").and_then(Value::as_u64));
    if let (Some(declared), Some(shape)) = (declared_count, shape.as_ref()) {
        let derived: u64 = shape.iter().product();
        if declared != derived {
            return Err(format!(
                "输入 `{at}` 的切片声明 n={declared} 与 shape={}（{derived} 个元素）不一致；\
                 元素数只有一个来源可信，请改对其中之一",
                join_shape(shape)
            ));
        }
    }
    // 契约注释写明 `n` 未提供时可由 shape 推出，所以派生不是发明；没声明 shape 时保持 None。
    let n = match (declared_count, shape.as_ref()) {
        (Some(declared), _) => Some(declared),
        (None, Some(shape)) => Some(shape.iter().product()),
        (None, None) => None,
    };

    let payload =
        read_payload(input, Some(family), &sources, shape.as_ref(), &dtype, &digest, &store)?;
    Ok(SliceOperand {
        locator: input.id.clone(),
        slice_id,
        shape,
        dtype,
        n,
        frame,
        transforms,
        digest,
        store,
        key,
        unit: input.unit.clone(),
        payload,
    })
}

/// `transforms` 的读取：有序列表，落点之间必须一致。
///
/// 落点只有切片声明的两处（`meta.slice` / 平铺的 `meta`）：`transforms` 是
/// `ParameterSlice` / `VectorSlice` 的契约字段，而张量地址（`TensorRef`）没有这个字段，
/// 所以它的自由 `meta` 不是身份声明的落点（见模块头）。
fn read_transforms(at: &str, sources: &Sources<'_>) -> Result<Option<Vec<String>>, String> {
    let mut declared = Vec::new();
    for list in [
        read_list(sources.slice, "transforms"),
        read_list(Some(sources.meta), "transforms"),
    ] {
        if let Some(list) = list {
            declared.push(list);
        }
    }
    let Some(first) = declared.first().cloned() else {
        return Ok(None);
    };
    if let Some(other) = declared.iter().find(|list| **list != first) {
        return Err(format!(
            "输入 `{at}` 的 `transforms` 在两处声明成不同链（{} 与 {}）；\
             变换顺序是切片身份的一部分，不能挑一个",
            render_chain(&first),
            render_chain(other)
        ));
    }
    Ok(Some(first))
}

/// 载荷：内联数字 / ValueRef 字节 / 只有地址 / 什么都没有。
fn read_payload(
    input: &ComputationInput,
    family: Option<SliceFamily>,
    sources: &Sources<'_>,
    shape: Option<&Vec<u64>>,
    dtype: &Option<String>,
    digest: &Option<String>,
    store: &Option<String>,
) -> Result<Payload, String> {
    let at = input.id.as_str();
    let addressed_or_absent = || -> Result<Payload, String> {
        if sources.tensor.is_none() && digest.is_none() && store.is_none() {
            return Ok(Payload::Absent);
        }
        // `store` + `digest` + `dtype` 齐、且没有容器内名字（`key`）⇒ 这是内容寻址的
        // blob 地址，Atlas 自己取（接线，不是新能力）。
        // 有张量地址（`TensorRef`，带容器内名字）默认说明载荷在某个**容器内部**
        // （safetensors 等）：Atlas 不解析容器，那才是真正的边界，不在这里假装能读。
        // 例外由**声明**决定，不靠嗅探：`tensor.meta.store_layout = true` 声明
        // `source` 就是 atlas-store 根、载荷按 digest 直接寻址（R11 张量通道——
        // capture 落进 store 的载荷从这里回来）。
        let tensor_store_layout = sources
            .tensor
            .and_then(|tensor| tensor.meta.get("store_layout"))
            .is_some_and(|flag| flag == &Value::Bool(true));
        if sources.tensor.is_none() || tensor_store_layout {
            if let (Some(root), Some(digest_hex), Some(dtype_name)) =
                    (store.as_deref(), digest.as_deref(), dtype.as_deref()) {
                if let Some(payload) = read_from_store(at, root, digest_hex, dtype_name, shape)? {
                    return Ok(payload);
                }
            }
        }
        Ok(Payload::Addressed)
    };
    // 1) 切片对象自己声明的 `value`（`ParameterSlice.value` / `VectorSlice.value`）。
    if let Some(declared) = sources
        .slice
        .and_then(|fields| fields.get("value"))
        .or_else(|| sources.meta.get("value"))
    {
        return match declared {
            Value::Null => addressed_or_absent(),
            Value::Object(object) if object.contains_key("data_base64") => {
                decode_value_ref(at, object, shape, dtype)
            }
            other => inline_numbers(at, other, shape),
        };
    }
    // 2) 宿主输入的内联值：`atlas.slice_*` 系列包一直用这个槽位，形状与单位都在这里核对。
    match &input.value {
        Some(Value::Object(_)) => Err(format!(
            "输入 `{at}` 的 value 是对象；切片字段声明请写在 `meta.slice` / `meta` 或 \
             `tensor` 里（`inputs[].value` 按契约只能是数字或同构数字数组；切片契约是 {}）",
            match family {
                Some(family) => family.contract(),
                None => "ParameterSlice 或 VectorSlice（atlas.model_space/1）",
            }
        )),
        Some(value) => inline_numbers(at, value, shape),
        // 3) 没有内联值：有地址就是「待取回」，什么都没有才是「缺」。
        None => addressed_or_absent(),
    }
}

/// 内联数字数组（沿用 `atlas.slice_*` 的既有约定：矩形数字数组）。
fn inline_numbers(at: &str, value: &Value, shape: Option<&Vec<u64>>) -> Result<Payload, String> {
    let (values, _inferred) = crate::slice::flatten(value).ok_or_else(|| {
        format!("输入 `{at}` 的切片载荷不是数字或矩形数字数组；锯齿数组没有确定的范数与点积语义")
    })?;
    check_declared_count(at, shape, values.len())?;
    Ok(Payload::Inline(values))
}

/// 声明形状与载荷元素数必须一致：不一致是误写，不静默截断也不补齐。
fn check_declared_count(at: &str, shape: Option<&Vec<u64>>, count: usize) -> Result<(), String> {
    let Some(shape) = shape else {
        return Ok(());
    };
    let expected: u64 = shape.iter().product();
    if expected as usize != count {
        return Err(format!(
            "输入 `{at}` 的切片声明 shape={}（{expected} 个元素），内联载荷却有 {count} 个；\
             声明与载荷不一致",
            join_shape(shape)
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 读取小工具：区分「没声明」与「声明成空」，缺键不折叠成默认值。
// ---------------------------------------------------------------------------

pub(crate) fn join_shape(shape: &[u64]) -> String {
    shape
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join("×")
}

fn render_chain(chain: &[String]) -> String {
    if chain.is_empty() {
        return "空链（声明为未变换）".to_string();
    }
    chain.join("→")
}

/// 原样读出字符串声明；空串与 null 都是「没声明」，非字符串原样保留（开放词表不猜名字）。
fn as_text(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) if text.trim().is_empty() => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

fn read_text(fields: Option<&Map<String, Value>>, key: &str) -> Option<String> {
    fields?.get(key).and_then(as_text)
}

fn read_list(fields: Option<&Map<String, Value>>, key: &str) -> Option<Vec<String>> {
    let items = fields?.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match as_text(item) {
            Some(text) => out.push(text),
            // 列表里的 null / 空串是误写：既不能当成一个变换名，也不能谎称「已声明」。
            None => return None,
        }
    }
    Some(out)
}

fn read_shape(fields: Option<&Map<String, Value>>, key: &str) -> Option<Vec<u64>> {
    let dims = fields?.get(key)?.as_array()?;
    if dims.is_empty() {
        return None;
    }
    let shape = dims
        .iter()
        .map(|dim| dim.as_u64())
        .collect::<Option<Vec<u64>>>()?;
    shape.iter().all(|dim| *dim > 0).then_some(shape)
}

/// `VectorSlice` 没有 `store` / `n` 字段；契约差异在这里唯一生效的地方是说给报错信息听的，
/// 所以读取本身对两族一致（声明就是声明）。
const _: fn() = || {
    // 编译期确认两族都存在，避免以后加族时这里静默漏掉。
    let _ = [SliceFamily::Parameter.contract(), SliceFamily::Vector.contract()];
};
