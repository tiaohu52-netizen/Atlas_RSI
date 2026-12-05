pub(crate) mod adapter;
pub(crate) mod native_adapter;
pub(crate) mod worker_adapter;

#[cfg(feature = "core_components")]
pub(crate) mod core_errors;
pub mod core_components;
#[cfg(feature = "core_components")]
pub(crate) mod research_components;
#[cfg(feature = "envelope_components")]
pub mod envelope_components;
#[cfg(feature = "session_components")]
pub mod session_components;
// 手算 loop 通道：可推进、可重开、可独立复算的手算义务闭环。
#[cfg(feature = "handcalc_components")]
pub mod handcalc_components;
// Web 组件（W7）：面板声明与诚实校验的唯一来源（只声明与校验，不渲染、不产生读数）。
#[cfg(feature = "web_components")]
pub mod web_components;
#[cfg(feature = "ledger_components")]
pub mod ledger_components;
#[cfg(feature = "prescribe_components")]
pub mod prescribe_components;
#[cfg(feature = "structure_components")]
pub mod structure_components;
#[cfg(feature = "normalize_components")]
pub mod normalize_components;
#[cfg(feature = "weights_components")]
pub mod weights_components;
#[cfg(feature = "weights_components")]
pub(crate) mod model_components;
#[cfg(feature = "aux_components")]
pub mod aux_components;
// J 系列研究裁决接入（J2–J8）：quantization / prune / tokenizer / scaling /
// merge / param_budget / representation，各自拥有自己的 non_authorities。
#[cfg(feature = "jseries_components")]
pub mod jseries_components;
// K 系列研究裁决接入（K9）：解析谱参照与观测谱偏离判定，纯算术、不加载模型。
// K 系列研究裁决接入（K52）：静态分析与抽象解释（唯一新增组件）。
#[cfg(feature = "analysis_components")]
pub mod analysis_components;
#[cfg(feature = "spectral_components")]
pub mod spectral_components;
// K 系列研究裁决接入（K0）：浮点语义与归约可重现性，纯算术、不加载模型。
#[cfg(feature = "numeric_components")]
pub mod numeric_components;
// K 系列研究裁决接入（K2）：低秩近似与扰动理论最优性界，纯算术、不加载模型。
#[cfg(feature = "lowrank_components")]
pub mod lowrank_components;
// K 系列研究裁决接入（K4）：归一化与残差流动力学，纯算术、不加载模型。
#[cfg(feature = "normdyn_components")]
pub mod normdyn_components;
// K 系列研究裁决接入（K8）：学习理论界的可算化，纯算术、不加载模型、不执行算法。
#[cfg(feature = "learning_components")]
pub mod learning_components;
// K 系列研究裁决接入（K7）：优化器离散动力系统分析，纯算术、不加载模型、不执行训练。
#[cfg(feature = "optimizer_components")]
pub mod optimizer_components;
// K 系列研究裁决接入（K3）：注意力与位置编码闭式机理，纯算术、不加载模型、不执行前向。
#[cfg(feature = "attention_components")]
pub mod attention_components;
// K 系列研究裁决接入（K5）：算子代价与 I/O 下界，纯算术、不选择执行后端。
#[cfg(feature = "cost_components")]
pub mod cost_components;
// K 系列研究裁决接入（K6）：实现等价性与差分/变形测试算术，纯算术、不执行两条路径。
#[cfg(feature = "equivalence_components")]
pub mod equivalence_components;
// 问题编译器：开放问题 → 引用已注册 operation 的计划 → 部分答案 / needs_backend。
#[cfg(feature = "inquiry_components")]
pub mod inquiry_components;
// 能力协商：具体问题 × 声明的访问面 ⇒ 能答到哪一步（缺边逐条点名）。
#[cfg(feature = "capability_components")]
pub mod capability_components;
// 误差预算：沿推导 DAG 组合不确定度（未声明相关性不假设独立）。
#[cfg(feature = "uncertainty_components")]
pub mod uncertainty_components;
// 身份与见证解析：同名不证明同一，短摘要不升级为完整权重身份。
#[cfg(feature = "provenance_components")]
pub mod provenance_components;
// X 系列研究裁决接入（X1）：因果干预 / 机制测量，纯算术、不加载模型、不执行前向。
#[cfg(feature = "causal_effect_components")]
pub mod causal_effect_components;
// X 系列研究裁决接入（X2）：上下文学习与任务向量，纯算术、不加载模型、不执行前向。
#[cfg(feature = "context_task_components")]
pub mod context_task_components;
// X 系列研究裁决接入（X3）：模型自身预测分布的不确定度 / 校准，纯算术、不生成采样。
#[cfg(feature = "predictive_uncertainty_components")]
pub mod predictive_uncertainty_components;
// X 系列研究裁决接入（X4）：已测训练轨迹的只读动力学反映，纯算术、不训练、不加载模型。
#[cfg(feature = "training_dynamics_components")]
pub mod training_dynamics_components;
#[cfg(feature = "train_components")]
pub mod train_components;
// X 系列研究裁决接入（X5）：知识定位与影响函数，纯算术、不训练、不加载模型。
#[cfg(feature = "attribution_components")]
pub mod attribution_components;
// X 系列研究裁决接入（X7）：安全 / 对齐内态测量，纯算术、不加载模型、只测不判。
#[cfg(feature = "alignment_state_components")]
pub mod alignment_state_components;
// X 系列研究裁决接入（X8）：中间层预测解码（logit lens / tuned lens / 收敛），纯算术。
#[cfg(feature = "layerwise_prediction_components")]
pub mod layerwise_prediction_components;
// X 系列研究裁决接入（X9）：稀疏特征字典的编码 / 健康度 / 特征效应 / planted 匹配。
#[cfg(feature = "sparse_features_components")]
pub mod sparse_features_components;
// X 系列研究裁决接入（X10）：输入 / token 归因（saliency / IG / occlusion / Shapley），纯算术。
#[cfg(feature = "input_attribution_components")]
pub mod input_attribution_components;
// K 系列研究裁决接入（K38）：AD 舍入误差算术，纯算术、不读 payload。
#[cfg(feature = "aderr_components")]
pub mod aderr_components;
// K 系列研究裁决接入（K39）：Krylov 谱收敛界，纯算术、不读 payload。
#[cfg(feature = "krylov_components")]
pub mod krylov_components;
// K 系列研究裁决接入（K40）：FFT/WHT/NTT 精确计数，纯算术、不读 payload。
#[cfg(feature = "fftcount_components")]
pub mod fftcount_components;
// K 系列研究裁决接入（K41）：JL 维数与随机 SVD 样本量，纯算术、不读 payload。
#[cfg(feature = "sketch_components")]
pub mod sketch_components;
// M 系列研究裁决接入（M6）：多轴偏序的前沿 / 反链 / Dilworth 宽度，纯算术。
#[cfg(feature = "order_components")]
pub mod order_components;
// M 系列研究裁决接入（M16）：图拉普拉斯谱 / Fiedler / Cheeger，纯算术。
#[cfg(feature = "spectrum_components")]
pub mod spectrum_components;
// M 系列研究裁决接入（M13）：AGM 信念修正 / tier-leximax / 最大一致子集，纯算术。
#[cfg(feature = "revision_components")]
pub mod revision_components;
// M 系列研究裁决接入（M4）：DPI / Blackwell / Fano，纯算术。
#[cfg(feature = "sufficiency_components")]
pub mod sufficiency_components;
// M 系列研究裁决接入（M19）：通用哈希 / 集中不等式 / Yao 极小极大，纯算术。
#[cfg(feature = "errorbudget_components")]
pub mod errorbudget_components;
// langplane 研究裁决接入（LP1）：黑盒行为契约语言（canonical JSON kind），纯算术。
#[cfg(feature = "behavior_contract_components")]
pub mod behavior_contract_components;
// langplane 研究裁决接入（LP3）：访问面 / 能力类型演算（L0–L5），纯算术。
#[cfg(feature = "access_level_components")]
pub mod access_level_components;
// RSI 基座（P1）：命题组件 define/attack/transfer/crystallize/reference，纯算术、不替用户批准规律。
#[cfg(feature = "proposition_components")]
pub mod proposition_components;
// RSI 基座（P4）：裁判自校准 calibrate_judge，纯算术、只聚合已收集的裁判判定。
#[cfg(feature = "foundry_components")]
pub mod foundry_components;

// 残差组合交互测量（P2）：多模块沿深度/管线组合的非加性残差读数。
#[cfg(feature = "composition_components")]
pub mod composition_components;

// 投机解码测量（G3）：接受率剖面 / 草稿分歧 / 窗口截断影响。
#[cfg(feature = "specdecode_components")]
pub mod specdecode_components;
