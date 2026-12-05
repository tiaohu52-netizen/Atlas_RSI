# Atlas 四轴形式化专论（幂 / 线性 / 非线性 / 结构性）

> 本文件由 `atlas-formal/scripts/render_axis_monograph.py` 从 `claims_catalog.json` 生成，不得手改。
> 数据来源：`axis_definitions`、`claim_evidence`、`ledger`、`map`、`universe_declaration`

## 0. 摘要

四轴体系共收录主张 **446** 条：已验证 **446**。

| 轴 | 合计 | 已验证 |
| --- | --- | --- |
| 幂 | 5 | 5 |
| 线性 | 8 | 8 |
| 非线性 | 1 | 1 |
| 结构性 | 432 | 432 |

## 1. 四轴的可核定义

### 1.1 幂（`idempotence`）

**定义**：存在闭包算子 T 与作用域 D，使得对一切 x ∈ D 有 T(T(x)) = T(x)；重复作用不再改变科学状态。

**为什么这样定义**：幂等是 Atlas 最底层的可执行不变量：RSI 轮次推进、证据聚合、提案权威都要求『再跑一次得到同一结果』。它可以被逐点等式判定，因此允许 P0 证据档。

**判定函数**（由 `scripts/axis_classifier.py` 执行，谓词表来自 `axis_definitions.json`）：

~~~json
{
  "rule": "all_of",
  "conditions": [
    {
      "field": "kind",
      "predicate": "kind_is",
      "value": "idempotent_law"
    },
    {
      "field": "operator",
      "predicate": "non_empty"
    },
    {
      "field": "law",
      "predicate": "non_empty"
    },
    {
      "field": "law",
      "predicate": "is_equality"
    },
    {
      "field": "domain",
      "predicate": "non_empty"
    }
  ]
}
~~~

- 可接受的验证方式：extraction、differential、certificate
- 可接受的证据档：P0、P1、P2

### 1.2 线性（`linearity`）

**定义**：存在线性表示 T 与不变量关系 R，使得对一切可达状态对，R 保持动作且读出相等；等价性由可达空间的证书给出。

**为什么这样定义**：线性在 Atlas 里表现为『有限字上的行为等价可由不变量关系证明』。它要求一个可指名的关系与一个可达证书，而不是浮点上的线性回归。

**判定函数**（由 `scripts/axis_classifier.py` 执行，谓词表来自 `axis_definitions.json`）：

~~~json
{
  "rule": "all_of",
  "conditions": [
    {
      "field": "kind",
      "predicate": "kind_is",
      "value": "linear_law"
    },
    {
      "field": "operator",
      "predicate": "non_empty"
    },
    {
      "field": "law",
      "predicate": "non_empty"
    },
    {
      "field": "law",
      "predicate": "is_relation"
    },
    {
      "field": "domain",
      "predicate": "non_empty"
    }
  ]
}
~~~

- 可接受的验证方式：differential、certificate、extraction
- 可接受的证据档：P0、P1、P2

### 1.3 非线性（`nonlinearity`）

**定义**：存在非线性算子 T 与非线性见证（非线性对），使得 T 在封套/区间语义下仍然给出可判定的语义（精确有理 DAG 或有向取整区间）。

**为什么这样定义**：非线性本身不可判定，但『非线性算子在给定语义下仍然良定义』可以判定：要么精确有理 DAG（分母为零即失败），要么有向取整区间封套。见证要求给出具体的非线性反例对，避免用『看起来非线性』代替证明。

**判定函数**（由 `scripts/axis_classifier.py` 执行，谓词表来自 `axis_definitions.json`）：

~~~json
{
  "rule": "all_of",
  "conditions": [
    {
      "field": "kind",
      "predicate": "kind_is",
      "value": "nonlinear_law"
    },
    {
      "field": "operator",
      "predicate": "non_empty"
    },
    {
      "field": "law",
      "predicate": "non_empty"
    },
    {
      "field": "law",
      "predicate": "is_relation"
    },
    {
      "field": "domain",
      "predicate": "non_empty"
    },
    {
      "field": "nonlinearity_witness",
      "predicate": "non_empty"
    }
  ]
}
~~~

- 可接受的验证方式：certificate、differential、extraction
- 可接受的证据档：P0、P1、P2

### 1.4 结构性（`structural`）

**定义**：存在被构造对象的不变式 I（良构性、唯一性、序关系或闭合性），使得 I 在声明的操作下保持。

**为什么这样定义**：结构性主张的对象不是函数值而是结构本身：注册表唯一性、组合步骤的前向引用禁令、扩展依赖的拓扑序。不变式一旦能被投影成一个可判定的有限检查，就可以在 P0/P2 档验证。

**判定函数**（由 `scripts/axis_classifier.py` 执行，谓词表来自 `axis_definitions.json`）：

~~~json
{
  "rule": "all_of",
  "conditions": [
    {
      "field": "kind",
      "predicate": "kind_is",
      "value": "structural_invariant"
    },
    {
      "field": "invariant",
      "predicate": "non_empty"
    },
    {
      "field": "domain",
      "predicate": "non_empty"
    }
  ]
}
~~~

- 可接受的验证方式：certificate、differential、extraction、formula
- 可接受的证据档：P0、P1、P2

### 1.5 谓词表（判定函数的原子）

每条轴的成员判定由下列原子谓词构成，全部由 `scripts/axis_classifier.py` 执行：

- `absent`：字段必须缺省。
- `is_equality`：定律必须陈述两侧的逐点等式（幂等是逐点等式，所以幂等轴用此谓词）。
- `is_relation`：定律必须陈述两侧之间的关系：等号（=）、蕴含（⇒）、等价（≡）、互为（↔）或包含（⊇）；旁条件（非等式）不算定律本身的关系。
- `kind_is`：形态 kind 必须等于该轴声明的 kind。
- `non_empty`：字段必须是非空字符串。

## 2. 证据档

| 档 | 含义 | 可判定 | 说明 |
| --- | --- | --- | --- |
| P0 | 精确有理代数 | 是 | 全部量在 ℚ 上精确计算，命题可由 Lean 内核 decide 判定。 |
| P1 | 连续 DAG 仿射认证 | 是 | ℝ 上的仿射/区间封套；证书本身是有理系数，端点由受信原语（MPFR 有向取整）提供。 |
| P2 | 有限结构穷举 | 是 | 命题在有限域或有限结构上可穷举；判定覆盖全部情形而非抽样。 |
| P3 | 浮点数值 | 否 | 以浮点比较给出数值证据；结论带容差，不能声称精确相等。 |
| P4 | 统计抽样 | 否 | 统计/抽样证据；只能支持比较性结论，不能支持等价性主张。 |

## 3. 复合规则

- 规则：`min_rank`
- 陈述：一条主张若同时属于多个轴，其证据档取各轴所需证据档的下界：rank 取最大者（P0 最强，P4 最弱）。
- 依据：复合不会抬高证据强度。幂等 + 结构性的复合主张，必须同时拿出幂等与结构性的证据，因此只能取两者中较弱的那一档。

## 4. 主张目录

| 主张 | 轴 | 证据档 | 方式 | 状态 | 核验命令 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `Atlas.Core.recomputeVerdict_accepted_iff` | 幂 | P0 | extraction | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key extraction` | Lean 内核 decide 全部 8 种情形并逐情形核 accepted 判据；Rust 桥接文件与内核表逐字节一致（漂移探测器会红）。 |
| `Atlas.Core.gateOutput_authority` | 结构性 | P2 | extraction | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key extraction` | 运行时 proposal.rs 的权威常量被 Lean 词表解析成 .proposal，且 .executed 被判定在 gate 边界之外（gateOutput_authority 随之成立）。 |
| `Atlas.Capability.closureFuel_least` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | 运行时 capability_closure 的输出被投影成 Lean 的 Operation/Finset 模型；内核判定输入覆盖、闭包性与燃料闭包含于目标集合（closureFuel_least 在该证书上实例化）。 |
| `Atlas.Specimen.evalCoeff_mobius` | 线性 | P0 | differential | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key differential` | Lean 内核从系数重算多线性角点值，与 atlas_runtime/specimens/oracle.py::initial_table 产出的表逐格一致。 |
| `Atlas.OpenCompute.ProviderRegistry.resolve_resolved_unique` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | 运行时 ProviderRegistry.resolve 的候选集与判定被逐例决定：resolved 恰一候选、missing 零候选且全部可用、ambiguous 至少两候选；resolve_resolved_unique 在 resolved 例上实例化。 |
| `Atlas.OpenCompute.ComputeResult.Valid.ready_has_value` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key compute_result` | Rust 侧 ComputeResult 的 JSON 投影被 Lean 内核 decide：Valid 成立，且就绪情形的『存在值』由映射定理 ComputeResult.Valid.ready_has_value 直接给出。 |
| `Atlas.OpenCompute.Structural.Expr.eval_div_of_ne_zero` | 非线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key dag` | Rust 侧 dag::execute 产出的每节点精确有理值与 Lean 内核独立求值逐节点一致；除零情形两侧都判为失败（fail-closed）。 |
| `Atlas.OpenCompute.Structural.Dag.WellFormed.no_forward_reference` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key dag` | Rust 的 dag::execute 产出拓扑序；Lean 内核 decide 该序下的 Dag.WellFormed 与无前向引用结论，未知节点情形被拒绝且模型侧判为非良构。 |
| `Atlas.Fiction.Role.roleOfText_eq` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核逐条 decide 注册表角色 token 的解析与回写。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Tier.ofText_eq` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核逐条 decide 注册表精度 token 的解析与回写。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Stratum.stratumOfKind_roundtrip` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核逐条 decide 类别→分层映射与分层覆盖。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Stratum.toleranceConsistent_iff` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核逐条 decide 维度容差纪律。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Placebo.injectionSite_eq` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核 decide 运行时种植位点与形式化常量逐字相等。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Placebo.plantWellFormed_iff` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核 decide 运行时种植的类别、位点与权重。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Placebo.inject_zero` | 幂 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | f64 读数按 IEEE-754 的精确值展开成有理数，Lean 内核在 ℚ 上逐例 decide 死通路的真值差恰为零。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Placebo.pairedEffect_eq_zero` | 幂 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核在 ℚ 上 decide 配对效应恰为零（不是小于容差）。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Capture.WitnessTask.sameTensor_iff` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核逐对 decide 见证任务对的轴、类别、任务种类、张量内容、任务 id 与角色。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Capture.WitnessPair.deadPath_iff` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核在 ℚ 上 decide 见证对的真值差恰为零。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Fiction.Epistemic.epistemicLevel_p0` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核 decide 运行时比较用的 sealed 阈值、P0 条件与五个分支的分类结果。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `Atlas.Recursion.ClaimObligation.substrateFormulaSealedExact` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 criterion（scope in_grammar 上的 sealed_exact 等式）。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.substrateSpectralTruthOrdering` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 chain 与 metric 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.substrateMedianMeanTolerance` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 close_holds 读数。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.substrateDenseCarrierDegradation` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的比值子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.substrateZeroingSites` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的两个子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.virtualModelV3MeasuredEffect` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的四个子句（含状态 token 的等式）。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.virtualModelV3AxisProbe` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 abs_probe_effect 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.virtualModelV3DeclaredTolerance` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 declared_tolerance 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.cooperativeEditGainAndRetention` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的四个子句（含选中 id 的等式）。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.discoveryWilsonLow` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 wilson_low 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.judgeYoudenJ` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 youden_j 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.judgeTrueAcceptRate` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 true_accept_rate 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.judgeFalseAcceptRate` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 false_accept_rate 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.topologyTrainFiniteDifference` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的 relative_error 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Recursion.ClaimObligation.dynamicFeedbackPredictedGain` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核决定证书自带的两个 predicted_gain_nats 子句。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key gate |
| `Atlas.Specimen.Obligation.f3PlaceboStructuralZero` | 幂 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核按义务自带的 comparison 口径重判该义务的 3 条读数（receipt_admissibility 与 exact_rational），并判定三态折叠与台账记录的 status 一致。 |
| `Atlas.Specimen.Obligation.g44ExactZeroCount` | 幂 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 5 条读数（declared_kind、declared_tolerance 与 exact_rational），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.g41ResolutionBounded` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 7 条读数（declared_kind、declared_resolution、sign 与 bit_exact_float），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.g65ResolutionBounded` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 7 条读数（declared_kind、declared_resolution、sign 与 bit_exact_float），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.positionTranslationOffsetMovesEditEffect` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 8 条读数（closed_form_equality、exact_zero 与 sign），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.quantizedReadoutSignSymmetricLogitError` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 4 条读数（bit_exact_float、exact_zero 与 sign），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.moeRoutingBalance` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 5 条读数（declared_criterion、sign 与 bit_exact_float），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.dpoMarginGain` | 线性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 3 条读数（exact_zero 与 sign，其中一条以同一义务的对照读数为阈值），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.zipfHeadConcentration` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 4 条读数（declared_criterion、bit_exact_float、declared_resolution 与 sign），并判定三态折叠。 |
| `Atlas.Specimen.Obligation.g31DoubleDescentShape` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` | Lean 内核重判该义务的 6 条读数（sign 与 exact_rational，其中两条以同一义务的读数为阈值），并判定三态折叠与台账记录一致。 |
| `formula:norm_pre_norm_variance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:norm_snr_pre` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:norm_snr_post` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:norm_scale_deviation_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:norm_relative_increment` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:norm_final_snr` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:actsparsity_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:actsparsity_dead_neurons` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ad_reverse_flops_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ad_full_jacobian_forward` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ad_full_jacobian_reverse` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ad_checkpoint_memory` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ad_tape_io_words` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ad_tape_io_bytes` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:allocator_fragmentation` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:amortized_aggregate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:analysis_fixpoint_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:appcount_sample_size` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:approxratio_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:approxratio_integrality_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cacheio_matmul` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cacheio_scan` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:causal_adjustment_terms` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:circuit_size` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:distill_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:distill_temperature_scaling` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:format_lr_states` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:game_matrix_size` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:gnn_wl_rounds` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:init_xavier_variance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:jacspec_deviation` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:labelnoise_risk` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lipschitz_product` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mi_miller_madow` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:modelcheck_ctl` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:netflow_duality_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ode_dahlquist_barrier` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ode_stiffness_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ode_explicit_step_limit` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:onlinesoftmax_roundoff` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:optlegit_dependence_length` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:parallel_work_span` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:parallel_amdahl` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:parallel_communication` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:parallel_speedup` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:pde_cfl` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:pde_amplification_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:posenc_independent_frequencies` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:progver_wp_depth` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:qtrain_bias` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:qtrain_propagation` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:race_detection_complexity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:repro_dependency_closure` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:rewrite_critical_pairs` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:rff_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:rlsample_complexity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ssa_phi_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ssa_dominance_complexity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ssm_state_dim` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:stationary_nonconvex` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:stationary_convex` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:streaming_heavy_hitter_space` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:streaming_competitive_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:typesys_derivation` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:verified_backward_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:bayes_contraction` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:bisim_refinement` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:depthsep_advantage` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:difftest_samples` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:dp_basic_composition` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:dp_advanced_composition` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fem_cea` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fem_interpolation_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fem_stiffness_condition` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fmm_direct_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fmm_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fmm_barnes_hut_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fmm_truncation_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fmm_speedup_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:inv_tikhonov_bias` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:inv_tikhonov_bias_sq` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:inv_tikhonov_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:iter_conv_stationary_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:iter_conv_sor_optimal_omega` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:iter_conv_cg_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:iter_conv_cg_error_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lll_approximation_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lll_orthogonality_defect` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lp_klee_minty` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lp_interior_point` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lp_duality_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matconc_bernstein` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matconc_hoeffding` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matconc_bernstein_exponent` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matconc_hoeffding_exponent` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matfun_exp_norm_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matfun_condition_number` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mg_two_grid_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mg_v_cycle_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mg_w_cycle_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mc_spectral_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mc_cheeger_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mc_conductance_lower` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ntk_convergence` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nystrom_baseline_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nystrom_leverage_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nystrom_rff_failure` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nystrom_leverage_term` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:online_hedge_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:online_ftrl_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:oracle_nonsmooth` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:oracle_smooth` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:quad_gauss_exactness` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:quad_spectral_error_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:randnla_hmt_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:randnla_jl_failure` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:randnla_power_iteration_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sparseatt_patterns` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_scaling_power_term` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_double_descent_underparam_risk` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_double_descent_overparam_risk` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_eos_critical_curvature` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_rdp_gaussian_divergence` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_ridge_mode_variance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_sae_welch_coherence_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_gd_contraction_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:paper_dpo_bradley_terry_prob` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:symexec_paths` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:synth_search_space` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_logit_variance_scaled` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_logit_variance_unscaled` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_saturation_threshold` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_entropy_lower_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_linear_attention_rank_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_linear_attention_duality_sqrt` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_gqa_kv_cache_bytes` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_gqa_mha_cache_bytes` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_gqa_compression_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_p_max_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_cycles_period` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:arch_linear_attention_state_dim` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mixture_paired_regret` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:attention_context_error_envelope` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:attention_score_oscillation_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:covshrink_lw_intensity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:covshrink_mp_edge` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:eig_condition_number` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:eig_bauers_fike_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:eig_departure_from_normality` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sde_em_strong_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sde_em_weak_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sde_milstein_strong_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sde_em_ms_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lipschitz_extension_lower` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lipschitz_extension_upper` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:add` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sub` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:affine` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:tensor_cp_rank_upper_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:csbound_coherence` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:equiv_forward_divergence` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:equiv_forward_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:equiv_coverage` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_gamma_3_2_log3` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_local_massart_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_khintchine_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_mcdiarmid_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_talagrand_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_local_global_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_subroot_fixed_point` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_dudley_entropy_integral_l2_ball` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_fast_rate_exponent` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_gamma` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_gamma_index` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_forward_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_flops_lu` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_flops_cholesky` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_flops_qr` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_flops_normal_equations` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_bound_lu_gepp` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_bound_lu_gepp_row_diag_dominant` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_bound_cholesky` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_bound_householder_qr_ls` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nla_bound_normal_equations_ls` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:numeric_gamma` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:numeric_depth_serial` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:numeric_sum_abs_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:numeric_sum_condition` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:numeric_bad_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:numeric_measured_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:central_directional_slope` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:richardson_centered_slope` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:prior_code_length` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:prequential_expert_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:kl_shift_dual_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:regret_leading` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:rwalk_spectral_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:rwalk_relaxation_time` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:tensorid_cp_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_gd_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_gd_optimal_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_gd_optimal_eta` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_gd_eta_window_lo` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_gd_eta_window_hi` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_hb_critical_lower` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_hb_critical_upper` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_hb_critical_ceiling` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_hb_optimal_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_hb_optimal_beta` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_adam_effective_gain` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_adam_noise_ball` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_sgd_stationary_rms` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_hb_optimal_eta` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:opt_adam_stability_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:attn` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:attn_distance_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:attn_entropy_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:attn_mass_within` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ckpt_k_star` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ckpt_memory` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ckpt_memory_recursive` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ckpt_recompute_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:coordinate_energy_effective_count` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cos_matrix` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cost_arithmetic_intensity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cost_attainable_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cost_machine_balance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cost_matmul_bytes` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:cost_matmul_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:csrec_l0_uniqueness_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:csrec_rip_l1_threshold` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:effective_rank` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:entropy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:entropy_rows_in_base` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:estimator_max` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:estimator_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:estimator_median` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:estimator_min` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:estimator_sum` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fft_dealiasing_modes` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fft_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:fft_spectral_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:flag_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:gram` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:head_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:hit_flags` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:io_blocked_matmul_q` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:io_gap_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:io_hk_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:io_naive_matmul_q` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:kl` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:l2_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_fano_lower_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_generalization_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_kl_gaussian` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_le_cam_lower_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_massart_rademacher_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_nfl_average_error` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_norm_rademacher_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_pac_bayes_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_stability_beta` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_stability_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_vc_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:learn_vc_dimension_upper_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:length_geo_mean_stretch_ntk` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:length_geo_mean_stretch_pi` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:length_half_mass_asymptotic` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:length_null_entropy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:length_null_mass` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:length_tv_null` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lowrank_rank_interval_hi` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lowrank_rank_interval_lo` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lowrank_subspace_bound` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:lowrank_tail_spectral` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mask` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mask_row` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:masked_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:masked_nll_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:matrix_entropy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mean_abs` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mean_over_axes` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mixprec_convergence_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mixprec_fixed_point` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mixprec_iteration_count` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mixprec_required_precision` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mm_classical_flops` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mm_speedup_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mm_strassen_error_factor` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mm_strassen_exponent` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:mm_strassen_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_aux_uniform_reference` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_capacity_per_expert` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_dead_experts` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_dead_fraction` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_drop_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_drop_rate_total` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_dropped_assignments` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_effective_experts` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_entropy_nats` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_entropy_norm` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_load_cv` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_load_cv_clamped` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_load_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_max_load_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_max_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_min_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_min_zero_drop_capacity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_null_cv` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_null_dead_expectation` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:moe_null_drop_expectation` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:morris_mu_star` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:morris_sigma` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nats_to_bits` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nll` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:nll_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:output_entropy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:pce_truncation_residual` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:pce_variance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:population_std` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:population_variance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:principal_energy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:qmc_koksma_hlawka` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:qmc_mc_rate` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:qmc_rate_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:qmc_sobol_discrepancy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:query_binary_search` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_event_conditional` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_event_nll` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_line_logits` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_logit_velocity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_rank_one` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_span_residual` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_target_score` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:readout_target_slope` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:rms` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:root_mean_of_sum_sq` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:row_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:scalar_sqrt` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:scaled_abs` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:scaled_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:scaled_value` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:segment_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:segment_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_affordance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_align` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_col_norm` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_cos` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_diff` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_distance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_dot` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_norm` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_norm_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_proj` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_residual` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_row_norm` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_sparsity` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_stack_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:slice_stack_variance` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sobol_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:softmax_entropy` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:softmax_entropy_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:softmax_entropy_rows` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sorted_spectrum` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sparsefill_elimination_height` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sparsefill_grid_fill_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sparsefill_grid_flops_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:sparsefill_grid_naive_flops_order` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:specimen_retention_utility` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_bbp_limit` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_gap` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_mp_density` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_mp_moment1` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_mp_moment2` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_mp_support_a` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_mp_support_b` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_participation_ratio` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectral_rank_atom` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:spectrum` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:square` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:top1_hit` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:top2_spectral_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_effect_size` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_mean_direction` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_mean_direction_matrix` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_nll_delta` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_nll_relative_delta` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_paired_sample_size` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_positions` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_sd_pair_from_sd_chapter` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_seconds_per_window` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_share` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_throughput` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_variance_from_centered_ss` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:train_weighted_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `formula:weighted_observation_mean` | 结构性 | P0 | formula | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` | 证书由 atlas formula cert 生成并在 Lean 内核以 decide/native_decide 复核；张量行以 inferT/devalT 判等。无 sorry。 |
| `curated:docs/FICTIONAL_MODEL_STRATA.md:104` | 结构性 | P2 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核按注入定律 decide 零权重注入的配对效应恰为零且低于任意正容差。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `curated:docs/ATTENTION_IDENTIFIABILITY.md:9` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核证明三族交换子空间的 finrank 精确等于 4、2、1。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `curated:docs/EXACT_MODEL_EQUIVALENCE.md:25` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核在可达空间不变量上证明双向判定。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |
| `curated:atlas_runtime/tests/test_attention_coordinates.py:19` | 结构性 | P0 | certificate | 已验证 | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` | Lean 内核经 rotParam 线性等价的 finrank 传递证明维数恰为 2。核验命令：$ATLAS_PYTHON scripts/formal_verify.py --key certificate |

## 5. 明确的排除（反例）

- **纯经验观察（没有可指名的算子与定律）**：无法归入任何轴；只能作为 P4 统计证据，且永不计入任何轴的已验证计数。
- **只说『重复调用不报错』（幂 轴）**：没有等式定律，无法判定幂等。
- **『收敛到不动点』（幂 轴）**：不动点是渐近性质，不是逐点等式，属于 P4 统计证据。
- **『在训练集上 R² 很高』（线性 轴）**：回归拟合优度是统计证据，不是等价性证据。
- **把 MPFR 有向取整当作可判定原语（非线性 轴）**：有向取整的正确性是受信原语假设，依赖它得到的封套结论只能是参考约束，不能升格为已验证。
- **『设计上是分层的』（结构性 轴）**：没有可判定的良构性谓词，只是叙述。

## 6. 可复跑的核验命令

| 方式 | 命令 |
| --- | --- |
| certificate | `$ATLAS_PYTHON scripts/formal_verify.py --key certificate` |
| compute_result | `$ATLAS_PYTHON scripts/formal_verify.py --key compute_result` |
| dag | `$ATLAS_PYTHON scripts/formal_verify.py --key dag` |
| differential | `$ATLAS_PYTHON scripts/formal_verify.py --key differential` |
| extraction | `$ATLAS_PYTHON scripts/formal_verify.py --key extraction` |
| formula | `$ATLAS_PYTHON scripts/formal_verify.py --key formula` |
| gate | `$ATLAS_PYTHON scripts/formal_verify.py --key gate` |

