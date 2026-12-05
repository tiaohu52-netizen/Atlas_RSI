# Atlas 计算 Rust 化迁移矩阵

目标不是把 Python 替换掉，而是把**确定性数学内核**放到 Rust，把**发现、协议、编排、调试和扩展**留在 Python。

## 现状盘点

| Python 计算路径 | 规模/信号 | 现有 Rust 对应 |
|---|---:|---|
| `atlas_runtime/compute_providers/builtin.py` | 约 360 行；SHA-256、JSON Pointer、精确有理 DAG、mpmath debug 后端 | `atlas-open-compute`、`sha2`、`num-rational`、`rug/MPFR` |
| `atlas_runtime/specimens/oracle.py` | 325 行；精确多项式传播、Möbius、最小测量语言 | `atlas-formula` 已有 `BigRational`；Lean 已有 Möbius/Oracle 定理 |
| `atlas_runtime/specimens/bridge.py` | 175 行；参数化桥接、精确仿射训练证书 | `atlas-formula`、Lean `Atlas.Specimen.Bridge/Training` |
| `atlas_runtime/specimens/polynomial_operators.py` | 662 行；多项式环、理想、梯度、算子 | `atlas-formula` 的 AST/单位/检查内核 |
| `atlas_runtime/specimens/continuous/exact_graph.py` | 1804 行；hash-consed DAG、双数 shadow、连续捕获 | `atlas-compute` DAG；Lean `Atlas.Continuous.Dag` |
| `atlas_runtime/specimens/continuous/affine.py` | 224 行；仿射包络 | Lean `Atlas.Continuous.Affine` 已有乘法包络定理 |
| `atlas_runtime/linear_equivalence.py` | 精确有理线性表示与可达空间证书 | `atlas-compute`、Lean `Atlas.Linear.Equivalence` |
| `atlas_runtime/weights.py` / `weights_families.py` | 权重编辑、家族匹配、缓存 | `atlas-weights`、Lean `Atlas.Weights.Edit/Norm` |

## 职责分工与实现约束

### Rust 负责
- 精确有理数解析、约分、四则运算和稳定序列化；
- DAG 唯一性、引用、无环、拓扑序、逐节点收据；
- SHA-256、UTF-8 字节长度、行数、Unicode 字符数；
- RFC 6901 JSON Pointer 解析和查找；
- MPFR 定向舍入区间算术与 `exp` / `sqrt` / `erf` 包络；
- 可独立审计的纯函数 API 和 CLI JSON 协议。

### Python 负责
- entry-point 发现、provider manifest、版本解析和 capability routing；
- Worker / MCP / 组件目录协议适配；
- provenance、evidence level、authority 和失败状态映射；
- 可编辑的 debug backend、交互式复现和实验脚本；
- torch/transformers/onnx 等重型或动态后端；
- 新 provider 的快速原型，验证后再下沉内核。

### 明确禁止
- Rust 直接依赖 Python 对象或 torch hook；
- 两端手写第二份 schema；JSON 线格式由 Rust 类型和 Python dataclass 共同锁定；
- 用浮点近似替代精确有理数；
- 把测试通过当作数学证明。

## 第一批原生协议

新增 `atlas-open-compute` crate，并提供：

```text
atlas open-compute invoke <request.json> [--out <result.json>]
atlas open-compute invoke --stream
```

请求/结果与 Python `ComputeRequest` / `ComputeResult` 完全同形：

```json
{"id":"r1","capability":"dag.execute","inputs":{"nodes":[],"outputs":[]},"params":{},"provenance":{}}
```

```json
{"request_id":"r1","provider_id":"atlas.structural.dag","capability":"dag.execute","status":"ready","value":{},"evidence_level":"P0","provenance":{"backend":"rust"},"issues":[]}
```

Python 默认调用原生后端；设置 `ATLAS_OPEN_COMPUTE_BACKEND=python` 时显式进入可编辑调试后端。请求也可用 `params.backend` 临时选择 `python` 或 `native`。两种后端都经过同一 provider contract；原生二进制缺失或协议不匹配时返回 `needs_backend`，绝不静默回退。

第一批已落地：

- `crates/atlas-open-compute`：精确有理 DAG、SHA-256/artifact、RFC 6901、MPFR 定向舍入区间；
- `crates/atlas-cli/src/open_compute.rs`：文件、stdin、NDJSON stream 原生协议；
- `atlas_runtime/compute_providers/native.py`：Python 子进程桥与请求身份/结果合同校验；
- `formal/Atlas/OpenCompute/Structural.lean` 与 `Interval.lean`：精确 DAG 语义、区间加减、仿射乘积包络和显式 primitive 假设。

## 证明与测试退役

| 数学对象 | 证明来源 | 可退役的测试 |
|---|---|---|
| 精确有理 DAG 求值 | Lean `Atlas.OpenCompute.Structural` | Python 逐算子期望值、拓扑序细节 |
| 区间加减乘除包络 | Lean `Atlas.OpenCompute.Interval` | Python mpmath 数值样例 |
| `exp` / `sqrt` / `erf` 包络 | Lean 显式 primitive-enclosure 假设 + MPFR 正确舍入 | Python 浮点近似断言 |
| Möbius 反转 | 已有 `Atlas.Specimen.evalCoeff_mobius` | `test_panopticon.py` 的重复小型证明 |
| 仿射梯度训练 | 已有 `Atlas.Specimen.gradientStep_affine` | bridge 中重复闭式例 |

已退役：

- `test_panopticon.py::test_mobius_inverts_subset_sum_exactly`：纯 Möbius 反转数值证明由 `Atlas.Specimen.evalCoeff_mobius` 承担；
- `test_specimen_bridge.py::test_exact_symbolic_gradient_training_on_bridged_specimen`：重复闭式梯度例由 `Atlas.Specimen.gradientStep_affine` 承担，运行时证书合同仍由 `test_training_certificate_is_exact_affine` 保留。
