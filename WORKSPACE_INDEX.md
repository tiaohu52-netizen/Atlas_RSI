# Atlas 项目总索引

首次运行见 [README](README.md)。研究目标见[项目说明](ATLAS.md)。请求与结果格式见[协议](PROTOCOL.md)。概念、术语与复核链见[可解释性手册](docs/INTERPRETABILITY.md)；人和 agent 都从这本手册入门。

## 怎么用这份索引

- 操作、公式、Worker、CLI 与 schema 的实时清单：`atlas agent coverage --json`；单步解释与路径：`atlas capability explain` / `atlas capability route`。计数随源码演进，以实时查询为准，文档不手抄。
- 每类研究需要什么输入、能得到什么结论、有哪些实现：[核心科研能力](docs/RESEARCH_CAPABILITIES.md)。
- 随仓库提交的原始样例在 `fixtures/`；本机实验产物（`work/`）不随仓库提交。
- 构建前环境检查：`python -B scripts/preflight.py`；最终验证：`python -B scripts/build_atlas.py --cold --test --test-profile core`。

## 文档地图

| 想回答的问题 | 能力说明 | 操作与用例 |
| --- | --- | --- |
| 仅凭权重索引能读出哪些结构？某个 token 经过一层时发生了什么？ | [模型结构分析与运行时观测](docs/RESEARCH_CAPABILITIES.md#模型结构分析与运行时观测) | [权重结构发现](docs/WEIGHT_DISCOVERY.md) · [桌面观测](docs/AGENT_ENVIRONMENT.md#观察模型) |
| 训练后，任务成功率和已掌握的旧能力各变了多少？ | [语料、任务与训练评估](docs/RESEARCH_CAPABILITIES.md#语料任务与训练评估) | [理想模型、理想轨迹与检查点审计](docs/TRAINING_REFERENCE.md) |
| 一次干预影响哪个头？两种干预的效果可以相加吗？ | [干预实验与机制分析](docs/RESEARCH_CAPABILITIES.md#干预实验与机制分析) | [注意力、路由和检索实验](docs/SPECIMEN_LAB.md#研究者能改变什么) |
| 指定秩能保留多少信息？两个模型的哪些位置适合尝试连接？ | [数学分析与模型间的耦合求解](docs/RESEARCH_CAPABILITIES.md#数学分析与模型间的耦合求解) | [谱分析用例](fixtures/cooperation/spectrum.json) |
| 一项探针能否测出已知机制？换用测量策略后能否经受反例？ | [测量方法的验证与改进](docs/RESEARCH_CAPABILITIES.md#测量方法的验证与改进) | [标本实验与结果判读](docs/SPECIMEN_LAB.md#怎样读结果) |

### 手册分组

- **研究入口与调度**：[核心科研能力](docs/RESEARCH_CAPABILITIES.md) · [目标驱动调度](docs/RESEARCH_GOAL_DISPATCH.md) · [能力目录](docs/CAPABILITY_INVENTORY.md) · [共享前向研究](docs/SHARED_FORWARD_RESEARCH.md) · [执行缓存](docs/FORWARD_CACHE.md) · [Worker 数据流](docs/WORKER_DATAFLOW.md)
- **干预与机制**：[标本实验室](docs/SPECIMEN_LAB.md) · [注意力与可识别性](docs/ATTENTION_IDENTIFIABILITY.md) · [整段续文与目标分布](docs/EDIT_LOCALITY.md) · [事件概率](docs/CONTINUATION_EVENTS.md)
- **模型替身与等价**：[功能与精度分层](docs/FICTIONAL_MODEL_STRATA.md) · [精确模型等价](docs/EXACT_MODEL_EQUIVALENCE.md) · [连续精确等价](docs/EXACT_CONTINUOUS_EQUIVALENCE.md) · [论文复现与能力沉淀](docs/PAPER_REPRODUCTION.md)
- **模型版本、驻留与编辑**：[任务环境](docs/AGENT_ENVIRONMENT.md) · [协同编辑](docs/COOPERATIVE_EDITING.md) · [驻留状态控制](docs/LIVE_STATE_CONTROLLER.md) · [状态控制器](docs/STATE_CONTROLLER.md) · [循环权重编辑](docs/LOOP_WEIGHT_EDITING.md) · [权重发现](docs/WEIGHT_DISCOVERY.md) · [训练参照](docs/TRAINING_REFERENCE.md) · [缓存精度研究](docs/CACHE_PRECISION_RESEARCH.md)
- **使用与审查**：[可解释性手册](docs/INTERPRETABILITY.md) · [协议](PROTOCOL.md) · [PR 审查与后端适配](docs/PR_REVIEW.md)

研究共用[计算规划与结果复算](docs/RESEARCH_CAPABILITIES.md#研究计算的组合与复算)。父模型、子模型和模型内部编程的含义见[权重编辑中的模型版本与会话](docs/RESEARCH_CAPABILITIES.md#权重编辑中的模型版本与会话)。具体操作可查[从已保存模型版本派生编辑](docs/AGENT_ENVIRONMENT.md#编辑原生模型)、[在生成途中编辑权重](docs/AGENT_ENVIRONMENT.md#在生成途中编辑权重)或[按样本约束试算与采用编辑](docs/COOPERATIVE_EDITING.md)。

## 源码和数据

| 路径 | 内容 |
| --- | --- |
| `crates/atlas-cli/` | 命令行、原生研究 Agent（含目标编译 `agent compile`、DAG/条件/有界循环调度与生命周期钩子 `agent/hooks.rs`）、MCP、驻留模型宿主与动态事件记录 |
| `crates/atlas-desktop/` | Windows 原生观测窗、时间线、层响应热图和逐帧检查器 |
| `crates/atlas-assembly/` | 操作目录、调用和组合 |
| `crates/atlas-core/`、`crates/atlas-assembly-contract/`、`crates/atlas-registry/` | 公共类型、协议与注册表 |
| `crates/atlas-formula/`、`crates/atlas-nla-core/`、`crates/atlas-compute/` | 公式、数值实现和计算图 |
| `crates/atlas-weights/`、`crates/atlas-selfmeasure/`、`crates/atlas-composition/` | 权重索引与版本、观测声明与计划、干预读数的组合 |
| `crates/atlas-foundry/` | 构造模型的规格与真值、回收报告、可识别性、轴指纹、校准与逐量替代性证书 |
| `crates/atlas-check/`、`discipline/` | 产物复算、源码检查及当前验收条目 |
| `crates/atlas-recursion/`、`crates/atlas-prescribe/` | 改进实验、跨轮状态和训练参照 |
| `python/`、`atlas_runtime/` | 模型后端、统一 `HookBus`（[atlas_runtime/hooks.py](atlas_runtime/hooks.py)）、一等虚构替身适配器（`SpecimenAdapter`）、探针与 Worker 操作；发行时收进 `runtime/` |
| `scripts/build_atlas.py`、`scripts/package_atlas.py` | `--cold` / `--test-profile {fast,core,full}` 构建测试编排、`.atlas-bin/` 保护发布及独立发行打包 |
| `scripts/preflight.py`、`integrations/` | 构建前环境预检；MCP 配置、研究/叙述技能与安装脚本 |
| `external/executors/`、`external/producers/` | 由调用方执行的训练、测量和样例构造 |
| `fixtures/`、`schemas/`、`integration/tests/` | 小型样例、契约和集成测试；`fixtures/quickstart/` 是无模型首跑的证据与叙述卡 |
| `work/` | 本地模型快照、任务和实验产物（不随仓库提交） |

## 本机配置

- `ATLAS_ROOT` 指向源码，通常在仓库根目录运行即可。`ATLAS_WORK` 指向本地产物目录，
 任务保存在该目录的 `agent/` 下。外部算力或容器环境如有需要可自行设置环境变量。
- `ATLAS_PYTHON` 指定 Worker 使用的 Python。发行模式优先使用相邻的 `runtime/python-home`，
 源码模式优先使用所选工作区的 `.venv`，缺少对应解释器时使用系统 Python。
 `ATLAS_WORKER` 可显式指定 Worker。模型、分词器和硬件按请求或环境提供。
 `ATLAS_STORE` 可指定内容寻址库，供任务与单次调用共享。
- `atlas workspace` 在 Windows 打开原生观测窗。用 `--headless` 可单独启动模型宿主。`atlas agent live`、任务中的 `live` 步骤和
 MCP 的 `atlas_live` 可接手同一驻留实例。已有发行可以设置 `ATLAS_WORK` 选择数据盘，或用 `--root` 接手同一任务根。[独立发行目录与运行时配置](docs/AGENT_ENVIRONMENT.md#独立发行目录)
- `ATLAS_MATH_METHODS` 选择公式方法包，`ATLAS_COMPOSITIONS` 选择已批准的组合目录。
 复算时使用产生该报告的方法包。
- Rust 依赖以 [Cargo.toml](Cargo.toml) 和 [Cargo.lock](Cargo.lock) 为准。
 `CARGO_TARGET_DIR` 可指定本机的编译目录。

`atlas component catalog`、`atlas schema --list`、`atlas check --list-rules --json`、`atlas capability doctor --json` 与 `atlas rsi debts`
分别用于查询操作、数据类型、检查规则与自检账本。`scripts/component_matrix.py` 可以把能力输出排成一张表。

## 研究与维护

- 运行任务、通过 MCP 接手任务及定位独立发行环境，见[桌面与研究 Agent 手册](docs/AGENT_ENVIRONMENT.md)。请求和回执的字段见[协议](PROTOCOL.md)。
- 修改源码或文档前参阅[工作区约定](AGENTS.md)。验收脚本读取[当前验收条目](discipline/acceptance_debt_active.json)，并以[原始基线](acceptance_debt_baseline.json)为参照。
