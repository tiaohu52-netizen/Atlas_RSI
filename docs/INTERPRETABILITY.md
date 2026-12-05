# Atlas 可解释性手册（Interpretability Manual）

让人和 agent 回答三个问题：**Atlas 正在做什么**（可见性 visibility）；**这个结论怎样被任何人严格复核**（可审计性 auditability）；**怎样把 Atlas 当一个整体来用**（可操作的整体性 operability）。

术语一律采用权威英文与全国科学技术名词审定委员会公布的规范中文，不自造体例。代码标识符保持不变，本手册给出对照。新增公开概念时先查本手册与 termonline.cn，确需新概念则把中英对照补进第 2 节，不在别处新造。

---

## 1. Atlas 在科学版图上的位置

Atlas 是一台**模型测量与干预实验台**（model-observation and intervention laboratory），同时是一套**研究自动化运行时**（research-automation runtime）。它站在五个既有学科的交点上，每个学科都为它提供现成的词汇与判据：

| 学科 | Atlas 从这里拿什么 | 权威英文 |
| --- | --- | --- |
| 计量学 metrology | 测量、溯源性、不确定度、校准、有证标准物质 | measurement, traceability, uncertainty, calibration, certified reference material |
| 统计学习 statistical learning | 代理模型、泛化、留出、过拟合 | surrogate model, generalization, holdout, overfitting |
| 因果推断 causal inference | 干预、反事实、混杂、交互 | intervention, counterfactual, confounding, interaction |
| 机制可解释性 mechanistic interpretability | 电路、探针、激活修补、logit 透镜 | circuit, probe, activation patching, logit lens |
| 形式化方法 formal methods | 证书、可靠性、不变量、确定性重放 | certificate, soundness, invariant, deterministic replay |

它不是「可解释 AI」那套事后显著性分析。它是一台**测量仪器**：每个读数自带被测量、条件、参照与不确定度；每个裁定要么有参照，要么写 `undetermined`。它也不仅是一台仪器——驻留会话、递归自我改进与桌面观测使它同时是研究者的延长认知结构：观测（instrumentation 插桩）、记忆（content-addressed store 内容寻址存储）、推理（planner 规划器）、自我校准（F3 标准物质）、自我改进（recursive self-improvement 递归自我改进）。可解释性就是这条认知结构的**意识通路**：研究者随时能问「你现在在测什么、跟谁比的、差多少、哪里会出反例」，并得到可重放的答案。

---

## 2. 权威术语总表

每条格式：**权威英文 — 规范中文**（Atlas 内部名）。定义只写它是什么。

### 2.1 测量与计量 metrology

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| measurement | 测量 | `selfmeasure`、worker 读数 | 用仪器对被测量赋值的过程 |
| measurand | 被测量 | 请求里的目标 schema | 拟测量的量 |
| indication | 示值 | 读数 `value` | 仪器给出的值 |
| raw measurement | 原始测量 | L1 | 算子触及真实对象得到、不可由已有值纯算术得到的读数 |
| derived quantity | 导出量 | L2 | 输入全是已有值、可离线复算的量 |
| composite verdict | 复合裁定 | L3 | 跨测量、跨模型组合后带参照的裁定 |
| measurement uncertainty | 测量不确定度 | P1 区间宽度、`uncertainty` | 表征被测量值分散性的区间，不是误差 |
| metrological traceability | 计量溯源性 | provenance 溯源链 | 读数通过不间断的对照链与参照相联 |
| calibration | 校准 | `foundry.substitute`、F3 | 用已知真值检查仪器 |
| certified reference material | 有证标准物质 | F3 校准标准器 | 构造时锁死真值（含安慰剂维度）的对象 |
| standard instrument | 标准器 | F3 | 校准其他仪器的器具 |
| verification | 验证 | `atlas check` | 是否按声明的方式做 |
| validation | 确认 | 留出对照、部署复查 | 是否做了对的事 |
| repeatability | 重复性 | 同条件重跑 | 同一条件下多次示值的一致性 |
| reproducibility | 再现性 | 跨进程/跨机重放 | 换条件复现同一结论 |
| error | 误差 | `absolute_error` | 示值减真值 |
| accuracy / trueness / precision | 准确度 / 正确度 / 精密度 | — | 三者不同：准、真、密 |

### 2.2 模型替身（文档中的「虚构模型」）

家族名：**model stand-in**（模型替身）——一等模型对象，按功能分三型。代码与旧文档的「虚构模型」「虚构模型 F1/F2/F3」「specimen」都指向这里。

| 型 | 权威英文 | 规范中文 | 定义 |
| --- | --- | --- | --- |
| F1 | surrogate model | 代理模型 | 在声明的测量语言上与原模型等价，作为廉价研究对象 |
| F2 | transparent specimen / white-box model | 白箱标本 / 白箱模型 | 为理解对象本身而构造，几何、动力学、机制全部可读 |
| F3 | certified reference standard | 有证标准物质 / 校准标准器 | 构造时锁死已知真值（含安慰剂维度），用于检验测量仪器 |

精度认证等级 certification hierarchy（旧名「P0–P4」）：

| 级 | 权威英文 | 规范中文 | 用法 |
| --- | --- | --- | --- |
| P0 | exact rational arithmetic | 精确有理算术 | 定理级，直接进证据链 |
| P1 | certified interval / affine arithmetic | 认证区间 / 仿射算术 | 定理级，宽度即不确定度 |
| P2 | structural reachability | 结构可达性 | 对全部权重空间同时成立 |
| P3 | floating-point numerical | 浮点数值 | 只能提议（propose），不能定罪（convict） |
| P4 | statistical sampling | 统计抽样 | 仅作验证与预测对照，不是证书 |

虚拟维度 lazy taxonomy（旧名 V1/V2/V3）：

| 级 | 权威英文 | 规范中文 | 定义 |
| --- | --- | --- | --- |
| V1 | structural zero | 结构零 | 图可达性不含该变量，精确导数逐位为零 |
| V2 | weight-zero pathway | 权重零通路 | 布线在、权重为零；须逐实例判定 |
| V3 | sub-resolution effect | 低于分辨率的效应 | 近似，须显式容差，不是虚拟维度 |

### 2.3 证据、验证与可复核性

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| provenance | 溯源 | `provenance.py`、digest | W3C PROV 意义上实体—活动—代理的来源记录 |
| artifact | 制品 | `atlas.artifact_ref/1` | 内容寻址（SHA-256）+ 运行标识的产物 |
| receipt | 回执 | `PlanReceipt` | 一次执行的计划、结果与条件 |
| deterministic replay | 确定性重放 | `atlas check`、`reuse_shared_forward` | 同输入逐位复现同输出 |
| audit trail | 审计轨迹 | `audit_trail` | 决策点按序留痕 |
| witness | 见证 | `witness`、路径摘要 | 支撑结论的最小可查对象 |
| certificate | 证书 | `atlas-operator-certificate-v1` | 可独立验证的机器检查证明 |
| soundness | 可靠性 | `graph_sound` 等规则 | 不会把假结论判为真 |
| completeness | 完备性 | 闭包/枚举 | 该覆盖的都覆盖 |
| invariant | 不变量 | ATLAS.md 第 4 节 | 系统始终成立的性质 |
| fail-closed | 失败关闭 | 三态不折叠 | 缺失/未定/需后端不折叠成 0 或 false |
| three-valued logic | 三值逻辑 | `missing` / `needs_backend` / `undetermined` | 克莱尼强三值：不知道就写不知道 |
| counterexample | 反例 | `counterexample.reading` | 推翻一个全称声明的具体对象 |
| pre-registration | 预注册 | forecast `awaiting_observation` | 观察前锁定预测与判据 |
| proof-carrying artifact | 证明携带制品 | 带证书的制品 | 制品自带可独立验证的证明（Necula & Lee） |

### 2.4 因果推断与实验设计

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| intervention | 干预 | `react(A)`、`model.edit` | Pearl do-算子：设定变量取值而非观察 |
| counterfactual | 反事实 | 编辑前后配对 | 「若当时改这个权重，下一 token 会怎样」 |
| causal effect | 因果效应 | 干预差 | 干预前后读数之差，须有对照 |
| confounding | 混杂 | 跨检查点朴素比较 | 未控变量造成的伪效应 |
| interaction effect | 交互效应 | `composition.interaction` | `y(AB) − y(A) − y(B) + y(基线)` |
| ablation | 消融 | 权重置零、通道删除 | 移除组件看剩余功能 |
| activation patching | 激活修补 | 缓存/权重配对交换 | 把一处的激活或权重换到另一处 |
| probe | 探针 | `selfmeasure`、线性探针 | 读内部状态的测量头 |
| circuit | 电路 | 注意力坐标、头组合 | 完成一个行为的子图 |
| mechanism | 机制 | 注意力坐标、输出头 | 产生现象的内部计算结构 |
| factorial experiment | 因子实验 | 因子引擎（多因素 RSI） | 同时操纵多个因素的实验设计 |
| control / treatment | 对照 / 处理 | 保护样本 / 候选编辑 | 实验设计的两组 |
| double-blind | 双盲 | 共进化盲划分 | 评估者不知道分组 |
| placebo | 安慰剂 | F3 安慰剂维度 | 无效对照，正确读数是恰好为零 |
| null-effect band | 零效应带 | `prescribe.null_band` | 零假设下读数的容许带 |
| null hypothesis | 原假设 | 零效应 | 「无效应」的统计陈述 |
| effect size | 效应量 | 损失下降 nat | 效应的量，不只报 p 值 |
| holdout set | 留出集 | sealed / 独立审计题 | 不参与拟合的评估集 |
| randomization | 随机化 | seed、划分 | 随机分配以平衡未测因素 |
| crucial experiment | 判决性实验 | 挑战载体出的可证伪题 | 能在竞争假说间做判决的实验 |

### 2.5 计算机代数与形式化方法

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| computer algebra system | 计算机代数系统 | 公式编译器、`specimen_operator` | 对符号表达式做精确代数运算 |
| exact arithmetic | 精确算术 | P0 有理数 | 无舍入的数域运算 |
| quotient ring | 商环 | `continuous_language.py` | 多项式环对理想（理想）的商 |
| Gröbner basis | Gröbner 基 | Gröbner | 多项式理想的标准化生成元（Buchberger） |
| normal form | 正规形 | 正规形语言 | 商环元素的唯一代表形 |
| elimination | 消元 | Rabinowitsch、`interactions.py` | 从合取中消去变量 |
| term rewriting | 项重写 | 正规形重写 | 用重写规则把项化到正规形 |
| affine arithmetic | 仿射算术 | `affine.py` | 区间算术的仿射改进，跟踪线性相关 |
| interval arithmetic | 区间算术 | `evaluate_iv` | 用区间封闭每一步的舍入与不确定度 |
| directed acyclic graph | 有向无环图 | `exact_graph.py` | 哈希共享的直线程捕获图 |
| hash consing | 哈希共享 | hash-consed DAG | 相同子图共享同一地址 |
| domain decomposition | 区域分解 | `regional_operators.py` | 把连续空间拆成可认证的小区域 |
| identifiability | 可辨识性 | `ATTENTION_IDENTIFIABILITY` | 参数能否由观测唯一决定 |
| minimal measurement language | 最小测量语言 | `minimal_language.py` | 足以表达该问题的最小变量集 |
| model checking | 模型检验 | 有限状态事件 | 对有限状态模型穷举验证性质 |
| invariant | 不变量 | 单位相等、层级不回退 | 每次操作后仍成立的性质 |

### 2.6 机制可解释性 mechanistic interpretability

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| logit lens | logit 透镜 | `layerwise_prediction.logit_lens` | 把中间层投影到词表看预测演化 |
| tuned lens | 调校透镜 | `tuned_lens` | 带仿射校准的透镜 |
| feature | 特征 | 方向、通道 | 网络内部表示的方向或单元 |
| superposition | 叠加 | — | 多特征挤在多于特征数的神经元里 |
| polysemanticity | 多义性 | — | 一个单元响应多个不相关概念 |
| readout | 读出 | 注意力坐标 | 从内部表示到行为输出的映射 |
| weight carrier | 权重载体 | 参数载体 | 承载某机制的具体参数块 |
| cross-material transfer | 跨材料迁移 | — | 同一机制在不同语料上是否复现 |

### 2.7 系统与运行时

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| capability catalog | 能力目录 | `atlas component catalog` | 全部可调用操作的单一事实来源 |
| planner | 规划器 | `capability.cooperate`、`route` | 按端口与类型找计算路径 |
| worker | 工作进程 | `atlas worker` | Python 侧操作执行器 |
| resident session | 常驻会话 | `atlas agent live` | 跨调用手温和编辑的驻留模型进程 |
| observatory | 观测台 | `atlas workspace` / desktop | 人看模型运行的窗口 |
| instrumentation | 插桩 | `selfmeasure` | 给模型运行装测量点 |
| task runtime | 任务运行时 | `atlas.agent_task_request/1` | 声明式步骤流水线 |
| Model Context Protocol | 模型上下文协议（MCP） | `atlas agent serve` | agent 接入的标准协议 |
| content-addressable storage | 内容寻址存储 | `ATLAS_STORE` | 按 SHA-256 存取，同内容同地址 |
| immutable parent | 不可变父版本 | `model.*` 版本链 | 编辑不改父字节，产出子版本 |
| design by contract | 契约式设计 | 每个操作的输入输出 schema | 前置条件、后置条件、不变量 |
| dashboard | 仪表盘 | 桌面主视图 | 关键读数的集中可视呈现 |

### 2.8 递归自我改进 recursive self-improvement

| 权威英文 | 规范中文 | Atlas 内部名 | 定义 |
| --- | --- | --- | --- |
| recursive self-improvement | 递归自我改进 | RSI、`rsi.*`、`closed_loop` | 系统提出、检验并采纳对自身研究能力的改进 |
| falsifiability | 可证伪性 | 挑战载体 | 波普尔判据：结论必须可能被反例推翻 |
| adoption | 采纳 | `adoption` | 改进通过独立审计后写入父态 |
| technical-debt register | 技术债登记簿 | debts_open | 未消除三态的工单集合 |
| burndown rate | 燃尽率 | burn_rate | 已消除 / 总数 |
| guardrail | 护栏 | 保护样本上限 | 采纳时不得越过的约束 |
| equal-compute control | 等算力对照 | `adoption_effects` | 改进与否的比较须冻结算力 |
| curriculum | 课程 | `rsi.curriculum` | 由易到难的任务序列 |
| sealed holdout | 封存留出 | sealed 划分 | 最后一道未参与任何选择的评估 |

### 2.9 自造体例换算表

旧文档、提交说明与口头讨论中的自造说法，一律换算如下。代码标识符不改。

| 自造体例 | 权威英文 | 规范中文 |
| --- | --- | --- |
| 虚构模型 | model stand-in（F1/F2/F3 分别为 surrogate / transparent specimen / certified reference standard） | 模型替身（代理模型 / 白箱标本 / 有证标准物质） |
| 精度合同 P0–P4 | certification hierarchy | 认证等级 |
| 证据层级 L0–L3 | evidence hierarchy | 证据层级 |
| 因子引擎 | factorial experiment engine | 因子实验引擎 |
| 挑战载体 | crucial-experiment carrier | 判决性实验载体 |
| 上下文探针 | context probe | 背景探针 |
| 债务台账 / debts_open | technical-debt register | 技术债登记簿 |
| 燃烧率 | burndown rate | 燃尽率 |
| 理想模型 / 理想轨迹 | reference model / reference trajectory | 参照模型 / 参照轨迹 |
| 驻留会话 | resident session | 常驻会话 |
| 权重程序 | weight-edit program | 权重编辑程序 |
| 标本实验室 | specimen laboratory | 标本实验室（specimen 为实验科学通用词，保留） |
| panopticon dossier | panopticon dossier | 全景敞视卷宗 |
| 闭环 | closed loop | 闭环 |
| 回执 | receipt | 回执 |
| 预言机 | oracle | 预言机 |
| 零效应带 | null-effect band | 零效应带 |
| 效度 | validity | 效度 |

---

## 3. 可见性：Atlas 正在做什么

### 3.1 人在环的观测面

| 想「看见」什么 | 去哪里 |
| --- | --- |
| 模型生成、层响应、编辑位置 | `atlas workspace` 观测台：时间线逐 token、层响应热图、逐帧检查器；回看不触发前向 |
| 常驻会话此刻的状态 | `atlas agent live status` / `list` |
| 一次编辑写了哪些权重 | 桌面检查器读当时权重修订号 |
| 整机健康 | `atlas capability doctor` |
| 运行时与后端 | `atlas agent environment --json` |

### 3.2 Agent 在环的观测面

| 想「看见」什么 | 去哪里 |
| --- | --- |
| 全部可调用操作 | `atlas agent coverage --json` / MCP `atlas_catalog` |
| 某个操作的输入输出与邻居 | `atlas capability explain <op> --json` |
| 从 A 到 B 有哪些路 | `atlas capability route --from <schema> --to <schema> --json` |
| 有哪些检查规则 | `atlas check --list-rules --json` |
| 接入 agent | `atlas agent serve`（MCP：`atlas_catalog`、`atlas_task`、`atlas_check`、`atlas_live` 等） |
| 一次任务做了什么 | 任务回执：每步 `invoke` / `worker` / `live` / `native` 的输入、输出、状态 |

### 3.3 一次研究的生命周期，每一步看什么

| 阶段 | 发生什么 | 人看 | agent 看 |
| --- | --- | --- | --- |
| 装载 | 运行时、后端、目录就绪 | doctor | `agent environment --json` |
| 选路 | 规划器在目录上找路径 | `capability explain` | `capability route / plan --json` |
| 执行 | 目录操作、工作进程、常驻编辑 | 观测台时间线 | 回执 `PlanReceipt`、worker NDJSON 事件 |
| 读数 | 示值落盘为制品 | 桌面检查器 | TypedValue + digest |
| 复核 | 重放与规则检查 | `atlas check` 报告 | MCP `atlas_check` |
| 改进 | 因子实验、采纳、技术债 | loop 轮打印 | `rounds[]`：debts、proposals、challenge |

---

## 4. 可严谨复核

### 4.1 复核链

任何一个结论都挂在这条链上，缺一环就不该被当成结论：

1. **被测量**（measurand）是什么 schema；
2. **示值**（indication）由哪个操作、对哪个模型版本、在什么条件（split / skeleton / alpha / seed / 语料版本）下产生；
3. **溯源**（provenance）：制品 digest = SHA-256，`id` 是运行标识，两者一起唯一定位；
4. **证据层级**：L1 原始测量 / L2 导出量 / L3 复合裁定；
5. **认证等级**：P0–P4，P3/P4 只能提议；
6. **参照**：裁定必须有 `reference`，缺失则 `undetermined`；
7. **不确定度**：P1 区间宽度，或显式容差；
8. **重放**：`atlas check` 纯算术重放，或 L2 离线复算。

### 4.2 使用规则

- 层级混淆是事故：P3 数值不得作为 P0/P1 证书的依据；认证失败写「未认证」，禁止静默改写成低层级成功。
- 单位不同不相减（`graph.unit_equality`）；条件不同不可比（`graph.comparability`）。
- 天然模型的影响几乎总是多通路冗余的——单点消融把「衰减」误诊为「死亡」是头号系统误差；结构零（V1）与权重零通路（V2）要靠 F3 安慰剂维度区分，不能靠猎取。
- 采纳一次自我改进，须有等算力对照与独立审计题；路径依赖与饱和要显式记录。

### 4.3 怀疑者的复核剧本

给定一份结论（schema + digest）：

```
atlas capability explain <schema> --json # 这是什么、谁产它、它消费谁
atlas check <制品文件> --json # 规则重放
atlas capability inventory --query <关键词> # 还有哪些相关声明
```

- 若是 L2 导出量：拿输入自己算一遍，应逐位一致。
- 若是裁定：找 `reference`；找不到参照而读数非 `undetermined`，即违规。
- 若是采纳决策：找等算力对照、保护样本、封存留出。
- 若是等价声明：找等价范围声明与反例证书；范围外不背书。
- 若是 F3 校准：安慰剂维度读数必须是恰好为零。

---

## 5. 可整体利用

### 5.1 心智模型：一台仪器，不是七十一个组件

71 个组件、数百个操作不是 71 台机器。它们共享：

- **一本词汇表**：能力目录是全部操作、schema、公式、后端的单一事实来源；
- **一个舞台**：CLI、MCP、任务运行时、观测台共用同一宿主与模型会话；
- **一套语法**：证据层级、认证等级、单位相等、契约式设计；
- **一位语法审查官**：`atlas check`；
- **一间写作课**：RSI 闭环——写文章的人也被批改，批改本身有对照。

研究者与 agent 用同一本词汇表说话。`atlas agent research --goal "..."` 是自然语言入口；`capability.cooperate` 是类型化入口；两者落到同一批操作与同一份回执。

### 5.2 研究者剧本

```
atlas agent research --goal "注意力缓存误差上界" # 或 --model <路径>
# Agent 自动选输入与观测，写可重放标本；人看观测台或回执
atlas check <回执或报告> # 复核
# 下一步：把上一步输出 digest 喂给下一个操作，或改目标再来
```

要看机制，走干预：基线、单因素、联合因素、留出复核。要看仪器准不准，先上 F3。要比较两个检查点，先冻结分词、任务规则、数据划分与测量位置。

### 5.3 Agent 剧本

```
atlas agent guide [--json] # 核心路线、可靠性规则与 CLI/MCP 模板速查
atlas agent compile --goal "..." --evidence P1 --out task.json # 目标+证据下限编译为可执行任务流
atlas agent coverage --json # 我有哪些动词（含 summary 计数汇总）
atlas capability route --from A --to B # 我怎么到达目标类型
atlas agent validate <task.json> # 出发前验票
# 任务步：invoke / worker / live(含 probe 机理探针) / native；绑定 inline / artifact / step
atlas check <产物> # 落地后复核
```

Agent 不必记住 71 个组件——目录即词汇、回执即记忆、check 即反思。skill（`atlas-research`）是操作路由表；本手册是概念与审计词典；两者合用。

### 5.4 组合与续算

任何操作的输出是类型化值，可作为下一步输入（`step` / `artifact` 绑定）。同一前向的多个读数可分给多个消费者（shared forward）。归档任务可零前向续算（`examples.reuse_shared_forward`）。模型版本不可变，子版本指回父版本；常驻会话的编辑按（会话, 位置, 修订号）定位。外部重型训练由调用方与注册执行器按授权边界触发，Atlas 记提案与回执。

---

## 6. 写作规范

- 新文档、提交说明、回复、课堂讲解：优先使用第 2 节权威术语；首次出现给英文原词。
- 代码标识符、操作 id、schema id：保持现状（`rsi.loop`、`atlas.context_digest/1` 等），引用时括注权威术语。
- 不新造「XX 引擎」「XX 大脑」「XX 载体」式比喻性命名；确需新概念，英文取学科既有词，中文取全国科技名词委译名，并补进第 2 节。
- 运行时的诚实语义（`needs_backend`、`missing`、`undetermined`、fail-closed）是仪器的不变量，不是可省略的注释。

---

[项目目标](../ATLAS.md)· [研究能力](RESEARCH_CAPABILITIES.md)[模型替身分层](FICTIONAL_MODEL_STRATA.md)[任务环境](AGENT_ENVIRONMENT.md)
