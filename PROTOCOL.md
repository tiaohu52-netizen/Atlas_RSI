# Atlas 引擎协议

## 自定义研究

`atlas agent derive --goal <问题>` 查看目标绑定和来源，`atlas agent research --goal <问题>` 执行并返回答案。方法声明目标、数据端口和所需的研究上下文；一个已选模型、会话或归档范围可服务多个问题。[来源身份、公开入口与扩展方式](docs/RESEARCH_GOAL_DISPATCH.md)

`derive.archives` 接受一组带 `collection` 的研究范围。再给 `task`、`step`、`schema`、`file`、`object`、`line` 或 `pointer` 可以缩小到具体结果。`members: true` 查找内部类型成员，`frames: true` 查找 Worker NDJSON 回执。Agent 在规划和读取时校验选用的内容。`worker_mode:<操作>/<模式>` 通过原 Worker 执行已公布的条件化调用。[可运行的命令与请求](docs/WORKER_DATAFLOW.md)

在研究请求中提供 `derive.targets`、已有 `inputs`、候选前向 `sources` 和所需的端口绑定，`atlas agent derive` 返回普通任务步骤与未解目标，`atlas agent research` 执行。可从 `atlas capability inventory` 查找已安装的公式、算子、Worker 与投影。离线归档对象与本轮观测都能绑定到后续计算。[目标驱动研究格式与可运行示例](docs/SHARED_FORWARD_RESEARCH.md)[发现与准备](docs/CAPABILITY_INVENTORY.md)

`worker.target_shift_radius` 以实际 logits 或逐结果损失为输入，给出最小 TV 扰动及搬运见证。`worker.continuation_locality` 可读取调用者给的条件分布表，或在实际检查点的两个权重状态上扩张可达前缀。提供 `event` 可求有限状态事件的接受概率，两步 TV 另支持对剩余分支抽样。`worker.two_step_census` 可在同一检查点穷尽完整两词联合律并保存逐首词积分。[参数和可提交的任务](docs/EDIT_LOCALITY.md)[事件定义与停止词](docs/CONTINUATION_EVENTS.md)

`worker.attention_coordinates` 研究已声明的注意力物理坐标或精确有理数形式。`worker.kv_edit_transfer` 可检查有限缓存状态的任意长切换，或在实际模型上配对同一缓存重建日程。`worker.material_robust_policy` 读取已绑定父态、编辑和文档的各幅度响应，从材料上的实测效应学习规则，也可独立审计冻结规则。[注意力](docs/ATTENTION_IDENTIFIABILITY.md)

`worker.material_reversal` 可在两棵规则树的联合叶上计算状态构成和叶内效应的贡献，标出没有共同观测的部分。可用实测的输入与输出路径检验解释，并在同一剂量下实写绑定权重与独立读出、对照外部目标的完整文档损失。

`live.research` 的 `method=readout_rows` 在同一驻留模型上绑定稀疏末端读出行，`set` 设置幅度，`release` 释放它。该读出有自己的 `readout_revision`，原权重修订和有效 KV 可沿用。普通 `peek`、`step` 可带 `expected_readout_revision` 来匹配读出条件。
`worker.carrier_coordinates` 接收词表行的冻结干预和参考前缀，比较原行、扰动与输入输出一致的重标记。`worker.position_translation` 可在同一实际储存值上区分原生计算精度和 FP32 计算。每个检查点的 `worker.state_response_bank` 记录实际前缀父态与各幅度配对响应，`worker.state_material_audit` 按调用方定义的材料与权重作独立评估。驻留会话中，`live.research` 可绑定状态控制器、依据当前状态写入并释放父态。实际修订、前缀、动作和恢复收据仍可在原生宿主核对。[绑定和释放](docs/LIVE_STATE_CONTROLLER.md)

模型方向可由 `axes` 与 `candidate_point` 表达。每条轴可声明具名储存区间及同长的实值 `direction`，也可用原有的种子方向。以 `expected_base_digest`、`expected_weight_chain` 与 `expected_candidate_sha256` 冻结后，`live.research` 的 `apply_direction` 可以按相同物理字节试写或提交。`worker.transfer_evaluation` 接受任意具名面板上的配对文档变化；`worker.graph_correspondence` 直接测量一份驻留模型与数值图在相同输入及参数替换上的输出和效应。

`worker.compute_sequence` 接收具名步骤、指向前序结果的 JSON Pointer 绑定和输出投影。同一 Worker 可先打开模型会话，再运行 `live.peek`、`live.research` 和 `live.step`。宿主要求匹配实际会话、位置和权重修订。采用须有可复算的块摘要及子链。普通模型也可通过 `worker.weight_study` 测指定张量目标。请求可选 `atlas.resident_objectives`、`atlas.resident_research` 与 `atlas.training_objectives` 扩展。模型之外的 `worker.prequential`、`worker.group_shift` 和 `worker.document_shift` 可对实测数据续算。

`worker.cache_policy_study` 接收可加载模型、前缀与具名后缀面板，以及选择空间和预算。后续步骤可以绑定 `/frozen`，在新前缀重放相同候选。可选的 `atlas.cache_experiments` provider 能定义缓存布局与编码。单独的 `worker.mixture_selection` 按来源损失、预算和允许的比例选候选。`worker.cache_policy_assessment` 从原始观测重算选择，`worker.finite_policy_confirmation` 核对独立有限总体样本，`worker.attention_cache_bound` 接收真实 Q/K/V 及共同可见掩码，计算每个 query 的局部包络。[输入、输出与完整 Agent 实例](docs/CACHE_PRECISION_RESEARCH.md)

`atlas agent research --model <位置> [--id 名称] [--trials 观测数] [--device 设备]` 可以只凭模型开始研究。CLI 与 MCP 也接受带 `model`、可选 `id`、`device`、`trials` 和 `experiment` 的 JSON。默认预算为 24 次目标观测，包含为取得输入而做的尝试、重复测量和留出核验。保存的标本在本机重新执行，重放调用另行计数。整模型前向、内部模块读数和独立权重切片在报告中标明实际对象。

扩展接口没有提供前向计数器时，报告标注 `model_forward_calls_complete: false`，Worker 收据省略 `n_forward`。模型清单的 `has_lm_head` 对已登记的输出模块返回 `true`，对明确声明无输出模块的模型返回 `false`，只有几何候选时返回 `null`。`declare` 请求的 `readout` 可以指定 `inputs` 和 `output_path`，通过一次实际前向返回与分数张量匹配的模块路径与访问序号 `matching_visits`。`supports_kv_cache` 在装载时只有读到现存缓存才为真，缺少这项观测时为 `null`。运行中的缓存返回值可由相应的执行操作直接测量。

`experiment` 可以提供两个按参数名组织的 `inputs`、`output_path`、`readout_indices`、`module_path` 与 `module_visit`，或调整 `seed`、`max_axes`、`max_readouts`、`input_trials`、`max_input_elements`、`tolerance`。普通调用可省略所有这些字段。动态扩展可以通过模型方法 `atlas_experiment_surface(options)` 或 `atlas.experiment_surfaces` 的 `(loaded, options)` 工厂提供具名坐标和实际观测函数。只有具有连续意义的坐标才提供分数级别的观测。另可通过 `atlas.specimen_hypotheses` 提供函数 `(axes, examples)`。每个 example 包含已改变位置和实测向量，函数产出 `(名称, predictor)`，预测器接收改变的位置、返回预测向量。Agent 检查已有读数，在未测点比较预言，再选择实际调用。[实验与结果判读](docs/SPECIMEN_LAB.md#让-atlas-自主研究陌生模型)

声明轴多于角点预算时，可选 `screen_axes` 先用二分群组筛选定位有效应的轴（每次群组查询都是一次真实观测），`axis_pool` 指定声明的候选轴总数（缺省为保留上限的 4 倍）。筛选假设记录在 `axis_screening.assumption`；「组有差异而两半皆平」时以跨半二分探针定位交互对（记 `pair_resolved`/`pair_axes`，逐对剥除后查残差），仍不可归因的候选组列入 `unresolved_axes`。内置竞争假设除局部化与对称外，还包括不超过一阶/二阶的最小二乘重拟合与 OR/XOR 门控变体。报告 `commit_chain` 给出逐行先观测承诺的哈希链（不覆盖观测值本身），`replay.commit_chain_valid` 复算核对；`explanation` 给出拟合对象的闭式 Shapley 归因、均匀输入下方差分解、交互符号诊断与最简反事实，覆盖度单列于 `coverage_ratio`。

`output_paths` 可给出多个嵌套输出路径。默认读数向量从实际输出分支分配坐标，各分支在 `readout.leaves` 保留路径、类型、形状和索引。多个输入按各自的形状和类型构造。带位置绑定的 `token_targets` 可测多步目标对数概率。任务还能用 `onnx_model` 构造图并将其路径绑定到后续研究。[多输入、多输出和可执行构造](docs/SPECIMEN_LAB.md#构造和研究不同形态的模型)

`atlas agent research` 和 MCP 的 `atlas_task` 研究动作接受同一份任务对象。填写 `id`、`goal`、`budget`，用 `steps` 定义步骤，用 `solve` 指定目录选路，两者可以同时使用。旧实验使用的缩写仍会展开成其原来的步骤。

Atlas 从当前 Worker 的 Python 环境发现 `atlas.worker_ops` 入口点。函数接收 `(worker, request)` 并返回可序列化的 JSON 值。传输层把原值放进 `done.output.value`，默认类型为 `application/json`。方法可以通过函数属性 `output_schema` 指定自己的类型。下一步可绑定这个输出，或用 `atlas agent result <任务> <步骤> --value` 直接读取。行数、设备、前向次数均按实际操作提供。组件、计算图与已发表实验可使用各自的报告格式。

模型适配器可通过 `atlas.model_adapters` 发布继承 `ModelAdapter` 的类。循环计划由模型的 `atlas_loop_plans()` 或 `atlas.loop_plans` 的提供者给出，后者实现 `supports(model)` 与 `__call__(model)`。执行实现可通过 `atlas.loop_operators` 发布 `Operator`。它提供代码身份与绑定上下文，可以声明设备条件和计划工厂。已保存的执行配置按实现核对权重和代码身份。

跨非线性、非结构性与结构性计算可通过 `atlas.compute_providers` 发布统一 `ProviderManifest` 和 `ComputeProvider`。公共 Worker 操作 `open_compute` 支持 `inventory`、`resolve`、`invoke`；解析只接受唯一、可用且版本兼容的 provider，缺失、歧义和依赖失败分别保留为显式状态。合同与内置实现见 [OPEN_COMPUTE.md](docs/OPEN_COMPUTE.md)。

模块计时协议可用 `profile_modules` 把实际模块路径映射到任意分组名。省略 `loop_count` 会测量模型当前的执行。CUDA Graph 研究可用 `capture_regions` 指定适合重复捕获的模块，例如 `{"blocks.2.mix":{"group":"mix"}}`。提供者负责确认捕获时可重复执行且所有可变状态都在被跟踪的输入中。审计和重载使用选定路径、源码和实现摘要。原有图配方使用其原实现。

计算包的单个输出可设置 `"require_reference": true`。只有声明了这个条件的裁定会因缺少参照而返回 `undetermined`。同一节点可以另行输出其数值。

既有测量包中的来源字符串仍可读取。直接调用 Rust API 构造 `Provenance` 的代码用 `Some` 填写已知字段，其他字段可取 `Default::default()`。完成回执的行数、跳过数和错误数同样可以省略。

## 循环交接的测量和保存

`atlas agent research` 的 `execution` 请求可以在已编程模型上研究缓存解码。输入为开发与独立审计语料、循环次数及对应协议。步骤包括模块耗时观测、静态执行区域选择、跨来源复测、完整参考序列的增量重放，以及可选的新执行配置导出。可声明独立的 `storage_protocol`，让 CPU 直接读取实际存储的矩阵行。未执行前向的载荷测量如实记录零次前向。研究请求

`decode_graph` 记录每种执行方式的完整 logits 摘要以及各虚拟层的 KV、卷积及递推缓存摘要。额外的循环次数按各自原程序比较。每个来源分层至少有两条配对前缀时，缓存速度报告给出分层重采样区间。`graph_reference` 在独立来源上完整读取参考目标，用有界的词表张量分块计算逐位置 NLL。`execution_export` 将确认通过的算子配置保存在新的检查点目录，普通加载后重新核对。导出前的原检查点保留自己的默认执行方式。方法与设备

`atlas agent research` 的 `handoff` 请求声明开发和审计语料、模型身份与六个协议。原生任务依次运行 `decode_profile`、`handoff_search`、`cached_recurrence`、`handoff_export`、`checkpoint_reference`、`handoff_speed`。导出接收搜索与递推两份上游回执，外部审计接收导出回执，交叉计时接收两份候选回执。每份研究回执均使用 `atlas.loop_efficiency/1`。可重放的完整请求

`atlas.stream_handoff/1` 固定物理边界、系数、父权重、父程序及实现摘要。直接传递两个已有流时可专化为零参数程序。子模型由权重与交接程序共同标识。`shared_immutable` 仅将未修改的张量分片与父目录硬链接，各目录的配置和模型代码独立保存。共享分片需要按不可变文件使用。

研究请求可在顶层给出 `next_handoffs`。每一项沿用 `handoff` 的研究字段。下一轮各步骤从上一轮导出和实测回执绑定父目录、权重及程序身份，按该子模型当前的系数再次求解。下一轮的 `audit_protocol.checkpoints` 可省略 `published`，它将由已审计的直接父模型补入。跨轮比较可显式列入更早的检查点。研究者为各轮各自指定来源和排除清单。

在驻留会话中，`live.handoff` 和权重 `edit` 使用相同的修订与位置并发条件。下一步可提供 `reference_token` 和 `hash_logits`，得到该 token 的 NLL 和完整 logits 摘要。解码速度使用同步的真实增量前向计时。资源账分别记录前向、外部位置与模型选择的 token。[操作说明](docs/AGENT_ENVIRONMENT.md#在生成途中编辑权重)

> `defined` 表示已有定义，`registered` 表示已登记，`enforced` 表示已有规则约束。
> `real_evidence` 表示实际对象或后端运行后留下了可复核证据，`synthetic-only` 表示证据来自构造实验。
> 单元测试、静态检查和构造实验保留各自的证据来源。检验计算可用已知真值。回答某个模型的问题
> 要测量该模型本身。讨论普遍机制时，每个模型都是一个样本。
>
> `ready` 表示可以调用。`observed` 要求 worker 已取得指定的测量值并附来源。记录组件状态时，
> 各自保留 `callable`、`dispatchable`、`executable` 和 `observed`。
>
> 项目约束见 [ATLAS.md](ATLAS.md)，任务的提交、交接和结果导出见[任务手册](docs/AGENT_ENVIRONMENT.md)。

---

## 可干预标本实验

`worker.quantization_study` 接收 `manifest` 和 `panel`。清单逐标本给出参照权重、按序列对齐的隐状态与全词表 logits、整数候选及各文件的 SHA-256。选择面板返回 `freeze`。另一面板可将前一步的 `/freeze` 绑定到 `frozen`，在同一批候选上重放选择。结果列出完整分布 KL、层输出偏差、二阶近似与候选载荷字节数。给出 `compare_to` 时按序列配对比较两个候选。调用者可以独立提供这些张量。[配方、训练和复算](docs/SPECIMEN_LAB.md#用等价模型研究量化与训练)

`recursion.specimen_lab` 接受 `atlas.specimen_lab_request/1`，返回 `atlas.specimen_lab_report/1`。
任务、组件调用和 `atlas machine specimen` 使用同一操作。供预测的题面和评估答案
用不同类型记录。`atlas worker` 使用实际权重取得测量，结果再与事前预测配对。
`recursion.retrieval_feedback` 从 `atlas.retrieval_probe_request/1` 生成标为 `authority=proposal` 的
`atlas.retrieval_selection_proposal/1`。外部训练器读取提案后执行训练。见[标本实验用法](docs/SPECIMEN_LAB.md)。

## GGUF 困惑度后端

`backends/llama-perplexity.json` 声明了使用 `atlas.backend_request/1` 的外部程序。
`ATLAS_LLAMA_PERPLEXITY` 指向本机的 llama.cpp 可执行文件。请求给出 context、batch、ubatch、
threads、chunks、memory_bytes 和 timeout_seconds。结果记录后半窗口困惑度及精度、模型、语料、
程序摘要和资源预算。程序以 CPU 方式运行。超时、推理失败或缺少数值时返回错误。

## 0. 运行方式

`atlas agent research` 接受 `id`、`goal`、`budget` 与 `internal` 时，会创建一个 `loop_weight_edit` Worker 步骤。`internal.contexts` 的每个输入含源文档身份、内容摘要、偏移、文本和划分。模型按原有物理访问顺序运行，读取同一文本全部选中位置的循环出口隐状态。结果类型为 `atlas.loop_weight_edit/1`。获选结果的 `patch`、`inverse_patch` 都是 `atlas.cooperative_patch/1`，可通过 JSON Pointer 绑定给驻留会话的 `restore`。本地 safetensors 文件夹可用 `export_weight_patch` 从父目录导出到新的子目录。Worker 比对重载子模型与内存中实际编辑状态的完整指纹。[研究请求和证据](docs/LOOP_WEIGHT_EDITING.md)

`internal.campaign` 可从一份对原始模型的累计补丁和完整模型指纹继续研究。`recursion.joint_step` 接受以各窗口原始两遍出口平方差为单位的目标与保护 Gram 矩阵，产出待实测的联合参数和单方向对照。获准轮次通过 `loop_weight_edit.round` 事件记录补丁和逆补丁，启用 `adaptive_calibration` 时也记录累计补丁和整模型指纹。`campaign.incremental_patch` 可在已落盘的起始子模型上重放。独立的 `worker.loop_footprint` 接收原始模型、两份冻结的累计补丁及其指纹、审计文本和阈值，输出 `atlas.loop_footprint/1`，按物理层和实际访问次数记录隐状态差异。

### 循环出口到输出分布的测量

`atlas.loop_weight_edit/1` 与 `atlas.loop_footprint/1` 描述表征测量。若 `output_head_calls` 为 0，输出分布比较的状态是未测，不能从 `first_gap` 或 `final_drift` 补出 KL。历史资源账按阶段记录完整前向次数、输出头调用次数、产出 token 数与对应摘要。

`worker.loop_distribution` 用同一原始模型、已冻结的权重补丁和源文件，在所有输入位置分别执行 `eval_count=1` 与 `2`。两种路径都走完循环后的物理层和最终归一化，读取全部词表的下一 token 分布。运行时先在拟合文件前缀上按版本和长度，对照普通模型前向的完整 logits。逐项相同时，可以将两条路径合并成一次输出头计算。无法匹配时使用普通前向。报告中的前向和输出头调用由钩子实计，匹配对照单列在总数中。输出类型为 `atlas.loop_distribution/1`。

在相同输入位置，以自然对数计算 KL，窗口内各位置等权。`loop_shortening` 以同版权重的两遍输出为参照，比较该版一遍输出。`final_preservation` 以原始两遍输出为参照，比较编辑后的两遍输出。`first_to_teacher` 将编辑后的一遍输出与原始两遍输出比较。每项均保留逐位置 KL、窗口均值、最差位置与完整 logits 的最大绝对差。拟合文件中满足给定 `final_drift` 条件的窗口用于确定经验上界，登记后才打开其他输出分布面板。裁决记录条件内外的文件数、越界文件及幅度。拟合或检验中缺少条件内窗口时，结论记作 `undetermined` 并记录原因。该检查只回答给定权重和输入位置的输出分布问题。冻结协议固定各分区的窗口数、拟合规则与 0.01 的漂移阈值。

同一 `worker.loop_distribution` 步骤可用 `reference_corpus` 指向带 SHA-256 的外部 token 清单，按 `loop_count` 在两个冻结的编辑版本上读取相同目标。这种请求返回 `atlas.loop_reference_likelihood/1`。条件前缀的最后一个位置预测参考文本的第一个 token，损失只在参考位置上累加。报告给出逐 token 负对数似然、各版本实际前向与物理循环次数，以及按来源分层、按父题或文档配对重采样的差异区间。原始权重用于核验两份补丁和恢复现场。面壁训练数据的冻结口径固定参考与候选版本、按任务分层（每任务 128 条）、语料窗口以及 10,000 次配对重采样的 0.95 区间。

`worker.loop_efficiency` 的 `action` 决定测量或写入的对象，各动作返回 `atlas.loop_efficiency/1`。同一原生 Agent 研究可以将前一步的类型化回执直接绑定到下一步，也可以通过路径和 SHA-256 重用已冻结的结果。[研究程序与输入](docs/LOOP_WEIGHT_EDITING.md#外部参考与循环效率)

| action | 输入与产出 |
| --- | --- |
| `routing_kernel` | 对同一编辑权重、同一物理循环次数和已记录目标逐步推理，比较整个词表、路由输出及同步耗时。 |
| `channel_search` | 从拟合输入测每个门控 FFN 通道的激活与输出贡献；试算物理删减和通道重构，用另一批外部目标选择可重放的程序。 |
| `readout_search` | 可选。使用一遍和两遍循环对外部目标的末端归一化权重梯度，在同一已缩窄模型上试算，获选写入由普通模型前向确认。 |
| `width_refinement` | 固定已选的读出权重，在原拟合样本上给已删通道重新排序；实测不同程度的恢复和全部恢复的对照，用单遍、双遍的外部损失选择物理宽度。 |
| `channel_audit` | 核对选择语料、留出语料、来源标识及子版本。按相同循环次数比较各版本，并对同版第二遍降低多少外部损失计算配对区间。 |
| `channel_speed` | 对相同前缀和已经记录的后续 token 实测密集形状原算子、密集形状加速算子、缩窄形状加速算子。分别记录预填、缓存解码及物理参数。 |
| `channel_export` | 指定新目录时写出实际缩窄的权重、原有辅助张量和执行配置，用普通装载入口复核权重、完整 logits 与实际加速调用。 |
| `checkpoint_reference` | 在普通装载入口依次打开两个独立存储的编辑版，核对权重和分词器，逐位置读取新语料全部目标的条件概率。支持前一步的导出回执及源单位排除清单。 |

`atlas check` 的 `loop_efficiency.replay` 规则读取逐项回执，复算配对损失差、物理减参及缓存吞吐。复用既有外部目标读数的审计把 `reused_score_rows` 与 `baseline_verification_forwards` 分列。每条来源的校准梯度可读取全部目标；缓存解码的计时长度独立于参考文本的计分长度。实测与复算

`atlas` 提供操作目录、任务、存储和结果检查。`atlas agent serve` 通过 MCP 标准输入输出开放同一套工具。

Windows 的 `atlas workspace` 打开原生模型观察窗，`atlas workspace --headless` 启动同一任务根的本机 JSON 宿主。
`POST /api/tool` 接受与 MCP 同名同参的工具调用。原生 Agent 的 `research` 按 `solve` 选择并执行计算。
宿主持有驻留模型，CLI、MCP 和持久任务可按会话 ID 接手。事件流由宿主发布，观察端不会驱动前向。

`POST /api/dynamics` 支持 `{"stream":null,"after":0,"wait_ms":0}`。回执含 `stream`、`cursor`、`first_available`、
`lost`、`recording_error` 和 `events`。下一次带上回执的流 ID、游标与非负等待毫秒数，可等到新事件再取。
超过可回看的范围或宿主换代时返回 `lost`。每次最多返回 128 帧，宿主维护最近 2048 帧。帧带真实来源、会话、序号、时间、
token 位置及权重修订，观测缺失的字段可为空。独立 `worker.generate` 报告的 token 与驻留 `worker.live` 通过 `source` 区分。
本机原生客户端使用任务根中的宿主凭据。完整的科学任务回执另行保留。

`atlas.model_ref/1` 的摘要指向 `atlas.model_version/1` 清单，其中的张量引用指向实际精度的权重字节。
`model.tensor` 接受 `model` 与 `atlas.model_tensor_address_request/1` 中的张量 key，返回
`atlas.model_tensor_ref/1`，将完整 `TensorRef` 绑定到不可变模型版本。
`model.edit` 接受父版本、该地址（`target`）与 `atlas.model_edit_request/2`（编辑序列、约束及容差），
在写入前核对父版本及张量的全部地址字段。`model.capture` 的实测输入行可绑定到可选的 `preserve` 端口。
`atlas.model_edit_result/2` 回执包含原父版本上的 `target`，程序摘要指向包含同一地址的
`atlas.model_edit_program/1`。`model.scale_edit` 按声明因子缩放已存编辑的 α，从子版本派生新候选
（factor=0 是合法零候选）；`model.mutate` 按声明指令扰动已存编辑（逐编辑 α 缩放与追加秩一项，
未知编辑 id 报错）；`model.crossover` 在声明断点重组同父版本、同一绑定地址的两个已存编辑程序
（ offspring = first 前缀 ++ second 后缀，断点越界或父版本不一致报错）。三者都复用原保留输入，
追加项经闭式投影保护保留行，回执仍为 `atlas.model_edit_result/2`。
`model.search` 从种子版本的已存编辑按声明臂位（α 缩放或突变指令）派生兄弟候选，逐臂以种子为参照
测量合格轨迹适应度并逐臂记录失败；报告不裁定赢家，采用与否由调用方决定。臂位候选是种子的兄弟版本。
`model.lineage` 返回从链根到该版本的完整清单序列（含逐代编辑回执），只读。
`atlas check` 用原存储重放程序并核对派生版本的实际字节和漂移。
漂移超限的候选也有版本可供分析。模型清单格式未变；旧 `/1` 编辑请求和回执不属于新编辑接口。
`model.measure` 读取存储中的权重，可在同一份样本上比较输出空间一致的两个版本。对原生因果解码器，
`model.trajectory` 对调用方声明的互不覆盖的续写逐项求概率。报告区分合格续写总概率和成功条件下的分布，
记录父子各自的实际前向次数。调用方法见[参数程序](docs/AGENT_ENVIRONMENT.md#编辑原生模型)。

Worker 从标准输入接收请求，通过适配器加载模型、运行前向或执行干预，再把测量写到标准输出。
Rust 和 Python 使用下面的 NDJSON 格式。解释器、设备和模型按运行时配置选择。
---

## 1. 传输

* **NDJSON**：一行一条 JSON，UTF-8，`\n` 分隔。
* Rust → worker：**请求**写 worker 的 stdin。
* worker → Rust：**响应**写 worker 的 stdout（**只有响应**；日志走 stderr）。
* **错误是数据**：worker 出错必须回一条 `{"error":{...}}`，**不许**回空数组、不许吞异常、不许写 stdout 噪声。

### 1.1 请求

```json
{"op":"probe","probe":"inner","model":"bonsai2:2000","adapter":"",
 "rows":["row-id-1","row-id-2"],"cut":256,"rowset":"pool_compliant"}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `op` | ✓ | Worker 按模块发现操作，包括 `probe`、`declare`、`observe`、`measure`、`intervene`、`capture`、`generate`、`param_edit` 和 `ping`。驻留管道中的 `live` 由工作台持有。 |
| `probe` | `op=probe` 时 ✓ | 探针名：`readout` / `attn` / `attnflow` / `condition` / `inner` / `space` / `transport`。`op=intervene` 时可选，**目前只接受 `readout`**（读数口径就是这条链路的口径），其它值以 `ValueError` 拒绝。 |
| `plan` | `op=observe` / `op=measure` 时 ✓ | observe：`atlas.observation_graph/1` 计划文件路径，节点层按它附着。measure：`atlas.observation_plan/1` 计划——Rust `WorkerRequest.plan` 传**文件路径**；经 `atlas worker --request` 也可直接传计划对象 `{"schema":…,"items":[…]}` 或计划项数组。`plan_item`（SELFMEASURE §4 的单条形状，走 `extensions`）等价于只有一项的计划。 |
| `model` | ✓ | 模型 spec（适配器层解析） |
| `adapter` | | 单个挂载物（如 LoRA step）；空 = 不挂。具体可用性由模型适配器与挂载实现决定。 |
| `primitives` | `op=intervene` 时 ✓ | **干预臂数组，由 `op=intervene` 执行**（`atlas_runtime.intervention` 的切片级因果原语）。每臂是一个对象：`module`（必填，模型 `named_modules()` 里的**真实模块名**——来自请求或模型自己的声明，worker 不硬编码层路径）、`primitive`（必填：`ablate` \| `scale` \| `project_out` \| `mean_ablate` \| `shuffle`）、`slice`（必填：`{"dim": [lo, hi]}`）、`where`（`input` \| `output`，默认 `output`；`input` 走 forward-pre-hook）、`scale`（仅 `scale` 原语，数值）、`seed`（仅 `shuffle` 等固定置换，整数）、`id`（可选，覆盖臂标签）。臂标签默认 `<module>:<primitive>[<lo>:<hi>]`（带 `scale`/`seed` 时追加后缀），标签必须唯一。**空数组不是干预**（`ValueError`）；未知原语、非法切片、非法 `where`、非数值 `scale`、非整数 `seed`、未知键同样以 `ValueError` 拒绝。除 `op=intervene` 外的 op 带着**非空** `primitives` 进来仍是错误（`NotImplementedError` 的 error 行）——那些 op 不执行原语，不能把未经干预的读数当作干预结果。 |
| `declaration` | `op=capture` 时 ✓ | `atlas.capture.taps/1` 的**对象或 JSON 文件路径**；每个 tap 必须有非空 `selectors`（禁止整张量）。不合约时以 `ValueError` 拒绝并逐条给出原因。 |
| `out` / `sequence` / `device` | | `op=capture` 用：`out` 是抽头摘要/切片的落盘目录（写 `tap_<id>.json` 与 `slice`/`full` 的 `.bin` 边车）；`sequence` 是序号（写进结果行）；`device` 缺省取 worker 的 `--device`。 |
| `input_ids` | `op=measure` / `op=intervene` 时与行集二选一 | token id：`[1,2,3]` 是一行，`[[1,2],[3]]` 是多行；`op=measure` / `op=intervene` 不给就必须由 `rows` + `--rows` 行集里的 `ids` 提供，**没有默认 token、不补零**。`op=observe` / `op=capture` 可选（缺省 `[0]`，仅探活）。`op=intervene` 的下一 token 对齐**只做一次**（由 readout 探针完成，见 §1.2 与 FC0 对账）。 |
| `rows` | | 行 id 列表（空 = 用行集前 N 行） |
| `cut` | | 每行前多少 token |
| `rowset` | | 行集名（写进 caliber） |
| `attn_frame` | | `all` 或 `evaluated`，传给注意力探针的批次口径。 |
| `attnflow_topk` | | 注意力流保留的正整数 top-k。 |
| `conditions` | `probe=condition` 时 ✓ | 条件名到 `input_ids`、可选 `target_ids`、`seg_ids` 和布尔 `positions` 的映射；当前只接受单行请求。 |
| `max_new_tokens` | `op=generate` 时 ✓ | 正整数；逐 token 贪心生成的上限。 |
| `eos_token_id` | | `op=generate` 可选；遇到即停止，不额外多跑一步。 |
| `use_cache` | | `op=generate` 可选，默认 `true`；模型不支持时显式全前缀重算，不伪造 KV-cache。 |

`atlas worker --request` 原样转发请求 JSON。Rust `WorkerRequest` 也通过开放的 `extensions` 保留这些字段和未来扩展，往返时不会丢弃 `primitives`；扩展字段不得与 `op`、`model` 等已知协议字段重名。具体参数语义仍由 worker 校验：**`primitives` 只由 `op=intervene` 执行**，其它 op 带着非空 `primitives` 进来会被明确拒绝，不会被默默执行，也不会被当成已经干预过的读数。

Worker 默认由后端装载模型，保留驻留对象直到显式卸载或进程结束。可按需设置 `ATLAS_MAX_MODEL_PARAMS` 和 `ATLAS_MAX_RESIDENT_MODELS`。设置后者时采用 LRU 淘汰。`ATLAS_DEVICE_BUDGET_SHARE` 可限制已装载的 CUDA 参数存储占可用容量的份额，对每张卡分别计算，共享存储只计一次。`op=unload` 显式释放一条
`{"op":"unload","model":"<spec>"}`，done 行带 `unloaded`（原本是否驻留）、`resident`
（当前驻留 spec，最久未用在前）与 `rss_mib`；进程退出时同样释放全部驻留。

本地数据默认只在当前工作区或发行目录中发现。跨目录数据可用 `ATLAS_DATA_ROOTS` 指定，也可直接设置具体工件的路径，例如 `ATLAS_HANDOVER_ROOT` 或 `ATLAS_GGUF_WEIGHTS`。

### 1.1.0b `op=gradient`：L4 梯度采集面（显式 opt-in）

梯度属于 L4：`observe`/`capture` 保持 `no_grad` 纪律（L2 不出现在 backward 面），梯度只从
这条**显式声明**的采集面走。请求必须 `opt_in: true`，且 `modules` 是 exact
`named_modules()` 路径名单（不按名字猜架构）；loss 口径由本 op 声明为
teacher-forced NLL（`logits[:, :-1]` 对 `ids[1:]`）。

模式词表是数据（`gradient.modes` 表）：

| 模式 | 产出 | 纪律 |
|---|---|---|
| `vector` | 每 (module, microbatch) 的梯度向量 → `.bin` 载荷 + sidecar（dtype/shape/sha256） | 梯度张量是 autograd 的原始输出（L1）；**范数等派生量不在 worker 折**，消费方经 Rust 公式（`l2`/`rms`）离线派生（PY-1） |
| `hvp` | Hessian-vector 乘积向量（double backward，`create_graph=False`）→ 同上 | 方向向量由调用方逐模块声明，长度必须等于该模块参数总数 |

`microbatch` 是每块最大 token 数（`0`/缺省 = 整行一块，显式协议默认）；切出单 token
块 ⇒ 具名拒绝（teacher-forced NLL 对它无定义，不是 NaN）。诚实约束与 intervene 同口径：
模块不在模型里 ⇒ 具名 missing 行；模块未参与该批前向 ⇒ `GradientNotExecuted` 行，
不补零、不产读数；`done.n_forward` / `n_backward` 逐条记账。

### 1.1.1 `op=generate`：统一生成结果与 cache 对账

`op=generate` 返回逐 token `observe` 行与三类生成状态行，最后是 `done`：

- token 行：`{"observe":{"node":"token","event":"token","index":1,"token":…, "phase":"prefill"|"decode","cache_position":…,"cache_len":…,"status":"ok"}}`；
- `node=generation.phase`：每步一条，`phase`、`cache_len`、`cache_supported`；
- `node=generation.cache`：最终 cache 对账，`status=ok` 时给 `value`（final_len）与
 `meta`（`supported`/`prefill_len`/`decode_steps`/`consistent`/`source`）；
- `node=generation.sequence`：完整 `prompt + generated` token 序列；
- `done` 额外字段：`n_new_tokens`、`generation_mode`（`kv_cache` / `model_generate`）、
 `prefill_len`、`decode_steps`、`cache_supported`、`cache_len`、`cache_consistent`。

模型回调产生的 token 和节点观测会立即写入响应流。每步有一行对应 logits 时，token 的 `summary.nll` 由 Atlas 公式求值，表示模型分布给实际选中 token 的负对数概率。最终状态行提供阶段与 cache 对账。

语义：

1. `cache.supported=true` 时，prefill 只跑一次，decode 每步只送入新 token；
 `cache_len` 严格等于 `prefill_len + decode_steps`，最后一个生成的 token 尚未回灌，
 所以 `final_len` 比 `sequences` 长度少 1。
2. 模型不支持 cache、`use_cache=false` 或 cache 长度不可读时，`supported=false` 并写
 `reason`；token/phase 行不伪造 `cache_len`。
3. 模型自身的 `generate` 不暴露 prefill/decode 或 cache 时，`generation.phase` 为
 `missing`、`generation.cache` 为 `needs_backend`；`generation_mode=model_generate`。
4. `generation.sequence` 是事实序列，不是分数；生成观测不等于生成质量或能力改善。

### 1.1.2 驻留会话 `op=live`

工作台为一个会话保持同一条 Worker NDJSON 管道。每次调用都有独立的控制回执，成功时模型状态位于
`done.live`，包括 `session`、`model`、`tokens`、`prompt_length`、`position`、`revision`、`finished`。
`open` 创建，`parameters` 和 `status` 读取，`step`、`edit` 和 `close` 先核对调用方的
`expected_position` 与 `expected_revision`。并发调用以同一会话的 token 边界串行。
`step` 采用贪心选取一个 token，可显式取回 logits。`edit` 返回权重修订、`effective_position`
及各编辑块的前后摘要。已产生的历史 token 作为条件输入，新修订首次采样重算完整前缀。
宿主级 `list` 用于发现会话。工作台进程结束后会话 ID 失效。调用与任务绑定见[工作台手册](docs/AGENT_ENVIRONMENT.md)。

### 1.1.3 驻留协同研究与权重补丁

`atlas.cooperative_edit_study/1` 声明区域、不同位置的样本与续写、保护与审计角色、候选规模、数值容差和计算预算。`cooperate` 绑定模型修订及 token 边界，返回 `atlas.cooperative_edit_report/1`。只有试算合格的待用提案能够被 `adopt` 在同一边界采用。报告可以通过正常任务绑定进入其他组件。`open.fingerprint_chunk_bytes` 是取得完整基座 SHA-256 的分块预算。`adopt.save_patch` 导出 `atlas.cooperative_patch/1`；`restore` 验证字节预算、父链和实际参数后重放。

`atlas.cooperative_edit_cycle/1` 是多轮 Agent 任务请求。相同验证面板绑定到原始模型，每轮使用新的独立审计面板。当前父态和原始基座的约束同时生效。宿主按正常操作记录试算和实际写入事件，模型计算的耗时、次数与未采用的候选可单独追溯。[协议用例](docs/COOPERATIVE_EDITING.md)

### 1.2 响应（四选一，逐行）

```json
{"bundle":{"schema":"atlas.bundle/2","key":"inner.eff_rank","kind":"vector","unit":"count",
 "axes":{"layer":{"name":"layer","labels":["model.layers.0", "…"]}},
 "caliber":{"estimator":"…","rowset":"…","n":32,"aggregation":"…","scope":"n/a","extra":{}},
 "provenance":{"artifact":"…","script":"…","model_hash":"…","snapshot_id":"…","created":"…"},
 "meta":{},
 "value":{"dtype":"f64","shape":[64],"data_base64":"…"}}}
```

```json
{"done":{"n_rows":32,"n_skipped":0,"n_errors":0,"elapsed_sec":12.3,"peak_alloc_gib":52.1}}
```

```json
{"error":{"type":"ValueError","message":"…","where":"probe inner / row 12","hint":"…"}}
```

```json
{"observe":{"node":"attn_norm","port":"value","status":"ok","value":3.42,"unit":"norm",
 "sample_count":256,"window_start":0,"window_end":256,"progress":"done"}}
```

**响应变体内部的共享引用槽**（2026-11-05）：

- `interface` / `operation` / `channel` / `evidence_refs` / `caliber_ref` / `provenance_ref` /
 `version` 必须位于 variant payload **内部**（即 `{"done":{…这些键…}}`、
 `{"error":{…}}`、`{"observe":{…}}`），不能作为与 `done` / `error` / `observe` 并列的顶层兄弟字段；
 Rust `WorkerResponse` 是 externally-tagged enum，顶层多一个键就是非法行。`{"bundle": …}` 行
 **没有这些槽**（`BundleMeta` 不 flatten `StreamRefs`），所以 bundle 行不带 refs。
- `version` 当前为 `"1"`。CLI 是协议的唯一出口：请求缺省 `version` 时由 CLI 补 `"1"`，
 worker 对声明了其它版本的请求直接回 `error` 行（`ProtocolVersionError`）。CLI 校验每个
 非 bundle 响应行的版本；响应缺省版本或与请求版本不匹配即协议错误（实测：请求 `"version":"2"`
 被拒，报 `worker 响应版本 1 与请求版本 2 不一致`）。Python 侧响应声明自己的版本，不回显请求版本。
- `bundle` 行**不做版本校验**：数据行只承载 `atlas.bundle/2`，不带控制字段；版本约束只覆盖
 `done` / `error` / `observe` 三种变体。

**观测行（`op=observe`）**：一行一条事件，`node` 必须是计划里的节点；`status` 缺省为 `ok`。
`ok` 必须带 `value` + `unit`，非 `ok` 必须带 `reason` 且**不得**带 `value`。
`progress` 可以是 `pending` / `running` / `dropped`——流式中间态不能被折叠成 `missing`。
观测不塞进 bundle：bundle 的值只能是数值数组，而事件要带状态、窗口、采样数与旁路 sink 种类。
聚合（`atlas.observation/1`）由 Rust 侧 `atlas observe record` 做，worker 不代替控制面下结论。

**测量行（`op=measure`）**：按 `atlas.observation_plan/1` 的计划项调用既有执行器
（`atlas_runtime.measure.run_plan`），本层**不重算任何量**。响应形状：

* 每个 **(量, 通路, 行, 读数)** 一行 `{"bundle": …}`：`key` = `measure.<quantity>.<reading>[@r<行号>]`，
 轴是读数自己的形状轴（`position` = 被评测的输出位置，`feature` = 该向量的维；秩 ≥ 2 时同时声明
 `axis_of_dim`），`meta.pathway` 记这条读数属于哪个通路，`meta.ir_level` = `l1` 并带
 `ir_formula` / `needs_formula` 指向产出该量的 IR 公式。**值不做任何归约**：熵 / NLL / 范数 /
 均值 / 比值都是 L2，必须由 Rust 公式求值（设计 §3.2 PY-1）；`caliber.aggregation` 因此是 `none`。
 `caliber.estimator` / `caliber.scope` 取自计划项，`caliber.n` = 这一条读数的位置数；
 算法名记录在 `extra.computes`。多行请求 ⇒ 每行一条 bundle，不跨行合并。
* 可选扩展字段 `eval_pos` 为零起始输出位置的非空整数数组，对每一行在按位置聚合之前选择；不提供则使用全部可用位置。next-token NLL/命中率在输出位置 `t` 对齐 `ids[t+1]`，越界位置逐项报告缺失；原请求位置写入 `caliber.extra.eval_pos`。
* 计划项可用 `invocation`（零起始整数）选择同一模块在一次前向中的第几次调用；未选择且模块被调用多次时报告缺失。每条读数 bundle 的 `extra.invocation_per_pathway` 记录这一项：**计划没给就是 `null`**（执行器保证该通路这次前向只跑了一次，比较层解成「唯一一次」），给了就是第几次。同一量和通路不能在同一计划中重复，否则会产生身份冲突。
* 每条读数 bundle 的 `caliber.extra.samples_per_pathway` 记录**这一条读数实际来自哪一行**：请求行索引与截断后 token 序列 SHA-256；编码标识为 `sha256:atlas-token-ids-json-v1`，序列是紧凑 ASCII JSON 整数数组。它提供内容口径与行序，不等同于语料原文、tokenizer 或训练数据的完整身份。缺了这一项，比较层的 `samples` 面没有事实可用 ⇒ `undetermined`（见下面比较口径那一条：所需字段缺失或为 null 就不带差值）。
* `atlas compute compare` 可以直接读取 `atlas.bundle/2`（裸对象或 worker 的 `bundle` 包装行），
 两条选择路线，取决于产物声明了什么：
 ① **module 轴读数**——output 参数选唯一的 `module` 轴标签（一维 f32/f64 读数，历史形式）；
 ② **按轴钉位**——bundle 声明了 `axis_of_dim` 时，用 `--left-select` / `--right-select`
 给出 `{"轴名": 标签}`，把**每一条轴**都钉住，剩下恰好一个元素；通路名必须与
 `meta.pathway`（或 `module` 轴标签）对上，缺轴、多余轴、标签不存在或不唯一都是用法错。
 钉住的标签进 `measurement_context.axis_selection`：同一个量的两个不同元素不是同一个观测，
 两侧钉到不同元素 ⇒ `incomparable` 并点名 `axis_selection`，要对照就显式
 `--vary-context '["axis_selection"]'`。没声明 `axis_of_dim` 的秩 ≥ 2 读数不接受按轴选择。
 计算输入走同一条规则：`meta.bundle_observation.select`（与 `path` / `module` 并列）。
* 计算输入还可以声明 `meta.bundle_observation.bind: "tensor"`：把**整份 L1 读数**解成嵌套数组
 进计算图（`f32` / `f64` 是数值，`i64` 是给 gather 用的词表下标），折叠由分发生成公式做 ——
 `{"op": "atlas.nll_mean", "args": [logits, target]}` 这一类节点在 Rust 的类型化计算图里
 把两份 L1 张量折成一个数，Python 侧不再折第二遍。`bind` 只认 `scalar`（默认）或 `tensor`，
 二者不能同时给（`bind=tensor` 再给 `select` 是用法错）；不认识的写法直接拒，不退化成默认。
 整份读数的 `shape` / `bind` 随 `bundle_source` 留进 lineage，可复算。
* 观测口径的 `quantity` 面读 `caliber.extra.quantity`（这条读数**观测的是哪个量**）：
 一个量的 L1 读数会分成多份 bundle（`logits` 与 `target` 各一份，key 不同），用 key 当量名
 会让多输入折叠的 `quantity` 面自己跟自己冲突 ⇒ 一律停在 `undetermined`。没声明的历史产物
 才回落到 bundle key。`target` 读数的单位是 `index`（词表下标），不是 `count`：写错会被
 `graph.unit_equality` 直接拒（不同单位不做隐式换算）。
 已知位置、调用、样本、设备等口径不同则 `incomparable`；相关字段缺失则 `undetermined`，两者都没有差值。旧产物只有计数而无样本身份时不能宣称样本一致。模型声明的 `weight_hash` 可能是权重采样摘要，跨产物同名引用仍须调用方提供独立身份见证；同名引用的见证值冲突按当前口径返回 `incomparable`，不把不同对象相减。统计结论还必须同时给出 `--reference`、`--uncertainty`、`--proof` 与 `--proof-input '{"argv":[…],"dataset":"…"}'`，缺一即自检拒绝。
* 明确要观察某些口径变化时，比较请求可用 `--vary-context '["eval_pos"]'`（JSON 字符串数组）声明变化维度，比较产物在 `relation.meta.vary_context` 保留声明及两侧原始口径。列出的字段两侧仍必须有事实；未列出的差异仍不可比。这是有条件的数值对照，不自动证明因果或机制。
* `atlas.observation_plan/1` 的计划项可显式指定 `invocation`，并无损保留未知执行参数；保留参数不代表执行器已经实现该参数。
* 历史算法名 `effective_rank` 实际计算每个输出向量坐标能量的 `exp(H(p))`，并非矩阵奇异值有效秩；新声明量名是 `repr.coordinate_energy_effective_count`。零向量的归一化分布未定义，报告缺失。
* 计划项取不到（`status != ready`、`computes` 不在契约表、该通路没有输出）⇒ 一行
 `{"error":{"type":"Missing","message":<原因>,"where":"measure <量> / <通路> (<模型>)",…}}`；
 **不补零、不产出空数组/空 bundle**。原因与计划项逐条对应（超过 10 条时折成一条汇总）。
* `plan.dropped` 里被预算截断的项 ⇒ 一行 `{"error":{"type":"Dropped",…}}`，截断必须看得见。
* 逐行前向失败 ⇒ `type="RowError"` 的 error 行，其它行照跑。
* 最后一行 `done`：`n_rows` = 成功前向的行数，`n_skipped` = `dropped` 项数，
 `n_errors` = 失败行数 + 取不到的计划项数。
* 同一 `quantity` 在计划里出现多个 `computes`/`estimator`/`scope`/`unit` ⇒ 整条请求报 `ValueError`
 （同一 key 不许混口径），不合并、不猜。
* 缺依赖（无 torch）⇒ 一行 `{"error":…}`，`message` 说明缺什么；不是 traceback 到 stdout。

**干预行（`op=intervene`）**：逐臂做切片级因果干预，回传**每条臂的 readout 读数**。

**权重级干预（`op=param_edit`）**：逐臂做确定性**参数编辑**（`zero` / `scale` / `set`
命名参数或 LoRA delta，可联合多个参数），回传每臂逐样本 `model.native_causal_loss`
L1 bundle（`param_edit.loss.<arm>`，`kind=vector`，`unit=nats`，轴 `sample`）。
请求：`model`、`cases`、`arms`（每臂 `id` + `edits:[{parameter, op, value?, start?, stop?}]`，
`parameter` 取自模型 `named_parameters()`）、`metric_inline_limit`（正整数，调用方资源声明，
无默认）、可选 `peft_paths`（按序合并）与 `adapter`（不合并、其参数可编辑）、`evidence_path`。
编辑由 `atlas_runtime.parameter_edit` 可逆施加并在退出时 digest 校验恢复；`caliber.extra.edits`
逐条记 `op / flat_range / before_digest / after_digest / changed`，块在 inline 限额内时经 IR
（`slice_norm` / `ratio`）求 `base_norm / delta_norm / relative_delta_norm`，超限 honest 记 `null`
（`metric_skipped`，不在 Python 里算）。缺参数 ⇒ `Missing` error 行、该臂不产读数、计入
`done.n_errors`，不从基线冒充；非法 op ⇒ `InvalidEdit`。编辑词表在
`protocol_tables.json` 的 `parameter_edit.operations`（数据，非代码名单）。Δ 与显著性是 L2，
由调用方经 IR 求值，worker 不算。`expert_schedule` 臂可选 `param_edit:{expert, metric_inline_limit,
edits}` 字段，在调度前向中复用同一编辑（无该字段则行为不变）。

`op=probe` 的均值类 bundle 在 `caliber.extra.samples_per_cell` 按展平单元索引记录实际参与该单元聚合的行；逐样本 bundle 在 `caliber.extra.sample` 记录本行。`op=intervene` 在每个读数 bundle 的 `samples_per_arm` 按臂记录参与该读数的行。样本条目包含行索引、`token_sha256` 与 `batch_sha256`。后者的算法标识为 `sha256:atlas-probe-batch-json-v1`：对键排序、紧凑 ASCII JSON 对象做 SHA-256；对象包含展平的 `input_ids`、`target_ids`、`positions`、`seg_ids` 以及 `seg_names`，未提供的可选张量记为 null。条件探针按每个结果的 condition 记录实际替换后的批次；无法关联条件的结果不编造样本。摘要不包含模型身份或探针配置，不能单独证明两个读数可比。旧 bundle 没有这些字段时保持缺失。
响应形状：三条 `{"bundle": …}`（`intervene.hit` / `intervene.nll` / `intervene.entropy`）
加最后一行 `done`；`kind = vector`，轴 `arm` 的 `labels` **第一位是 `baseline`**
（不带钩子的同口径参照），其余按请求顺序。

* `caliber` 与 `provenance` **来自 `ReadoutProbe` 自己**（`estimator`
 = `atlas_runtime.probes.readout`，`aggregation` = `mean_over_rows(mean_over_positions)`，
 `rowset` / `scope` / `model_hash` / `script` 不在这层改写）；`caliber.extra` 记
 `n_rows_requested` / `n_arms` / `n_arms_emitted` / `n_arms_noop` / `forward_cost`
 / `calibration_source` / `cut_tokens`，`meta.arms` 逐臂记 `spec` / `calibrated`
 / `rows_used` / `hook_hits`。**Δ 与显著性由算术层算，本行不折叠。**
* 需要标定的原语（`project_out` / `mean_ablate`，权威是
 `atlas_runtime.intervention.needs_calibration`）多付一次标定前向，成本计入 `forward_cost`。
* **失败是数据，不是缺席**：臂的模块名不在模型里 ⇒ 一条
 `{"error":{"type":"Missing", …}}`；钩子一次都没触发 ⇒ `type="InterventionNoop"`；
 某臂某量不是有限值或探针没产出该量 ⇒ `type="Missing"` / `type="NonFinite"`。
 这些臂**从轴里摘掉**（不产出该量的空 bundle，协议 §1.3.6），
 但**绝不**把基线读数抄给它们；`done.n_errors` 必须等于发出的 error 行数（不截断、不吞）。
* `done.n_rows` = 基线这条参照臂真正跑出来的行数；`n_skipped` 恒为 0（截断在 worker 里不可见）。
* 钩子一律在 `finally` 里移除——包括求值失败的那条路。

**抽头行（`op=capture`）**：执行 `atlas.capture.taps/1`（一次前向 + 显式切片 + 摘要）。
每个 tap 一行 `{"observe": …}`（`node` = tap id，`status` ∈
`observed` / `missing` / `error` / `needs_backend`；非 `observed` 必带 `reason` 且不带 `value`），
最后一行 `done`：`n_rows` = tap 数，**`n_errors` = 非 `observed` 的 tap 数**。
取不到模块 / 钩子没触发 / 摘要失败都如实写进逐 tap 结果，不伪造 `observed`；
`payload.mode` 为 `slice` / `full` 时另写 `sha256:` 摘要边车（`out` 目录）。

声明里的 `interventions` 是执行语义，不是展示开关：同一这次前向里，按 `order` 组合、
把干预真的送回网络（切片必须是被干预张量的视图，否则干预会死在副本里），
`when.phase` 只决定报出哪一个时刻的读数（`before` / `after_intervention`）；
每条结果用 `meta.phase` 与 `meta.interventions` 说明「这个数取自哪个时刻、这一处实际施加了哪些干预」。
非法声明在任何一次前向之前就被拒绝并给出原因，而不是先测再判：`target` 必须是声明里的 tap id、
`kind` 必须是执行器认识的、`order` 必填且不重复、`parallel_group` 成员必须可交换且目标一致
（`zero`+`replace` 不可交换 ⇒ 拒绝），要 `after_intervention` 却没有任何干预落在该 tap 上同样拒绝。

**未知 op**：仍返回明确拒绝的 `{"error": …}`（`message` 里列出**已实现**的 op 清单），
不执行、不静默忽略。

**值的编码**：`data_base64` = 原始 little-endian 字节（`numpy.tobytes()`）；`shape` = 逐维长度。
`dtype` 是**开放词表**：已知 `f32`/`f64`/`f16`/`bf16`/`i64`/`i32`/`u8`/`bool`（wire 上仍是裸字符串），
其他值原样保留。Rust 侧只解码自己认识且宽度确定的 dtype；不认识的 dtype **不猜宽度、不补 0**，
在模型空间诊断里报 `needs_backend`，等待后端提案。**不依赖 numpy**。

### 1.3 不变量（两侧都要守）

1. **同一行的多个 bundle 必须在同一个响应行里吗？** 否：一个 bundle 一行，按行序输出。
2. `key` 全局唯一且稳定（`inner.eff_rank` 这种带点的路径）。
3. `axes` 里每个轴的 `labels` 长度 == 值的该维长度（向量：labels 长度 == shape[0]）。
 秩 ≥ 2 时**轴数必须等于秩**，且两侧长度能一一配对：`axes` 在契约里是按轴名排序的映射，
 没有「第 i 条轴 = 第 i 维」这一信息，所以 `atlas check` 的 `bundle.axis_labels_match_shape`
 按「轴数 = 秩 + 长度多重集合相等」判（秩 1 时逐字退化成上面那句）。
 产物可以显式声明 `axis_of_dim`（`axis_of_dim[i]` 是 `value.shape[i]` 这一维的轴名）；
 声明存在时改为**逐维精确核对**（轴必须存在、不重复、标签数等于那一维）。两条等长轴
 （4 个位置 × 4 个特征）用多重集合分不出来，而按轴选元素必须分得出来 —— 所以
 秩 ≥ 2 的读数要按轴取一个元素，就得先声明 `axis_of_dim`，Atlas 不猜维序。
 计算文档这一侧同理：**载荷实际是几秩是实测的**。`graph.rs::json_rank` 按嵌套深度报秩，
 维数 ≥ 3 报 `Rank::Tensor(维数)`（以前这一档塌成 `Vector`，于是声明 `u[,,]` 的算子对着真的
 rank-3 载荷被报成「秩 1 数组」而拒收）。**声明的秩是下限**：标量 / 向量公式对更高秩载荷
 按元素提升且形状保持（见[用户公式测试](crates/atlas-compute/tests/user_formulas.rs)），低秩载荷满足不了高秩声明 —— 两侧都用同一份
 实测事实，不靠猜维序。
4. `caliber.n` = 参与聚合的位置/行数；`estimator` 必填（判据靠它拒绝不可比求值）。
 `Caliber` 的五个字段（`estimator` / `rowset` / `n` / `aggregation` / `scope`）与
 `Axis { name, labels }` 在 Rust 侧**都没有 `serde(default)`** —— 所以 Python 也不许补默认值：
 解码缺字段就报错点名（`atlas_runtime/contract/core.py`）。`n=0` 与「没声明 n」是两件事，
 后者不能读成前者（`atlas check` 另有 `bundle.caliber_n_at_least_one` 在产物侧拒 `n<1`）。
5. `provenance` 可省略，也可以只提供已知字段。填写 `script` 时写入实际复跑命令。
6. **没有数据就不产出这个 bundle**（不是产出全 NaN 的 bundle）。
7. NaN 只允许出现在"该单元确实没有值"的位置（如相邻层的最后一行）；**Inf 一律是 bug**。
8. **离散身份不参与聚合**：记录类量（如 `attnflow` 的边：`sample_id` / `layer` /
 `batch_index` / `query_position` / `key_position` / rank）按**样本逐份留存**，
 key 加 `@<sample_id>` 后缀（与 condition 探针的 `abl.*@<条件名>` 同一约定），
 `caliber.aggregation` 显式写成 `per_sample(...)`、`caliber.extra.n_samples` 记份数。
 把不同样本的记录按展平下标求均值会算出 1.5 这种**非整数身份**（哪条样本的哪条边
 不是可平均的量）⇒ 一律不允许。连续量（权重 / 掩码 / 捕获质量 / 截断质量）可聚合，
 但口径必须显式（`per_sample` / `per_condition` / `mean_over_rows(...)`），
 不许多样本混平均而不声明；top-k 未观测的名次记 NaN/-1/0，**不当成零概率**。
9. **一条量的单位只有一个来源：产出它的那份声明。** 折叠结果的单位取自公式声明的产出单位
 （`atlas formula list --json` 的 `ret`）；声明层（`atlas.declaration` 的 `observable.unit`）
 读同一份，不各自再写一张表（`atlas_runtime/decl_v3.py::_unit_of`，查不到就报错，不补 `scalar`）。
 熵、NLL、命中率、`exp(H)` 这类量在量纲分析与单位类型里是无量纲的（`log` 只给无量纲结果，
 `count_true/size` 的 `count` 相消），但它们的身份不是「随便一个无量纲数」：公式可以给
 无量纲结果**打具名标签**（`-> nat` / `-> nll` / `-> probability` / `-> count`，
 规则在 `crates/atlas-formula/src/check.rs::ascribe_dimensionless_tag`，
 四条件全满足才放行，且打完标签后 `nat` 与 `scalar` 仍互不相等）。
 `graph.unit_equality` 按标签核对输出端口，不同单位不做隐式换算。
 由此有一条会咬人的写法：**份额的分子必须与分母同单位**。`sum(x .* (label == s)) / sum(x)`
 的单位是 `flag`（分子多带一份掩码单位），声明成 `share` 会被类型检查当场拒；
 正确的份额写法是 `sum(where(label == s, x, 0)) / sum(x)`（`where` 的结果与 `x` 同单位）。
 按值分组本身不需要新语言：见 `atlas formula list` 里的 `segment_mean` / `segment_share`。
 `atlas_runtime/ir_eval.py` 因此**不再有 `scalar` 默认**：`out_unit` 留空时按
 `atlas formula list --json` 的结构化声明解析（`ret_form` 为 `named` 照用、`var` 由携带该变量的
 实参单位绑定、`expr` 没有唯一答案就要求显式声明）。解析规则住在 Rust（`crates/atlas-cli/src/
 formula.rs::unit_form`），Python 只转述声明，不解释量纲分析与单位类型。
10. **估计器的身份是定义摘要，不是名字**（§2.3 的生产者一侧）。求值结果必须能指回它用的是哪份
 数学：节点 `op` 解析到分发公式库里的定义时，结果 `meta` 带 `estimator_digest`（`sha256:`，
 由规范化算出）；解析不到就**不写这个键**，身份保持 `name_only`，比较结论最多 `undetermined`。
 口径生产者把同一个值写进 `caliber.extra.estimator_digest`（值取自 `atlas formula list --json`
 的 `digest`）；两条路径必须由同一个测试钉成同一个值
 （`crates/atlas-cli/tests/formula_signature_export.rs`）。名字相同而摘要不同 = 同名不同义，
 聚合器必须点名（`atlas_runtime/jobs.py::_merged_caliber` 的 `caliber_drift`），不许静默合成一个数。

---

## 2. 存储（Rust atlas-store）

内容寻址：`objects/<sha256[0:2]>/<sha256>` 存**不可变**字节。

```
<store_root>/
├── objects/aa/aa3f… # 不可变 blob（值、sidecar 都算 blob）
├── snapshots/<id>/manifest.json # 快照清单（引用 bundle 的 digest）
└── index/<id>.json # 便于列目录
```

* **值**与**sidecar**分开存：sidecar 里记 `value.digest`。
* 快照清单里的 `bundles` 是 `{key: digest}` 映射（**不是文件名**）⇒ 改名不破引用。
* 迁移：`schema` 字段决定迁移路径；旧格式（v1）由 Rust 侧的 `migrate` 函数处理，**不在 Python 侧写迁移**。

---

## 3. 校验（Rust atlas-check）

**三层闸**（照 archify 的实现，不是照它的 README）：

1. **契约层**：JSON Schema（由 `schemars` 从 `atlas-core` 的类型生成，**不手写 schema**）。
2. **语义 lint 层**：schema 表达不了的规则（阈值/几何/引用完整性）⇒ **每条规则一个负例**。
3. **产物反推层**：从**产物本身**重新算不变量（不采信生成时的中间状态）。

**消息是契约**：每条违规消息必须同时含
* **阈值**（如 `少于 8px`、`≤ 5`、`必须 ≥ 1`）
* **修法**（如 `把标签缩短`、`改用 lane/column 通道`）

**规则注册表**：`Rule { id, kind(artifact), threshold, remediation, check }`；
`atlas check --json` 输出 `{"ok":bool,"checks":[{"name","ok","details":[...]}]}`（机器可读）。

**唯一契约注册表**（`atlas-registry`）：core / prescribe / selfmeasure / ledger / space / backend / compute / observe 各自的 schema 表
合并成一张；`atlas schema` 与 `atlas check` 都只消费它。新增契约只改拥有它的 crate，入口不再维护第二张表。

`atlas schema --versions`（2026-11-02）把三个来源合成一张按 `(名称, 版本)` 寻址的表：
`current`（注册表当前版本）、`alias`（拥有该类型的 crate 仍承认的历史版本，如 `bundle/1`、
`declaration/3`）、`legacy`（已识别但没有 Rust 类型契约的旧格式，即 `LEGACY_IDS`）。
存在的理由：消费侧（Python 生成表）需要读写**特定版本**的产物，而 PY-7 不许它自写
`atlas.<名称>/<版本>` 字面量。名单仍然只在 Rust 声明一次——`atlas_runtime/contract/generated`
的 `ARTIFACT_IDS` / `artifact_id(名称, 版本)` 只是这张表的投影，查不到就 `KeyError`，
不拼字符串、不把未知折成当前版本。

**定义身份（2026-11-01，设计 §2.3 / §4 `normalize`）**：估计器与聚合口径的身份是**其 IR 定义规范化后的内容摘要**，
名字只作展示。契约面三件事：

| 契约 | 内容 |
|---|---|
| `atlas.normalize_request/1` | `normalize` 组件的输入端口：待规范化的 `.atlas` 定义文本、要选出的定义名、是否连同分发公式库一起算、追加的展示属性名 |
| `atlas.normalized_definition/1` | 产物：每条定义的规范形文本、`sha256:` 摘要、`@op` 展示名、被引用定义的摘要，以及**覆盖了哪条分发定义**（`shadowed`，不静默替换） |
| `caliber.extra` 的 `estimator_digest` / `aggregation_digest` / `estimator_definition` / `estimator_equivalences` | 摘要在 bundle 上的载体；判定规则在 `atlas_core::definition::estimator_admission` |
| 摘要的**两个生产者**（同一个值） | 求值器把执行的那条定义盖在结果上（`outputs[].meta.estimator_digest`，`crates/atlas-compute/src/evaluate/context.rs::definition_stamp`）；清单把它随签名发布（`atlas formula list --json` 的 `digest`，`crates/atlas-cli/src/formula.rs`）。`atlas_runtime/measure.py::estimator_digest` 走后者，Python 不算哈希 |

规范化规则（`atlas_formula::normalize`，摘要 = 规范形文本的 `sha256`，文本第一行写格式版本）：
展示名 / 形参名 / 命名轴名 / 单位变量名 / `let` 绑定名一律按位置改名，因此**换名字不改摘要**；
单位标签、秩、轴的槽位、数字、算子结构、`same_quantity` 与非展示属性**都改摘要**；
引用另一条定义时写成**被引者的摘要**（改被调公式会沿依赖链传上来）；
`@op` / `@family` / `@level` 只作路由与展示，调用方只能追加展示属性，不能缩小数学面。
名字相同但没有摘要 ⇒ 身份强度 `name_only` ⇒ 比较结论最多 `undetermined`（不判可比）。

**版本分派**：产物里的 `schema` 字段决定契约。`atlas.bundle/1` 与 `/2`、`atlas.snapshot/1` 与 `/2`
结构不同，必须按版本取对应 schema；`atlas.declaration/3` 是 `/4` 的子集，按 v4 契约校验。

**旧格式**：没有 Rust 类型契约的历史产物 id 逐个登记（`legacy:recognized`），只核对 `schema` 字段，
**明确标注字段级未校验**，不伪装成通过，也不因版本旧而拒绝。

**降级不崩，但也不冒充通过**：缺依赖或不认识的 kind 输出 `unverified`（契约层未执行），
不崩、不假装通过；`needs_backend` 是数据，不是失败。

---

## 3.1 内部空间 Unit / function / obligation

下表中的操作从公共组件目录调用。CLI 使用 `atlas component invoke` 或 `compose`，Agent 的 `invoke` 步骤与 MCP 的 `atlas_invoke` 读取同一目录。

| operation | 输入 | 输出 |
|---|---|---|
| `process.unit_evaluate` | `atlas.unit_evaluate_request/1` | `atlas.unit_result/1` |
| `process.unit_transport` | `atlas.unit_transport_request/1` | `atlas.unit_transport/1` |
| `process.unit_composition` | `atlas.unit_composition_request/1` | `atlas.unit_composition/1` |
| `process.function_candidates` | `atlas.function_candidates_request/1` | `atlas.function_candidates_result/1` |
| `process.obligation_status` | `atlas.obligation_ledger/1` + `atlas.value.string/1` | `atlas.obligation_report/1` |
| `process.obligation_gaps` | `atlas.obligation_ledger/1` | `atlas.obligation_report/1` |
| `process.obligation_dependency_graph` | `atlas.obligation_ledger/1` | `atlas.obligation_report/1` |
| `process.unit_trajectory` | `atlas.unit_trajectory_request/1` | `atlas.unit_trajectory/1` |

**`unit.evaluate`**：请求必须声明 `unit`、`observation_fn`（quantity/unit/estimator）、
逐实体 `signals` 与可选 `baseline`；每个 signal 带 value/unit/estimator/provenance。
单位或 estimator 不一致 → `undetermined`；非有限值 → `error`；缺 signal/baseline → `partial`；
未实现 estimator → `needs_backend`。`ok` 结果携带完整 `ValueIdentity`、`region` 与 response；
`bypass_undeclared=true` 永不报 `ok`。

**`unit.transport`**：只有 `validated` 映射可比较，`validation_refs` 与 `domain` 必须非空，
`from_unit/to_unit` 必须等于两侧 `UnitDecl.id`；result 必须与声明的 `unit_id/region/input_domain/history_window/pathway` 一致；来源必须是 `ok`、无 bypass、带 response。比较复用 `atlas-compute::compare::verdict`；不可比/未定不得带差值。

**`unit.composition`**：状态为 `composable / interface_mismatch / frame_mismatch /
bypass_unresolved / undetermined / error`；只有 `composable` 带 value。输出始终有
`unexplained_residual` 与 `warnings`；没有 total 时明确“残差未评估”，有 total 时必须有
`residual_tolerance`，超出容差 → `undetermined`。

**`function.candidates`**：分组方法 `response_direction / input_domain / region_overlap`
必须显式声明；未知方法 → `needs_backend`。候选只描述响应轮廓，`label` 不参与身份，
`locally_closed` 不是候选状态；非 ok unit result 保留在 `unexplained`。

**obligation**：`locally_closed` 必须满足 required evidence、verifier、无 unresolved /
unavailable authority，且依赖义务已闭合；`contradicted` 必须有 counterexample。
`status` 返回 declared 与 effective 两列，`gaps` 返回所有未闭合项，`dependency_graph`
返回 nodes/edges/roots/cycles；有环不报 `ok`。

**`unit.trajectory`**：按 unit 分成独立 series，保留每个 checkpoint/time 的 point、status、
reason 与 gap；结果**没有 total/score**。非 ok point 不得携带 value；重复 `(unit_id, at)` 直接拒绝。

**上游**：`atlas_runtime/unit_signals.py` 只从 `status=observed` 的
`atlas.capture.result/1` 提取摘要并保留 tap/frame/sequence/summary provenance；
`scripts/verify/unit_e2e_probe.py` 用模型 declaration 的 `role`/`layer` 选模块，不手写层路径。

**GGUF 参数后端**：`backends/gguf-parameter.json` + `python/backends/gguf_parameter_backend.py`。
`parameter.norm` / `vector.cos` 的 tensor 名来自 GGUF 索引与模型声明；当前 Python reader
不支持的量化类型（如 PTQ1_0 type 143）返回 `needs_backend`，不同 frame 的余弦返回 `error`。
从 GGUF 索引生成 `atlas.unit/1` 声明的入口见 [GGUF 单元实现](atlas_runtime/gguf_units.py)。

**检查规则**：`process.unit_result_consistent`、`process.unit_transport_consistent`、
`process.unit_composition_consistent`、`process.function_candidates_consistent`、
`process.function_candidate_consistent`、`process.explanation_obligation_consistent`、
`process.obligation_ledger_consistent`、`process.obligation_report_consistent`。

---

## 3.2 证据范围 envelope

这四项操作使用同一套组件调用接口和带类型的输入。

| operation | 输入 | 输出 |
|---|---|---|
| `envelope.assess` | `atlas.answerable_request/1` | `atlas.evidence_assessment/1` |
| `envelope.revalidate` | `atlas.revalidation_request/1` | `atlas.update_assessment/1` |
| `envelope.witness` | `atlas.witness_request/1` | `atlas.executable_witness/1` |
| `envelope.sensitivity` | `atlas.sensitivity_request/1` | `atlas.method_sensitivity/1` |

**判定必须自带可复算的输入**：四个输出产物各自内嵌产出它的那份请求（`request` 字段）。
第三层闸门（`envelope.assessment_consistency` / `update_consistency` / `witness_consistency` /
`sensitivity_consistency`）不采信产物自报的 `status`，而是用内嵌请求重跑 owning crate 的判定入口，
再逐字段比对记录的产物；记录无法从声明输入复现即为违规。缺 `request`、请求读不进契约
或声明本身不成立都判违规，不按通过处理。

请求自带 `schema` 与端口声明不同 ⇒ 结构化 `error` + unlock（`schema_mismatch`），
不由任何一侧猜哪份契约生效。

组件的 non-authorities 是契约的一部分：不执行模型、不测量、不证明统计充分性、
不发明阈值或数值界、不把 `no_witness` 升级成可识别性。

## 3.3 问题、能力、不确定性与来源组件的调用

通过 CLI 调用这些组件时，请求文件在 `operation` 字段中指定操作名，在 `inputs` 中提供带类型的输入绑定。

```bash
atlas component invoke <调用请求.json> --out <产物文件>
# op ∈ inquiry.define|plan|answer|refine、capability.negotiate|explain|route、
# uncertainty.declare|propagate|explain、provenance.resolve|witness|compare
```

- `atlas schema --list` 列出当前注册表中的请求与产物契约。Python 侧读取 `scripts/gen_python_contract.py` 从同一注册表生成的表。
- 外层调用状态与内层结论状态**分层保留**：`ready` 只表示 operation 跑通了，
 产物里的 `status` 才是认识论位置（`defined` / `partial` / `declared` / `combined` /
 `needs_backend` / `undetermined` / `unknown` / `incomparable`）。
- 缺事实/缺后端/数学不可识别三种未知各说各话，不折叠成一个状态，也不补零：
 `provenance.witness` 没有来源时**报错不出空身份**；`uncertainty.propagate` 一个分量都没声明时
 是 `undetermined`；`capability.negotiate` 什么都没声明时同样是 `undetermined`。
- 用 `atlas component catalog` 和 `atlas check --list-rules --json` 查看端口和规则。
 `scripts/component_matrix.py` 可将这些输出排成表。
- 组件接线的历史验证记录当前操作的输入格式与目录接线可查[目录测试](crates/atlas-assembly/tests/inquiry_final_catalog.rs)。

## 4. CLI

```
atlas schema [--kind <kind>|--list|--all --out dir|--versions] # 注册表驱动导出 schema
atlas check <artifact> [--kind <kind>] [--json] # 三层闸（版本分派 + legacy 识别）
atlas space check <space.json> [--json] # 模型空间 grounded 诊断
atlas flow validate --plan <plan.json> # atlas.plan/1 作业图校验
atlas selfmeasure inspect|plan|schema ... # 声明巡检 / 观测计划 / 契约导出
atlas tokens --vocab-size N --train FILE... --holdout FILE... # 词表覆盖（原 atlas-tokens）
atlas role compute # 配对效应聚合 + BH q（原 atlas-role）
atlas prescribe <fitness|ideal|ideal-traj|...> # 训练决策（阈值必须显式给出）
atlas store put <file>… | ls <snapshot> | show <snapshot>
atlas plan <spec> [--n] [--cut] # 作业图：哪些节点命中缓存
atlas report <snapshot> # 终端绑定
atlas worker --request '<json>' # 直接问 worker
atlas backend list|check|register|resolve|run … # 外部后端协议（manifest / exec）
atlas compute check|run <计算包.json> [--backend <id> --dir <目录>]
 # 算术 DAG（atlas.computation/1）
atlas query check <查询.json> [--json]
atlas query run <查询.json> [--out <结果.json>]
 # 部分绑定 → 解集（atlas.query/1）
atlas observe check|plan|explain|record <计划.json> …
 # 嵌入式观测（atlas.observation_graph/1）
atlas component catalog|define|invoke|compose|schema …
 # 组件目录、typed operation 路由与组合 DAG；
 # 操作由组件声明，CLI 不逐项实现
atlas capability graph|explain|impact|route|plan|run|discover|closure|crystallize|basis|audit …
 # 由目录、契约注册表与检查规则推导能力图；
 # closure/crystallize/basis 把当前 catalog 的操作面、
 # 版本与执行回执注入请求，产物自带可重放的请求面
atlas workspace [--root <目录>] [--port <端口>]
atlas agent research|live|create|queue|run|retry|show|list|pause|resume|result|serve|view …
atlas session open|append|show|revalidate|view …
 # 模型视图与显式会话：绑定、证据引用与未解变量；
 # CLI 构造 typed 输入并调用同一 session.* operation
atlas formula list|check <公式.atlas> [--json]
 # `check` 把这份源叠在分发库上编译；按**内容**
 # 去重 ⇒ 分发库自己的 `formulas/*.atlas` 也能
 # 直接 check，而同名改体仍按「重复定义」拒
 # 工程公式编译器：算子的数学定义是数据；
 # `--json` 除展示串外还给 `ret_form` /
 # `param_forms`（named|var|expr），
 # Python 侧按它决定产出单位，不猜单位变量；
 # 还给 `digest`（定义体的 `sha256:` 摘要），
 # 生产者据此给口径盖章，不自己算哈希
atlas response contrast <response.json> --space-a <id> --space-b <id> --tolerance X
 # 跨空间响应对照（零前向）
atlas model adapters|declare|profile|…
 # 模型运行时命名空间（执行在 Python 后端）
atlas explore <space.json> --model <spec> --budget N --seed N --min-marginal-gain X
```

`atlas plan` 生成 `atlas.plan/1`；校验它的是 `atlas flow validate`（同一个二进制，不是第二入口）。
所有阈值参数（`--coverage-floor` 等）**没有默认值**：不给就明确报用法错，不从代码里猜。

外部后端不属于 Atlas 核心：`atlas.backend/1` 只声明「谁能算什么」，
`atlas.backend_request/1` 说「要算什么」，`atlas.backend_result/1` 说「算出了什么」，
`atlas.backend_selection/1` 说「谁能接、谁不能接、为什么」。exec 协议是
stdin 一条请求 JSON、stdout 一条结果 JSON（日志走 stderr）；不支持的 transport
仍可解析，但调用时如实报 `needs_backend`。Atlas 不安装默认后端。
`transport.kind=internal` 表示算术在 Atlas 进程内执行（manifest 用 `handler` 指定已注册的
处理器）；它走同一套 resolve / 结果校验 / provenance，只是不 spawn 子进程。未注册的
handler 报 `error`，未实现的量报 `needs_backend`，不静默回落外部后端。
四类产物同时受 `atlas check` 管辖：契约层管字段形状，语义层直接复用
`atlas backend check` 的跨字段校验（规则 id `backend.*_semantic_contract`），
所以「status=ok 却没有 unit」在两道入口都会被拒绝。

`atlas.computation/1` 是算术层：请求粒度不是单个量名，而是**输入 + DAG + 测量身份输出**。
节点声明输出端口单位，输出声明 quantity / pathway / scope / unit / estimator 与可选
model / corpus / condition / variable 引用；校验保证 id 唯一、引用 ground、端口存在、
DAG 无环、输出单位等于端口单位。`atlas compute run` 产出 `atlas.computation_result/1`：
`ok` 必须带值带单位，非 `ok` 必须带原因且不得带值；整包状态由逐输出状态推出
（`error` > 全 `ok` > `partial` > `needs_backend` > `missing`）。内部不认识的 op 不判违规，
逐节点记 `needs_backend`，`provenance.needs_backend` 给出 node / op / reason / ports，
整包已保留，可原样交给外部执行器。

`atlas.computation_dispatch/1` 是内外协作的交换契约：它携带**完整**的
`atlas.computation/1`、内部已算出的逐节点端口值（`resolved`，外部可直接消费上游）、
`needs_backend` 清单与派发 provenance。`atlas compute run --backend <id> --dir <目录>`
把整包交给该 exec 后端（stdin 一条 dispatch、stdout 一条 `atlas.computation_result/1`，
日志走 stderr），再与内部结果合并：外部必须覆盖**每一条**声明输出（算不了写
`needs_backend`，不能省略）；内外都 `ok` 时逐值比对，不一致记 `error` 而不是静默采信任一方；
内部非 `ok`、外部 `ok` 时采用外部值；两侧都非 `ok` 时保留更具体原因
（`error` > `needs_backend` > `missing`）；整包状态始终由逐输出状态重新推出。
`--dispatch-out` 可在调用前落盘整包，外部失败时仍有可审计的输入。

`--backend auto` 用注册表里**真实声明的 capability** 选择执行器：先取内部结果中
非 `ok` 的输出，把每条测量身份翻译成 `atlas.backend_request/1`（quantity / pathway /
unit / model / corpus / 节点 params），再对每个 `transport=exec` 的后端逐一解析。
只有声明覆盖**全部**缺失输出的后端才算候选；恰好一个才执行，多个等价候选或没有候选
都报错并列出原因——Atlas 不替用户在等价能力间猜，也不把“能声明”当成“一定算得出”。
执行后仍按上面的合并规则核对，外部没覆盖的部分继续记 `needs_backend` 或 `missing`。

`atlas compute explain <计算包> [--dir <目录>] [--json]` 是同一套覆盖判定的只读视图：
不执行外部，逐条列出内部缺失输出、候选后端、被拒后端与原因，以及全覆盖后端集合。
它使用与 `--backend auto` 完全相同的 `atlas.backend_request/1` 匹配口径
（模型/语料引用会先从计算输入回填 uri / format / meta），因此“看”和“选”不会分叉。
三份契约同时受 `atlas check` 管辖（规则 id `computation.semantic_contract` /
`computation.result_semantic_contract` / `computation.dispatch_semantic_contract`）。

`atlas.query/1` 是“部分绑定 → 解集”的查询层，不要求模型 / 语料 / 变量同时存在：
computation 实际引用谁，谁才需要绑定；每个 input 默认按声明绑定，查询可把它改为
`domain`（有限候选）或 `free`（完全未知）。binding 候选要么是 `{uri, format}`
（例如不同语料文件），要么是 `{value, unit}`（内联数值），二者互斥，且必须与 input
的角色 / 单位相容。target 只约束输出（`eq` / `in_interval`），单位必须与输出声明一致。
target 的字段**没有默认值**，解释只有一份（`crates/atlas-compute/src/query.rs::QueryTarget::bounds`）：
`eq` 必给 `value` 与 ≥ 0 的 `tolerance`，`in_interval` 必给有限的 `low`/`high`（且 `low ≤ high`）；
缺字段或 op 不认识一律如实报错，不补 `0.0` / 不补 `±∞`、也不静默丢掉这条约束。
`limits.max_assignments` 必须显式给出；超出就截断并报 `truncated`，不静默扩大算力。

查询层只定义“怎么问、怎么报解集”，不保证模型侧算子已经存在：内部没有实现、
也没有已声明后端时，逐输出记 `needs_backend`，不得把自由坐标猜成点。
`atlas query run` 产出 `atlas.query_result/1`：逐输出给 `point`（唯一）/
`set`（有限多值，带 min/max）/ `region`（受 free 变量影响，不可枚举）/
`empty`（没有候选满足 target）/ `unknown`（该输出在候选上不可测）。
`identifiability` 逐绑定报告 remaining 与 identified；free 变量永远标 unbounded。
整包 status 由逐输出与覆盖情况推出（`error` > 全 point/set > `partial` >
`needs_backend` > `unknown` > `empty`）。没有 target 时，解集就是所有候选产生的
输出集合；“空 target”表示枚举现状，不是错误。`atlas query check` 复用 computation
校验并追加查询层语义，规则 id `query.semantic_contract` / `query.result_semantic_contract`。

`atlas.observation_graph/1` 是**嵌入式观测**的计划：一堆观测节点（op / target / phase /
capture / sampling / state / cost / outputs），由 Python 侧节点层按声明附着到已加载的
模型上。它与 `atlas.selfmeasure` 的 `atlas.observation_plan/1` **不是同一份契约**：
后者是「模型自报它能算什么」的计划项（quantity / pathway / computes），前者是
「这次要在哪个模块的哪个边界读什么」。两者各自拥有 kind 与 schema id，注册表里
`observation_plan` 仍归 selfmeasure，`observation_graph` 归 observe。

`atlas observe check` 跑结构 + 图闭包，规则 id
`observe.plan_semantic_contract`；`side` / `event` / `artifact` 端口是**合法 sink**，
无下游不算孤儿（这是与算术包 `graph.orphan_value` 的唯一实质差异）。
`atlas observe record` 把 worker 的 `{"observe":{…}}` 事件流两遍法处理：先逐行校验
并推整体状态（`pending` / `running` 不折叠成 `missing`），再流式写出
`atlas.observation/1`，规则 id `observe.record_semantic_contract`。

退出码：**0** 成功 / **1** 运行失败 / **2** 用法错。

### 4.1 能力图回路的传输（2026-11-10）

一次计算的计划、条件和结果可以保存成执行记录。多份记录中重复出现的路径可以提议为可复用组合。

| 契约 | 生成方式 | 使用方式 | 检查规则 |
|---|---|---|---|
| `atlas.shared_plan_receipt/1` | `atlas capability run --receipt`（唯一生产者：计划、结果、条件三者同源于一次执行） | `atlas capability crystallize --receipt` | `shared_plan.receipt_sound` |
| `atlas.capability_closure_request/1` → `atlas.capability_closure/1` | `atlas capability closure`（把当前 catalog 操作面与已持有 schema 注入请求） | `atlas check`、`capability explain` | `closure.fixpoint` |
| `atlas.plan_crystal_request/1` → `atlas.plan_crystal/1` | `atlas capability crystallize`（版本号取自当前 catalog） | 用户裁定 → `atlas component define` | `crystal.lineage` |
| `atlas.measurement_basis_request/1` → `atlas.measurement_basis/1` | `atlas capability basis`（operation `capability.basis`） | `atlas check`、下游计划 | `plan.basis_coverage` |

1. `crystallize` 先核对 `plan.id == result.id`、各步骤的结果、计划声明的根和非空条件。
 只用通过检查的记录统计路径出现次数。其余记录及原因列在 `meta.rejected_receipts`。
2. `component define` 检查并输出规范化定义。用户把定义放入 `ATLAS_COMPOSITIONS=<目录>` 后，
 `plan`、`closure`、`discover`、`audit` 和 `component catalog` 使用同一个加载后的目录。
 任一定义校验失败时返回错误。
3. `CompositionDefinition.typed_output` 指定返回哪一步的值及其类型。提供该声明时，`invoke` 返回该
 步骤的类型值，`provenance.steps` 保留各步骤的记录。省略声明时返回 `atlas.composition_result/1`。
 `crystal.lineage` 要求组合提案写明输出类型，规划器据此查找组合能生成的结果。

### 4.2 RSI 事件、触发提案与虚构模型编辑轴

RSI 闭环可发布 `atlas.rsi_event/1` 生命周期事件，事件包含种类、运行摘要、可选轮次、状态、精度、来源、权限与载荷摘要。当前事件覆盖债务盘点、因子收集/评分、虚拟编辑提案、共进化完成、跳跃评估、轮反馈及闭环完成。观察器只接收事件，不参与研究决策或执行。

`atlas.rsi_trigger_proposal/1` 绑定来源事件摘要、策略、理由及请求摘要，`authority` 固定为 `proposal`；它只表达待用户或外部执行器裁定的触发建议，不会自动启动下一轮或执行外部动作。`atlas check` 的 `rsi.trigger_proposal_authority` 拒绝任何其他权限值。

`atlas.virtual_axis_spec/1` 声明可编辑轴、类型（`enum` / `numeric` / `boolean`）、当前值、候选值、目标指标、比较符、成本及精度。`atlas.virtual_edit_proposal/1` 将一条候选值绑定到轴、亲本摘要、目标缺口与理由；候选本身不是已观测效果或采用回执。

F3 安慰剂轴使用 `atlas.placebo_axis/1`。`structural_zero`（V1）和 `weight_zero`（V2）不允许带容差；`resolution_bounded`（V3）必须声明有限正 `tolerance`，表示在声明分辨率下可忽略的影响，不能当作精确零。`atlas check` 的 `rsi.placebo_axis_consistent` 对该 kind/tolerance 配对执行上述约束。虚拟轴及安慰剂轴类型由递归契约注册表导出。

### 4.3 跨层递归轮次

`atlas recursion next <request.json>` 按内嵌 schema 分派，保留
`atlas.recursion_request/1` → `atlas.recursion_report/1`，并通过 Catalog 的
`recursion.next` 求值 `atlas.recursion_request/2` → `atlas.recursion_report/2`。
第二轮起，`--prior <previous-report.json>` 绑定上一轮完整报告。入口复算上一轮报告，
核对链 id、相邻轮次和 `prior_report == report_digest`，再从上一轮内嵌请求求本轮增益。
本轮报告内嵌上一轮状态，供 `recursion.round_sound_2` 独立复算本轮。

R3 消费 `capability.closure` 的结果，复用 `closure.fixpoint` 的检查核。
缺闭包时记录 `closure_missing` 并提出 `refresh_closure`。闭包前沿按预算截断和生产者缺口分别出提案。
轮次输出的动作保留为提案，由既有用户裁定和外部生产者完成。

---

## 5. 版本与同步（闸的一部分）

* 各 crate 的 `SCHEMA_*` 常量是格式版本；改类型必须改它。
* `Cargo.lock` 提交；`atlas schema` 生成的 schema 与类型**同源**（不许手改）。
* 新增契约必须同时登记 `SCHEMA_KINDS` / `SCHEMA_IDS` / `schema_of`，否则 `atlas check` 判为 `unverified`；
 注册表测试会守住 kind / id 的唯一性与可反查性。
* `PROTOCOL.md` 的版本 = `SCHEMA_PROTOCOL`。
