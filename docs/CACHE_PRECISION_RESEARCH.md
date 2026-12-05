# 后续查询未知时，怎样分配缓存精度

前缀写入缓存时，服务可能还不知道用户接下来会问什么。Atlas 在同一预算下实测不同压缩方案，寻找使排序反转的查询，计算已测来源比例变化带来的影响，再换一批前缀检验原先选中的方案。本次 CPU 研究使用构造注意力模型和独立预训练的 TinyStories-1M，完整比较每个给定后缀位置的下一 token 分布。[配方](../fixtures/specimen_lab/cache-query-workload.json) · [结果及原始回执摘要](../fixtures/specimen_lab/evidence/cache-query-transfer.json)

## 论文与可检验的问题

KVTuner 按层搜索 K/V 精度。MixKVQ 用 query 对 key 通道的重要性指导精度分配。PM-KVQ 讨论了短校准上下文向长推理过程迁移时的误差。KVzip 专门研究一份缓存服务多个未知查询。它们各自在特定模型、数据和算法上报告了效果。对一份给定缓存，已测方案在字节预算内的优势究竟能转移到哪些新查询，仍需针对模型和输入检验。[KVTuner，ICML 2025](https://proceedings.mlr.press/v267/li25dd.html) · [MixKVQ，ACL 2026](https://aclanthology.org/2026.acl-long.326/) · [PM-KVQ，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html) · [KVzip，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html)

## 从物理观测选择下一项实验

Agent 用普通模型入口加载检查点，对每个前缀做一次预填，读取真实返回的缓存槽、形状、精度与存储。每个候选都从独立的前缀副本开始，只改请求声明的槽、头或张量轴。内置编码器使用有符号对称网格，2 位对应三个有效码字。量化码按位打包，步长实际保存为 FP32，后续前向从这些值硬解码。报告分别计量整数、步长及保留张量的载荷。模型以原生浮点执行当前后缀，控制组在同一输入上核对浮点缓存与完整前向。时延、峰值内存和专用低精度核的吞吐需要另外测量。[干预实现](../atlas_runtime/cache_intervention.py)

对固定候选和来源，每条后缀先平均各位置的完整词表 KL，再在每个前缀内平均同来源后缀，最后平均前缀。记所得值为 `L(a,s)`。名义方案最小化声明来源比例下的平均损失。稳健方案最小化 `max_b max_p Σ_s p(s) [L(a,s) − L(b,s)]`，竞争者 b 使用相同预算，p 在声明的来源比例范围内。于是每个结论都有可重新代入的竞争者和来源比例。允许任意已知来源比例时，只需逐来源查找同预算最优值。若开放的是一个全新的查询机制，则需实际增加观测。[最小最大后悔的研究背景](https://proceedings.mlr.press/v178/agarwal22b.html) · [有限来源求解](../atlas_runtime/mixture_selection.py)

搜索先测单一坐标改变，再用已测邻居预报联合改变。它在允许的来源混合和剩余预算下安排下一次真实前向，并保留联合实测相对单坐标相加的残差。只有实测候选才进入最终比较。受预算限制时，报告公开已测数、可能组合数，以及审计是在全部已测状态中比较还是仅对照冻结的两个选择。模块、坐标划分、精度、来源、预算和可替换的实验 provider 均可由研究者给定。[搜索实现](../atlas_runtime/cache_policy_search.py) · [原生 Agent 操作](../python/worker_op_cache_policy_study.py)

## 解析标本与预训练模型

| 对象和留出条件 | 名义方案的最坏后悔，nat | 稳健方案的最坏后悔，nat | 实际比较范围 |
| --- | ---: | ---: | --- |
| 两个注意力头，12 个新前缀 | 0.20657 | 0.02376 | 9 种分配全部测完，比较其中预算可行者 |
| TinyStories，12 个新文档，32 token 前缀 | 0.01713 | 0.04103 | 50 个已测候选中的预算可行者 |
| TinyStories，另 12 个文档，80 token 前缀 | 0.20010 | 0.23039 | 同一批冻结候选在新长度上的可行者 |

标本用两个注意力头读不同的值坐标，让未来查询选择读取哪一个。名义比例为 98.5% 与 1.5%，对应的选择给两头分配 8/2 位，载荷占原缓存的 60.94%。稳健选择分配 4/4 位，占 59.38%。两类查询的独立解析 KL 为 `(s−t)tanh(s) + log(cosh(t)) − log(cosh(s))`，其中 s 和 t 是浮点与整数缓存的标量读数。解析计算与完整前向的最大偏差为 4.92×10⁻⁷ nat。加入一个同时查询两头差值的新后缀时，4/4 位的 KL 为 0.16844，8/2 位为 0.13135。在总体中混合两类单头查询，和在同一次前向里取两头之差，产生了可测的不同结果。[标本源码](../examples/cache_query_model.py)

预训练检查点实际返回 8 层、16 个 K/V 槽。每槽 3 种网格，共 43,046,721 种配置，本轮测了 50 种。8 个拟合文档上，两个入选方案均使用原缓存载荷的 21.875%，最坏后悔由 0.04219 降到 0.02447 nat。新文档上的排序反转。联合干预与单槽效果简单相加的最大差为 0.26823 nat。研究输入来自公开验证语料的固定字节切片，包括自然续文、前缀复述和独立文档后缀。表中后悔使用拟合时已登记的前两类来源，各类原始 KL、额外来源和配对区间见记录。[检查点](https://huggingface.co/roneneldan/TinyStories-1M) · [语料版本](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [逐面板记录](../fixtures/specimen_lab/evidence/cache-query-transfer.json)

## 采用前的独立确认

每个模型各预先登记 36 个新前缀及对应查询的摘要，从中无放回抽 20 个。对每个前缀，在两个冻结方案之间计算各自在已知来源混合上的最坏后悔。如果候选的最坏后悔比原方案大，就记一次退化。实测超预算另外记账。配方允许的退化比例为 30%，用超几何分布的精确整数尾和反演出有限总体的单侧 95% 上界。该覆盖率以固定总体、固定规则和独立选择的简单随机样本为条件。研究者可更换门槛或独立采用其他准则。[确认计算](../atlas_runtime/finite_policy_confirmation.py)

标本样本有 0/20 次退化，整组上界为 3/36，采用 4/4 位。预训练模型样本有 11/20 次退化，整组上界为 24/36，保留名义方案。原生任务先写下决定，再打开其余 16 个前缀。完整总体分别为 0/36 和 18/36，两个候选在对应总体内均未超预算。补集验证从原样本的逐位置观测复算决定，核对模型、缓存实验执行身份、面板与决定摘要。调用者仍能单独研究任何前缀。[独立核算程序](../examples/verify_cache_queries.py)

## 局部注意力与跨任务复用

固定实际查询、可见键与注意力尺度，令 d 为每个可见 key 的打分扰动。原始与改变后的注意力分布的总变差取半 L1 定义，严格上界为 `tanh((max d − min d)/4)`。上下文向量的 L2 变化可由原 value 集的直径上界乘以总变差，再加最大 value 误差界住。Worker 分块计算并向外舍入。TinyStories 首层第一个头的 4 个真实 query 上，上下文 L2 实测为 0.00396–0.01788，均落在各自的包络内。FP64 重放原生 FP32 上下文的最大绝对差为 1.77×10⁻⁸。输出投影及后续层改变的全词表 KL 由独立模型前向测量。[总变差不等式](https://arxiv.org/abs/2309.02413) · [含 Q、K、V 和原生上下文的可重放请求](../fixtures/specimen_lab/evidence/attention-cache-bound.json)

目标“注意力缓存误差上界”从一次实际 `attention_observe` 前向取得同一注意力调用的 Q、K、V、尺度、可见范围和查询头到 KV 头的映射。`attention_cache_bound` 校验模型修订、输入帧、事件和张量摘要，再做逐行计算。`attention_cache_bound_summary` 保留读数、界、掩码、公用研究对象以及各最大值的事件和坐标。零可见键的查询记为未定义。后端看不到注意力调用，或预算未留下所需读数时，结果保留相应缺口。[注意力读取](../python/worker_op_attention_observe.py) · [逐行计算](../atlas_runtime/attention_cache_study.py) · [结果汇总](../python/worker_op_attention_cache_bound_summary.py)

给定每个可见键的位移上限 `εK` 和每个可见值的位移上限 `εV`，柯西–施瓦茨不等式给出分数振幅上限 `2|scale|‖q‖₂εK`。取实测值包围盒的对角线 `D`，则 `TV ≤ tanh(|scale|‖q‖₂εK/2)`，上下文 `L2 ≤ D·TV_upper+εV`。单键行总变差为零。可用 `condition.key_l2_upper` 和 `condition.value_l2_upper` 代入数值，或保留实测系数供后续代入。条件保持查询、可见范围、尺度及加性偏置固定，结果位于单头输出投影前。[向外舍入](../atlas_runtime/attention_cache_bound_interval.py) · [独立极值与掩码复算](../atlas_runtime/tests/test_attention_cache_study.py)

默认对同一实测事件的 K/V 沿物理特征轴执行 Atlas 已有的 8 位对称 absmax 打包与解码，记录改变的元素数、载荷字节和解码摘要。输出标记 `reference_counterfactual`，适用于这个离线参照。`comparison.kind=symmetric_grid` 可换位宽和组宽，`conditional_only` 只计算条件界。`comparison.kind=decoded` 接受以 `event_id` 索引的解码前后对照。每个配对提交原事件 ID、两份解码张量的原始字节及来源，保存为 `provided_decoded_pair`。[编解码](../atlas_runtime/cache_intervention_quant.py) · [比较入口](../python/worker_op_attention_cache_bound.py)

Windows CPU 上，Qwen2.5‑0.5B BF16 对五个 token 的第 0 次注意力调用保留 20,480 B 的 Q/K/V 和原生头输出，覆盖 14 个查询头、2 个 KV 头、70 个查询行及 210 个因果可见对，三步分别使用 `[1,0,0]` 次模型前向。8 位参照的最大重放上下文 L2 差为 `0.21449996376439665`，行界最大为 `0.5316798959943189`，70 行都在各自界内。独立重放得到的 L2 差与报告最大相差 `2.71 × 10⁻¹⁶`。单独代入 `εK=0.02`、`εV=0.04` 得条件界最大 `0.1268286327731826`，其适用范围由所给半径决定。[工作流请求与报告结构](../python/worker_op_attention_cache_bound.py) · [相同计算的独立回归](../atlas_runtime/tests/test_attention_cache_study.py)

已经打开的原生会话可由 `worker.live_attention_observe` 提供相同类型。上下文需提供 `session`，可指定工作台所在的 `session_root`、整数 `boundary`（或 `version`）、`position`、`readout_revision`、模型和设备。省略位置或边界时先读取当前会话状态，再在原生宿主锁定的边界调用一次 `live.research`。它用该驻留实例与全部已发 token 重放一次前向，保留原权重、已发位置和会话预测。回执区分原生整数边界与实际储存状态的 SHA-256 修订。过期边界由原生宿主拒绝。这里证书覆盖重放中观察到的注意力调用及其可见范围。[数据源](../python/worker_op_live_attention_observe.py) · [驻留方法](../atlas_runtime/resident_methods/attention_observe.py) · [原生工作台回归](../integration/tests/test_live_attention_source.py)

用新构建的 `atlas agent research --goal 注意力缓存误差上界` 对唯一活动的 Qwen2.5‑0.5B 会话测试两次，由宿主选择会话。两轮分别读取原始权重和一次显式 V 投影置零后的权重。会话始终处于自然生成后的同一 token 位置，每轮四个步骤的实际前向次数为 `[1, 0, 0, 0]`。第一个注意力调用的 8 位离线参照上界由 `0.471540673596` 变为 `0.001875841320`，相应 L2 重放值由 `0.214499963764` 变为 `0.001875841320`。每轮研究前后的权重链和预测摘要相同，随后 `peek` 仍重用原预测。[双修订原生验收与独立复算](../fixtures/specimen_lab/evidence/native-live-attention-goal.json)

相同的来源选择操作也能研究权重量化。用上一轮留下的 132 份整数读出头和全新序列，4 个模型视图中有 2 个的冻结选择改变。独立留出上的经验最坏后悔分别由 0.00019388 降至 0.00001654 nat、由 0.00013641 降至 0.00007653 nat。各来源的配对区间与最坏后悔是不同的统计量，详细记录保留了分来源代价和事后最优值。[逐候选记录](../fixtures/specimen_lab/evidence/mixture-readout-transfer.json)

## 实验怎样改变了 Atlas

| 过去的假设 | 能区分正确与错误实现的观测 | 当前行为 |
| --- | --- | --- |
| 固定轴的长度就是已缓存 token 数 | 两种物理布局上旧读数分别为 3、3、3 和 1、1、1 | 优先读取缓存公开的长度。只有匿名张量时，先保留未知，再从两次已知前向的实际增长得到 5、6 |
| 输入词表的大小或一个同宽矩阵就能确定输出头 | BERT 类别 2 被追加成 token。另一个标本请求偏置 +2，却实际写成 +4 | 分开记录模型声明、形状候选与实际返回分数的模块访问。单次 +2 实测只作用于目标分数 |
| 设备决定整个检查点的精度 | 一个 GPT-2 检查点同时保存 BF16 权重与 FP32 归一化参数 | 原生入口保留全部 16 个参数的存储精度，对同一参考序列的损失与独立计算一致 |
| 只看常用 K/V 字段足以确认缓存相同 | 稀疏注意力的首选索引从 0 换成 1，旧指纹保持不变。旧私有图试算还会将父缓存步长从 0.25 改到 0.5 | 扫描可达状态、记录别名和未观测项。固定图遇到未绑定的可变状态时回到普通前向，父步长保持 0.25 |

同一底层存储中的参数也可能部分重叠。一次 NF4 实写中，旧路径改了受保护输出头的 8 个系数，当前实现改动 0 个。两个版本均改写了另外 12 个与保护范围不重叠的目标系数。修订过的固定图实现需要在对应 CUDA 设备上重新计时和认证。[前后运行读数](../fixtures/specimen_lab/evidence/model-interface-observations.json) · 原生入口和复算命令

原生公式库从 crate 的 `formulas/` 下递归发现 `.atlas` 文件，构建时嵌入二进制，并继续按依赖顺序和单位检查公式。研究者也可以随一次计算提供局部公式。新增的三个可复算表达式是来源混合下的成对后悔、由总变差和值误差换算的上下文包络，以及给定 query 范数时的打分振幅界。普通浮点求值和逐运算向外舍入的证书各有独立入口。[公式源](../crates/atlas-formula/formulas/cache/precision.atlas) · [原生目录与求值检查](../integration/tests/test_shipped_formula_sources.py)

## 在自己的工作目录复算

在项目根运行。两个输出目录需尚不存在。研究请求会把模型位置、已核对的面板摘要及步骤绑定写入本地任务。真实模型命令可以读取官方完整验证文件，本配方只取开头 131,072 字节并核对 SHA-256。

```sh
python -B -m examples.study_cache_queries fixtures/specimen_lab/cache-query-workload.json specimen work/query-run/specimen
python -B -m examples.study_cache_queries fixtures/specimen_lab/cache-query-workload.json language work/query-run/language --checkpoint <TinyStories检查点目录> --corpus <TinyStoriesV2-GPT4-valid.txt>
atlas agent research work/query-run/specimen/task.json
atlas agent research work/query-run/language/task.json
atlas agent show cache-queries-language
atlas agent result cache-queries-language verify --value
atlas worker --device cpu --request-file fixtures/specimen_lab/evidence/attention-cache-bound.json
```

要复算整个实验，可将两个任务每步的值分别导出为相应目录下的 `<步骤名>-report.json`，再执行 `python -B -m examples.verify_cache_queries <两个任务目录> <验证输出.json>`。验证器从逐位置 KL、组步长与码字字节重新计算，另用 SciPy 的超几何分布核对总体上界。只想研究某个独立问题时，可以直接调用 `worker.mixture_selection`、`worker.attention_cache_bound` 或 `worker.cache_policy_assessment`。旧报告可离线重判。需要实测旧冻结坐标且没有历史执行身份时，可显式传 `replay_unverified_implementation: true`。相同实现的证据状态会保持未验证。
