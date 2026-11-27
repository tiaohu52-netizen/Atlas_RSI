# 训练参照、理想模型与理想轨迹

`atlas prescribe` 能从训练前的观测和语料构造参照，再比较不同训练检查点。完整参数可用
`atlas prescribe --help` 查看。

| 命令 | 输入 | 输出 |
| --- | --- | --- |
| `atlas prescribe profile` | 探针记录及对应 token 流 | 语料统计 `atlas.corpus_profile/1` |
| `atlas prescribe ideal` | 探针记录或语料画像、对应语料和基座身份 | 训练前的理想模型参照 `atlas.ideal/1` |
| `atlas prescribe ideal-traj` | token 流、模型和语料身份，可附探针记录 | 训练前的理想轨迹参照 `atlas.ideal_traj/1` |
| `atlas prescribe audit` | 理想轨迹、训练过程测量、原探针，可附理想模型 | 各检查点相对于训练前参照的报告 `atlas.audit/1` |

## 理想模型

`absolute` 用训练数据估计条件分布，现有实现使用 n-gram 和 stupid backoff。`class` 用起点处的
线性化算子子空间近似基座函数类内的最优拟合。两种参照随数据与基座定义，保存在训练起点。
`deviance.normalizer` 记录使用哪一种参照归一化。报告单列不可达目标和缺少的测量。

## 理想轨迹

早期设计把理想轨迹写成基座在可接受集合 `C` 上的条件分布 `p*(y) ∝ p_base(y) · 1[y ∈ C]`。
公共契约 `atlas.ideal_traj/1` 保存训练前的测量与可接受 token 的构造规则。该规则以训练语料的
n-gram 后继与观测 token 为输入。R0–R5 是比较范围，例如 token 命中、连续命中和按词频分层的读数。
提供原探针可填写其中的实测项。各档实际读数与缺项以返回的契约为准。

随后按同一模型、tokenizer、语料划分和目标位置收集 `atlas.traj_trace/1`，运行 `audit` 比较各
检查点。外部 LoRA 执行器可以在评估后持续写入读数。`atlas.traj_trace/1` 当前保存目标 token
的负对数概率、熵和命中记录。

## 随检查点重算的轨迹概率

标本实验用独立任务规则定义整条合格轨迹。在可枚举的任务上，可以计算当前检查点一次采样成功的概率、成功条件下的轨迹分布，以及给定生成前缀后的成功概率。[标本实验](SPECIMEN_LAB.md#随检查点更新的理想轨迹)

驻留模型研究通过组件 `prescribe.edit_study` 接收原始 token 流、冻结的 `atlas.ideal/1` 与 `atlas.ideal_traj/1` 参照，以及指定位置和目标的研究配方。`cooperate` 在当前权重下测量声明的有限续写集合，报告保存各条续写的对数概率、合格总概率的对数和用于比较的损失。固定参照与逐次实测在同一份 `atlas.cooperative_edit_report/1` 中可追溯。无法穷举的轨迹集合仍需覆盖率估计与误差界。[驻留研究的输入与计算](COOPERATIVE_EDITING.md#一轮计算怎样接起来)
