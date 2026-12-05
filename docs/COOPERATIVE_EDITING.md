# 驻留模型的协同参数编辑

Atlas 可以在同一个生成边界形成、比较和采用多个区域的联合编辑。把模型开在 `atlas workspace` 或 `atlas workspace --headless` 的任务根中，CLI、原生 Agent 和 MCP 可接手同一会话。桌面时间线分别展示试算和实际写入。

## 在自己的模型上运行一次

打开会话时提供模型、非空提示 token 和设备。需要用冻结参照或持久化编辑时，在 `open` 请求中声明正整数 `fingerprint_chunk_bytes`。Worker 在加载的实际模型上对具名参数、持久缓冲区和共享存储关系分块计算 SHA-256。分块大小是单次传输预算，同一基座在不同分块大小下具有相同身份。旧会话的适配器指纹仍有独立标识。

```json
{"action":"open","model":"hf:/path/to/checkpoint","input_ids":[1,4],"device":"cpu","fingerprint_chunk_bytes":1048576}
```

将请求传给 `atlas agent live <请求.json>`，或交给 MCP 的 `atlas_live`。正常生成后，用最新成功回执的 `session`、`revision` 和 `position` 确定试算边界。每个 `cooperate` 携带一份 `atlas.cooperative_edit_study/1`，回执中的 `cooperation` 是可单独核验的研究记录。合格时 `proposal` 给出候选摘要；`adopt` 提交该摘要，`save_patch:true` 同时保存可回放的权重块。修订只在写入成功时增加。后续 `step` 用新权重和已有 token 前缀继续生成。

Windows 发行目录附带一份可执行的准备程序与研究用例。将 TinyStories-1M 固定版本 `77f1b168e219585646439073245fe87e56b3023e` 的本地检查点路径传给它。按下例先打开 Atlas 窗口，再在另一个终端运行研究。输出目录须为新目录。研究程序只负责装配输入和收集回执，候选、决策和写入由 Atlas 执行。

```powershell
.\atlas-desktop.exe
.\runtime\python-home\python.exe -B .\examples\cooperative_edit.py --atlas .\atlas.exe --model <MODEL_DIR> --out <OUT_DIR>
```

例子使用自行编写的短语料，将拟合、开发比较和两轮独立审计划分为不同章节。末层两个区域的名字、矩形范围、目标、预算及容差都写在用例中。研究其他模型时，用模型自己的权重名、分词坐标和样本声明研究。[用例](../examples/cooperative-tinystories.json) · [检查点说明](https://huggingface.co/roneneldan/TinyStories-1M)

## 一轮计算怎样接起来

1. **固定数据和参照。** `prescribe.ideal_traj` 从带指纹的 token 流和训练章节生成可接受后继的规则。`prescribe.ideal` 可由同一份轨迹、基座与语料身份构造经验模型参照。`prescribe.edit_study` 读取 `recipe`、`stream`、`ideal`、`ideal_traj` 四个带类型的端口。它重算 ATLSTREAM1 的字节摘要，核对基座、分词器和切分，把每个位置的真实上下文与目标送入会话。拟合使用训练章节的标签或显式任务规则，冻结的理想参照只用于评价。
2. **锁定区域，取得隐状态。** 每个区域绑定到一个具名矩阵与行列半开区间。不同区域可以分属不同层，也可位于同一矩阵的互不相交部分。每个样本的 `position` 是最后一个条件 token 的零起始下标，此处的读数预测下一 token。保护探针采集运算实际收到的输入向量，保留调用次数和位置。时间线上的激活 RMS 适合回看；求编辑方向需要向量及其方向信息。
3. **从训练目标求候选。** Worker 从真实前向和局部导数取得可写块上的目标梯度。公共算子 `recursion.edit_direction` 在可写列内消去保护输入张成的方向，按声明的秩和相对截断值留下低秩因子。对线性层，这相当于让局部更新满足 `ΔW h ≈ 0`，其中 `h` 来自被保护的实测输入。数值误差、其他位置以及下游非线性都需要在真实模型上复测。可通过 `search.direction_operation` 指定具有相同类型契约的只读确定性生产者。
4. **实测联合效应。** `search.scales` 与 `max_order` 决定单区域和组合候选。每个候选按目标权重 dtype 舍入，在原模型上暂时写入、测量并恢复，计入模型调用。相同修订及条件内的多个目标共用前缀。对同一缩放的 A、B 和 A+B，Atlas 计算 `L(A+B) − L(A) − L(B) + L(base)`。交互读数保留位置和样本身份，符号随损失口径解释。
5. **比较并写入。** `recursion.edit_decision` 在验证面板上比较目标收益、全体加权损失、每个组的退化及每个保护样本的退化。通过这些条件的候选参与选择。独立审计只打开被选中的一个候选。拒绝产生无提案的回执。成功采用时重新核对会话边界、当前参数字节与已试算候选；保留已输出的 token，并在下一步重建 KV。

每份记录保存具体样本、目标口径、方向求解回执、各候选损失、选择条件、实际前向与反向次数。合格续写须互不为前缀。没有参照权重时，损失为 `−log Σ_y P(y | prefix)`。给定参照分布时，损失为 `−Σ_y r(y) log P(y | prefix)`。两者均由模型的全词表概率得到。经验理想模型的 `ideal_distribution` 只在冻结合格集合中有训练支持的后继上归一化。一段明确声明的多 token 续写可以直接作为 `observed` 或 `declared` 事件。区域保护和总体退化的结论只适用于所测样本及容差。

## 让 Atlas 自己执行多轮研究

`atlas agent evolve cycle.json` 与 MCP `atlas_task` 的 `evolve` 动作执行同一份 `atlas.cooperative_edit_cycle/1`。输入给定会话、起始修订和 token 位置、按顺序排列的 `rounds`、总 `max_forwards`、总 `max_backwards`。每轮可以直接提供 study，也可传入前一项研究从同一 store 导出的 `kind: "artifact"` 绑定。示例会生成可检查的 `reference-task.json` 和 `cycle.json`。

- 各轮共享固定验证面板、允许写入的区域、参照身份和验收条件。拟合方向在上一轮实际采用的模型上重算。区域、秩、目标事件、缩放及组合数量均受请求预算约束。
- 第一轮采用时固定原始面板读数。后续轮同时对当前父态和最初参照设限，防止多次小退化超过整个研究的容差。每轮审计使用新的目标与保护题，已打开的审计边不能进入后续拟合或选优。
- Agent 把每轮保存为 `trial-N` 与 `adopt-N`。一轮被拒绝后，该次写入被记录为跳过，后续轮次停止。运行时错误和中断也会停止，避免重放一次状态不明的写入。已采用的先前修订与回执仍可检查。`save_patches:true` 为每次成功采用保存可独立回放的补丁。
- 其他计算可以消费 `atlas.cooperative_edit_report/1`。在同一持久任务内，可以让 `cooperate.request.study` 引用已完成的 `invoke` 结果，也可以将试算报告作为后续组件的 `kind:"step"` 输入。数据边由实际类型相连。显式 `adopt` 或有预算的 `evolve` 拥有写入权限。

## 复算与恢复

本仓库附带一份固定的两轮研究。预训练 TinyStories-1M 在 18 个自编语境上开放两个 16 × 16 权重块。第一轮留出目标的损失下降 1.324 nat，最大保护退化为 0.047 nat。第二轮仍有 0.841 nat 的目标收益，最大保护退化为 0.478 nat，超过预先声明的 0.15 nat，研究停在修订 1。配置中的数据、比较指标和预算可用于复现。[实验输入](../examples/cooperative-tinystories.json)

`atlas check <报告.json> --json` 或 MCP `atlas_check` 可以检查已保存的协同研究报告及补丁。算术重放核对原始测量与判定之间的关系；原始隐状态、模型处的导数和路径概率来源于当时的 Worker 前向。独立验证模型行为需要在同一权重、分词和条件下重新执行。

`atlas.cooperative_patch/1` 保存选中矩形实际舍入后的字节、坐标、原字节摘要、完整基座指纹和父子更新链。`restore` 要求另一个已打开会话的强指纹、当前父链、起始字节及调用方声明的 `max_bytes` 匹配。按采用顺序重放补丁可在新进程复原权重。生成前缀、未采用草稿与运行中的任务由各自会话管理。

```json
{"action":"restore","session":"SESSION","expected_revision":0,"expected_position":1,"max_bytes":1048576,"patch":{"kind":"artifact","object":"PATCH_DIGEST","schema":"atlas.cooperative_patch/1"}}
```

上述简写适用于保存的 `kind:"live"` 任务步骤。单次 `atlas agent live` / `atlas_live` 请求填写实际补丁对象。零字节预算、损坏字节、错误父链、重复重放、权重别名和过期 token 边界都会返回具体原因。

## 可写权重范围与指标口径

当前可写后端处理有真实、连续、浮点矩阵权重的普通 Torch 线性层。共享或绑定权重、量化存储、分片或具有自定义 forward 语义的算子需要提供可验证的地址和执行适配器。全局指标覆盖调用方声明的样本总体。

本轮复用前缀与父态评估、限制局部梯度维数、复用相同区域的候选块。在通用驻留后端上，采用新的权重后会重算当前前缀。进一步复用某层的 KV 需要证明该缓存的所有上游依赖都未改变，并有足够中间状态重建受影响分支。

保护子空间的构造可对照 AlphaEdit；多低秩分支的 GPU 批处理可对照 Punica。[AlphaEdit](https://openreview.net/pdf/603d5074d070d2a044477e975703809626e3557e.pdf) · [Punica](https://proceedings.mlsys.org/paper_files/paper/2024/hash/054de805fcceb78a201f5e9d53c85908-Abstract-Conference.html)
