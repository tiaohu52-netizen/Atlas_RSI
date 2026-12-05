# 循环模型驻留权重编辑与交接

## 循环交接与外部参考

在配置了循环出口的模型结构中（如在指定导出层合并残差流并回传至循环入口层），Atlas 可在该物理边界测量、替换并保存交接程序，同时保留单遍原有路径。通过本地 Hugging Face 常规入口加载的子模型可携带该程序，重载时分别核对张量指纹、程序标识及两种循环次数的完整输出。直接传递残差流新增 0 个参数；带系数的程序将交接系数登记为可寻址参数。

原生入口 `atlas agent research` 接受 `handoff` 请求，按调用方提供的真实 token 语料与两个面板条件负对数似然进行拟合。来源筛选、独立验证和同步缓存计时各有冻结协议，对已编程的模型还可从当前交接系数继续求解。

## 首次编辑和起始子模型

Atlas 将派生的子模型按标准 Hugging Face 本地 checkpoint 目录落盘，并采用写时复制或独立权重存储确保重载子目录得到的完整模型 SHA-256 与内存施加补丁后的状态严格一致。

工程目标是让提前循环出口更接近原模型最终循环出口（或按调用方声明的目标误差与每窗最大漂移上限约束内部读数），输入文本划分、拟合/校准/留出窗数与窗口 token 长度均由研究请求显式给出，正向与逆向补丁、权重摘要及父链均可独立重放核验。

```sh
atlas agent research research.json
atlas agent result <id> edit --value
```

## 从一个子模型继续改多个区域

研究任务中的 `internal.campaign` 接收起始子模型的完整指纹和相对原始模型的累计补丁。Worker 在同一模型实例上重放并核对指纹。以后每一轮都以当前权重求导，参照轨迹始终取自原始模型。这样可以分别回答“相对上一版还有多少收益”和“多轮累积使最后一遍偏移了多少”。

Atlas 从循环段不同深度的线性权重中，按实测梯度提名矩形区域，为它们求低秩方向。Worker 分别试写，测量第一遍和最后一遍出口的变化。`recursion.joint_step` 用这些测量组装的 Gram 矩阵，求解有漂移约束的局部二次问题，给出联合系数和最佳单方向对照。BF16 舍入和多个区域间的相互作用均可能使预测失准，采用前必须写入实际权重，重新测量。允许沿原始权重方向回退时，Atlas 可以收回上一轮的部分改动。

每轮用拟合和校准文件选择候选，随后只将一个冻结候选提交给该轮独立的新文件。通过才推进权重链。最终候选另用预先留出的文件，逐窗口检查最终出口漂移，并与起始子模型比较第一遍误差。深度分段撤销、反方向写入、起始与最终模型读数均随报告保存。另有 `loop_footprint` 可沿真实执行顺序逐层比较原始模型、起始子模型和冻结候选，记录每次访问的相对 L2 变化和受影响的输入位置数。

[续轮请求生成器](../examples/continue_loop_edit.py)按文件路径和全文 SHA-256 排除历史文件。它从上一份请求及报告继承模型身份，并用新的文件池划分各轮输入。文件池是 JSON 数组，每项含 `id`、`group`、`document_sha256`、`character_offset` 和原文 `text`。下例中，每个来源类别分配 4 个拟合文件、3 个校准文件、每轮 3 个独立文件和 16 个最终留出文件。成功续轮的正、逆补丁既可相对原始模型保存，也可直接应用在已落盘的上一版子模型上。

```sh
python examples/continue_loop_edit.py --prior-request prior.json --report report.json --pool unused-files.json --id loop-next --out next.json --max-regions 45 --rounds 4 --sizes 4 3 3 16 --lengths 96 160 256 384
atlas agent research next.json
```

如果一个联合方向在新的文件上超限，`campaign.recalibrate` 可以接收该候选的累计补丁和整模型指纹，由 Atlas 沿原始权重到该候选的方向重新求写入幅度。研究仍从已发布子模型出发，并将先前独立检查文件转为已知保护输入，按 `--ancestor-request` 排除已观察文本。

当一次幅度校准已取得完整读数、仍未接触独立检查和最终留出集时，可以复用实测候选。下面的命令向原生裁决组件提交已有读数，生成只含一项冻结比例的复算请求。执行该请求时，Worker 重新核对真实 BF16 块字节并测量保护窗口。[冻结已测候选的工具](../examples/select_measured_loop_scale.py)

```sh
python examples/select_measured_loop_scale.py --request calibration.json --report calibration-report.json --id frozen-scale --out frozen.json --receipt selection.json
atlas agent research frozen.json
```

额外做过逐层迁移检查的批次，续轮时将原始 Worker 任务和结果分别传给 `--transfer-request` 与 `--transfer-report`。生成器核对两份模型的身份、文件和原定阈值。迁移检查否决时，以前一份已发布的权重为续轮起点，已测文件转为保护输入。

对不同文件上的失效差异很大的联合编辑，`campaign.recalibrate.limiting_contexts` 接收已测保护窗口的 ID。Atlas 可先测各深度分组、再测各物理矩形的有限扰动，用 `recursion.joint_step` 重新求相对系数。已在高漂移文件上失败的试写提前结束，获准进入独立检查的试写必须完成整个已知保护集合的测量。

当重调既有区域仍然超限，`repair_gradients: true` 会在冻结候选的运行状态上，按保护文件最终出口误差的实际权重梯度为其他矩阵选区。求解器比较投影后的目标方向、降低漂移的方向及其联合写入。报告保留选中物理地址、保护梯度张成空间的数值秩、拟合矩阵与实际 BF16 试写读数。

## 核对隐状态代理

记录一遍与两遍循环的输出差异时，使用 `loop_distribution` 对同一位置读完整词表。输出头连接在循环后的层和最终归一化之后。已有权重研究可以保留原裁决，另用冻结输入检验隐状态距离能预测哪种输出变化。

## 外部参考与循环效率

`atlas agent research` 接受含 `id`、`goal`、`budget` 和 `efficiency` 的研究请求。`efficiency.selection` 与 `efficiency.audit` 各提供完整的外部语料研究输入，包括权重身份、已核验的编辑补丁、分词器和带 SHA-256 的 token 清单。两者指定同一模型与设备，审计时按来源行、父题、问题树、标准化指令与文档标识查重。`kernel_protocol`、`channel_protocol` 与 `timing_protocol` 给出候选和预算，可再给 `readout_protocol` 以求解同一份权重在两种循环次数下的校准。各步可通过持久任务的 `worker` 步骤或 MCP 单独接手。

外部 Parquet 语料可依据 `--protocol` 抽样、依据 `--model` 分词编码，并通过 `--verify-inputs` 从原文重建逐字节核验；CUDA 加速算子与 CPU/梯度路径均可按可用依赖运行。

参数账分别给出驻留元素、参数字节、每个输入位置的 FFN 稠密矩阵乘加数与实际物理层访问数。删减一个门控 FFN 通道，同时去掉 gate 与 up 的一行和 down 的一列。第二遍循环的贡献取同一外部目标在一遍与两遍下的平均损失之差；正值表示多走一遍提高了参考文本的概率。每个父题或文档是一个配对抽样单位。

若不同来源在单遍、双遍下的收益发生冲突，可在 `readout_protocol` 指定 `joint_panel_targets`。Atlas 用各来源和循环次数对同一个末端归一化参数的梯度组成小型 Gram 方程，测量实际写入存储精度后的候选，并淘汰在全部绝对损失上都被另一候选超过的方案。`fit_positions: "all"` 对每个拟合样本的全部目标求梯度，`gradient_chunk_positions` 只控制一次驻留的词表工作区，候选程序的实际字节随回执保存。

相同的冻结来源上再次审计另一子模型时，`previous_audit` 可引用已有回执。Atlas 核对来源和两份比较权重，在每个分层抽一个真实前缀、按两个循环次数重新前向。吻合才复用已记录的比较版本读数，新的子模型逐例执行。报告分别列出实际前向和复用读数。`channel_protocol.position_bins` 可将参考文本按相对位置分段，检验第二遍在开头、中段、末段分别提高多少目标概率。

指定新的 `destination` 可输出独立 HF 检查点。Atlas 在重载时核对实际权重，并在经过测量的 CUDA 环境中绑定已验证的路由算子。绑定范围限于本次装载的实例。就绪状态和执行计数记录在 `Loaded.meta.loop_execution`。实际算子与缓存计时协议

对任一效率回执运行 `atlas check 报告.json --kind loop_efficiency --json`，可从原始记录复算分组损失差、驻留参数差、缓存吞吐与算子裁决。检查点内的 `.atlas-compaction-program.json` 同时保存稀疏起始补丁与结构程序，可以在已核对的原始 checkpoint 上重放。逐例区间及额外的文件交叉核对见实验复算程序。

若粗粒度删减在个别来源上过量，`efficiency.width_protocol` 可给出原删减宽度的多个比例。Agent 固定已经学得的读出，按实际通道贡献恢复矩阵的行和列，比较较细宽度及恢复到原宽的对照。输出给出满足全部约定外部损失条件的最大实测减参量；均未满足时保留最小超额和各项实际损失。宽度选择口径

模型身份冻结后可给 `efficiency.confirmation` 一份新的 `study` 和 `protocol`。协议指定另一份已编辑检查点的路径与强摘要，导出回执提供最终子模型的路径与摘要。两个模型按普通入口分别加载，在新来源上对相同前缀和全部参考 token 计分；源单位排除范围随结果保存。对应的 `checkpoint_reference` 步骤也可直接比较两个已经在磁盘上的具名版本。`replay-confirmed.json` 给出八个步骤和独立的新导出目录。完整程序 · 冻结后的新语料口径
