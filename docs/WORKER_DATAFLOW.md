# 从 Worker 的实际输入和历史结果继续研究

部分 Worker 没有固定输出端口，它们运行时读取的字段、分支产生的数据、对模型或磁盘的作用与下游用途由运行时清单给出。

本轮在原 76 项中核对出 33 项固定领域输出。其中 14 项声明纯计算、13 项读取、3 项写出、3 项修改状态。另外两项各自公布两个有区别的模式。剩余 41 项继续使用显式调用；它们运行后，带类型的完成回执和流式测量也可以进入归档查询。在读数端口登记之外，研究者仍需决定模型、材料、比较角色、阈值等科学条件。

领域计算能给出稳定产物时，目录发布其类型和消费方。原回执为通用 JSON 的方法可在固定请求里协商领域类型，旧脚本仍可使用自己的请求。一个 Worker 若包含多种研究，可分别公布各模式的固定条件、数据端口和效果。目录与规划器从同一份模式声明取数，运行仍交回原 Worker。规划器在执行前检查模式冲突，同类型的两个实验角色需要分别绑定。对读模型、试写、产出流或由调用方指定结果结构的操作，具体条件以运行时声明为准。

```powershell
atlas capability inventory --kind worker_mode --json
atlas capability explain worker_mode:quantization_study/audit --depth 2 --json
atlas capability prepare worker_mode:quantization_study/audit --json
```

## 直接复用 work 里的研究

`capability inventory --kind collection` 枚举当前研究根的一级目录和 JSON 文件。默认研究根与 Agent 共用，可用 `ATLAS_WORK` 或 `--work` 选择已有根。枚举集合只读名称，选中集合后再检查数据。源研究、模型和语料保留在原位置。

```powershell
atlas capability inventory --kind collection --json
atlas capability explain collection:worker-contracts-20261122 --json
atlas capability artifacts worker-contracts-20261122 --task bert-material-final --step observe-1 --members --schema atlas.expert_log_losses/1 --json
atlas capability artifacts cache-research-20261122 --file portability/native-response.jsonl --frames --key response_sweep.loss.native --json
```

`artifacts` 返回文件、类型和内容摘要。成功任务回执还带任务、步骤、尝试号；`--verify` 核对原对象，`--members` 可在已验证的通用回执中寻找自己声明类型的成员。`--frames` 可发现 NDJSON 中符合 Worker 协议的测量，保留行号、单位、JSON Pointer 和摘要。普通 JSON 在缺少领域标记时保留通用类型，仅在明确给定产品名时纳入推导。原始文件未带的度量语义须由研究方法解释。跨仓运行只读取本次采用的绑定；原有任务可继续按原路径复查。

例如在研究请求的 `derive` 中加入下面的查询即可提供损失面板。不需要拆开回执，不需要先把内容复制到目标任务的存储目录。

```json
{
 "archives": [{
 "collection": "worker-contracts-20261122/bert-final",
 "task": "bert-material-final",
 "step": "observe-1",
 "members": true,
 "schema": "atlas.expert_log_losses/1"
 }],
 "targets": ["atlas.prequential_report/1"],
 "limits": {"source_calls": 0}
}
```

当一个查询匹配多个不同的值，规划报告的 `archives.ambiguous` 会列出候选。可再指定步骤、文件、行号、对象摘要或成员地址。`max_entries`、`max_file_bytes`、`max_bytes` 限制扫描量，附带回执给出遗漏、不可用对象和预算情况；执行时重核摘要，防止使用在计划之后被替换的值。临时资源与来源路径都可以由研究者选择。

## 能继续追问什么

- 用冻结的条件预测读数替换决策问题。模型只负责给出明确位置上的类别分数。温度、真实目标及每个坐标所在材料由研究请求提供。一个面板随后可用于顺序预测、分别计算文档与材料损失差、求材料比例扰动下的最坏均值，或求足以翻转平均偏好的最小总变差。后一个问题通过另一套线性规划独立核对。[实测脚本](../examples/bert_material_reaudit.py)[换目标的归档计算](../examples/revisit_loss_panel.py)
- 从物理读数转到精确模型比较。仿射提取给出的左右表示可以供线性等价算法一起消费，保留不同角色、实测残差、可达秩和反例。状态响应库也能在零前向下供先验拟合、顺序干预以及原生数学汇总连续使用。
- 重算只发流式读数的旧实验。历史测量的完整 Bundle 保留数值、dtype、轴和单位，索引可以找到它并交给原生公式。一次数学续算可以完全脱离产生读数的模型。

在相同面板上，温度从 1 降到 0.75 时，两模型的平均损失均增加，但分材料的符号不同。下表是降温后减去降温前的每事件负对数似然，单位为 nat。每篇先平均两个事件，再对该材料的四篇文档等权平均。

| 检查点 | 故事 | 手册 | 代码 | 从三类等权起使两温度打平的最小总变差 |
| --- | ---: | ---: | ---: | --- |
| BERT-Tiny | −0.18910 | +0.02812 | +0.46829 | 0.155823，从代码转给故事 |
| ELECTRA Small Generator | +0.05683 | +0.04422 | −0.03102 | 0.265744，从故事转给代码 |

求临界值时，Atlas 从已完成任务的通用观测对象中定位到带类型的损失面板，重新计算材料差、搬运成本和达到阈值的权重分配。两项续算都在新的对象库中执行。独立线性规划直接优化三类材料的概率向量和它与等权参照的 L1 距离。[两模型的逐项数值与审查统计](../fixtures/specimen_lab/evidence/worker-dataflow.json)

两份新模型使用相同的故事、手册和程序材料，各四篇。每篇输入有 32 个词元位置，同时遮盖其中两个已知的非特殊 WordPiece，各模型产生 24 个条件事件。每份面板只做一次 Atlas 批量前向，独立复核另用一次标准 Transformers 前向。两模型的输入与遮盖位置逐项核对。该设计测量在固定上下文中对已知目标的对数损失；材料重加权的结论只涉及这些文档。[BERT-Tiny 检查点](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)[ELECTRA Small Generator 检查点](https://huggingface.co/google/electra-small-generator)
