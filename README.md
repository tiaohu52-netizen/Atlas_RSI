# Atlas

[English](README_EN.md) | 简体中文

## 关于本项目

大家好，这是我涉足 AI 领域以来产出的最大的开源成果，涉及约 40 万行 Rust 代码，覆盖 LLM 的推理、训练过程，它以动态的模型内部为研究对象，通过测量与计算，精准剖析模型内部实际的计算和变化。极其适合用来研究模型内部架构和训练。它并非推理或训练框架，正也因此保持着纯净的计算能力，推荐被 Agent 调用，在推理和训练时进行实时计算。在设计过程中，大量地进行延迟和内存的压缩，所以不需要担心 Atlas 会对你的硬件压力造成过分的影响。

本项目已经天然实现实时的参数编辑能力，可以在生成时，直接修改参数，并看到模型的变化。适合对模型的内部表征进行研究。

另外，Atlas_RSI 中存在着一项特殊的成果：**虚构模型**。它可以视作一种试验场，能够让你以微乎其微的成本校验你的训练算子是否能带来真实的效应。

需要注意的是：Atlas_RSI 正处于早期，但它的纪律已经足以支撑大规模的计算和后续开发，欢迎大家实际体验并反馈。本项目对 PR 友好，并支持通过组件的形式进行单元式、零件式的开发，欢迎大家添加新的计算能力。

QQ 交流群：1129995914

Atlas 是一个本地模型研究环境。Windows 桌面端显示模型正在生成什么、哪些层有响应，以及一次权重编辑从哪个 token 开始生效。Atlas 自带的研究 Agent、Worker、命令行和 MCP 共用任务、模型会话和证据。

**文档入口是 Atlas 自己的 Agent 面**：路线、操作目录、契约与检查规则由系统自描述，是实时清单而非树内文档。开发叙事（实验历史、审查记录、状态快照）不在代码树内。

## 从这里开始

前置条件：Python ≥ 3.10、Rust ≥ 1.75、约 2 GiB 可用磁盘；Windows GNU 构建还需要 `dlltool`（可用 `--binutils` 指定）。先运行环境预检，缺什么会在构建前说明：

```sh
python -B scripts/preflight.py
```

| 步 | 做什么 | 命令 / 动作 | 你会看到什么 |
| --- | --- | --- | --- |
| 0 | 检查环境 | `python -B scripts/preflight.py` | 逐项 Python/Rust/磁盘/`ATLAS_WORK` 结果；缺失项在构建前暴露 |
| 1 | 拿到 `atlas` | 双击发行目录的 `atlas-desktop.exe`；或源码内 `python -B scripts/build_atlas.py --cold --out-dir .atlas-bin` | `.atlas-bin/` 出现 `atlas.exe` 与 `atlas-desktop.exe`；控制台只留摘要与失败尾部，全量明细在 `ATLAS_WORK/logs/` |
| 2 | 看版本与全部路线 | `atlas --version`；`atlas agent guide` | 版本号、核心研究路线、可靠性规则与 CLI/MCP 命令模板 |
| 3 | 打开观测窗 | `atlas workspace` | 时间线与层响应热图；还没有生成记录时为空 |
| 4 | 无模型先跑一次核验（需第 3 步的工作台运行中） | `atlas agent narrate fixtures/quickstart/card.json --evidence fixtures/quickstart/evidence.json --json` | 宿主核对证据字节后返回 `verified: true`，桌面时间线出现“已验证”转述卡 |
| 5 | 接入模型后跑第一个研究 | `atlas agent research --goal "注意力缓存误差上界"` | 任务回执：走了哪条计算路径、结论或具体缺什么输入 |
| 6 | 复核结论 | `atlas check <回执文件> --json` | 逐条规则的重放判定 |

没有模型或后端时也能先看能力面：`atlas check --list-rules --json`、`atlas component catalog`、`atlas capability doctor --json`。

日常开发省略 `--cold` 会复用热缓存；发行或最终验证再用 `--cold`。只想快速跑一层时用 `--test-profile fast`，core 档是当前声明口径。

### 按角色进入

- **研究者**：`atlas agent research --goal "<问题>"`，配合[核心科研能力](docs/RESEARCH_CAPABILITIES.md)与[协议](PROTOCOL.md)。
- **Agent 构建者**：从 `atlas agent coverage --json` 取实时目录，按 [integrations/README.md](integrations/README.md) 接 MCP 与技能。
- **观察者**：`atlas workspace` 看动态过程；无模型时先用第 4 步的 quickstart 卡验证叙述链路。

## 用 Atlas 自己的界面了解 Atlas

| 想知道 | 命令 |
| --- | --- |
| 核心路线、可靠性规则与命令模板 | `atlas agent guide --json` |
| 操作、公式、Worker、CLI、schema 的实时清单 | `atlas agent coverage --json` |
| 某个操作的输入输出与邻居 | `atlas capability explain <op> --json` |
| 从一个类型到另一个类型有哪些计算路径 | `atlas capability route --from <schema> --to <schema> --json` |
| 全部契约 schema | `atlas schema --list` |
| 全部检查规则 | `atlas check --list-rules --json` |
| 任务根、解释器、Worker 与后端 | `atlas agent environment --json` |

## 接入外部 Agent

- MCP 配置样例：[integrations/mcp/atlas.json](integrations/mcp/atlas.json)；把 `<ATLAS_TASK_ROOT>` 换成任务根，二进制不在 PATH 时把 `atlas` 换成绝对路径。
- 研究/叙述技能：`python -B scripts/install_agent_skills.py --target <agent 技能目录>`；技能不含绝对检出路径和手抄计数。
- 叙述卡：`atlas agent narrate <card.json> --evidence <回执或制品> --json`，宿主核对证据字节后才在桌面标记“已验证”。

## 树内文档

- [README_EN.md](README_EN.md) — English version
- [ATLAS.md](ATLAS.md) — 研究目标与不变量
- [PROTOCOL.md](PROTOCOL.md) — 请求与结果格式
- [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md) — 任务、驻留会话、桌面观测与发行运行
- [docs/INTERPRETABILITY.md](docs/INTERPRETABILITY.md) — 权威中英术语、复核链与怀疑者剧本
- [docs/RESEARCH_CAPABILITIES.md](docs/RESEARCH_CAPABILITIES.md) — 研究问题 → 操作与 schema 映射
- [docs/PR_REVIEW.md](docs/PR_REVIEW.md) — 提交前检查与设备适配
- [AGENTS.md](AGENTS.md) — 工作区约定
- [integrations/README.md](integrations/README.md) — MCP 与技能安装

许可见 [LICENSE](LICENSE)（Apache-2.0）；随包第三方组件见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
