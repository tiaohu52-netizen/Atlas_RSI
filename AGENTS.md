# 在 Atlas 工作区开发

本文件所在的 `Atlas_RSI/` 是当前开发工作区。开始前读[项目约束](ATLAS.md)，运行 `atlas agent guide --json` 与 `atlas agent coverage --json` 了解能力面。
改请求、结果或接口前，再读[协议](PROTOCOL.md)。

## 实现约束

- 保持一个 `atlas` 命令入口。各组件定义自己的对象、输入与计算，通过公共目录和类型连接。 新增命令组以 `crates/atlas-cli/data/command_routes.json` 为 PR 入口：登记 + main.rs 分支即自动暴露为 `native.<组>` 目录操作，组件目录就是原生 agent 生态面。
- 能表达的量和问题继续保留。搜索预算决定这次可以执行多少，缺数据、缺后端或数学上不可识别时说明具体原因。
- 模型、数据、任务、硬件和阈值由请求、适配器或测量给出。具体操作缺少必要输入时说明所缺项。
- 研究方法决定结果的内容和形式。原生宿主保存执行记录，参照和误差可由需要它们的方法声明。显式模型编辑可生成子版本，也可作用于驻留会话的 token 边界；协同演化与符号标本亦作为一等研究对象进入同一实验流水线。外部重型训练调度仍由调用方与注册执行器按授权边界触发。
- 分别记录定义、登记、规则校验和运行证据。虚构模型按 F1/F2/F3 功能分层与 P0–P4 精度合同参与研究与校准，实测结论各自精确绑定所测对象、测量语言与运行条件。
- 桌面主视图读取模型自己产生的动态事件。缺失的模块观测留空，定格和回看不得推进或重置模型。
- 缺口先写明缺少哪个数据、参照或操作。已有组件可提供输入时补连接。语义无人负责时可定义组件，由目录发现。
- Rust 单元测试放在实现文件同级的 `tests.rs`。Python 测试放在 `tests/`。按改动涉及的接口验证并记录范围。
- `external/executors/` 与 `external/producers/` 保存由用户调用的外部工作。运行时不从这两处导入实现。
- 实验和模型资料保存在本地。提交、推送和清理历史按用户的明确指令执行。
- 原生构建前先运行 `python -B scripts/preflight.py`；日常开发省略 `--cold` 复用热缓存，发行/最终验证使用 `python -B scripts/build_atlas.py --cold`（Windows GNU 环境可通过 `--binutils <ATLAS_BINUTILS>` 指定 GNU 工具目录）。每轮构建结束释放本次编译和打包缓存；运行时与验证产物通过 `ATLAS_WORK` 写到源码树外部的独立目录，保持源码区干净。
- 能力发现与研究入口指引见树内技能 [integrations/skills/atlas-research/SKILL.md](integrations/skills/atlas-research/SKILL.md) 及 `atlas agent coverage --json`。可见性、复核链、整体用法与权威中英术语见[可解释性手册](docs/INTERPRETABILITY.md)；新概念先查该手册第 2 节，不自造体例。

## 文档维护

**解耦方向**：文档入口是 Agent 面（`atlas agent guide`、`atlas agent coverage --json`），路线与契约由系统自描述。树内文档收敛到发行集：`README`、`AGENTS`、`ATLAS`、`PROTOCOL` 与 `docs/` 的 AGENT_ENVIRONMENT、INTERPRETABILITY、RESEARCH_CAPABILITIES、PR_REVIEW；方法类手册只写代码现实与在库样例。实验记录、审查台账与工作文件不属于发行树，树内文件对它们零引用。
规范文档描述代码现实与在库样例，不复述实验历史；操作与计数以实时查询为准，不在文档手抄。本机实验产物（`work/`）不进树内文档；`scripts/check_doc_links.py --portable --check` 在提交前把关链接与本地产物引用。
第一次运行见 [README](README.md)，交接和重跑见[任务手册](docs/AGENT_ENVIRONMENT.md)。
提交前检查与设备适配见 [PR 审查与后端适配](docs/PR_REVIEW.md)。审查时读取本次变更的 JSON 报告，按受影响的执行入口补齐实测。
能力说明、代码位置和本机配置见[项目总索引](WORKSPACE_INDEX.md)，请求与结果格式见[协议](PROTOCOL.md)。
说明先写输入、输出和适用条件。引用文献时注明使用的是哪条公式、算法或实验方法。
