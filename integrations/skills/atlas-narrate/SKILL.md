---
name: atlas-narrate
description: "Atlas 结果的理解与呈现分工：Atlas 测算/规定/约束/递归，外部 agent 帮用户理解与决策，Atlas 自己的前端（workspace 桌面）负责动态过程的观察/分析/理解。agent 用 `atlas agent narrate <card.json> --evidence <receipt>` 把规定转述卡送进桌面时间线——宿主核对证据字节后才标记已验证。当用户问'这是什么意思''结果怎么看''为什么这么判'，或一次研究/检查/比较结束时使用。不手写 HTML，不自造样式。"
---

# Atlas 转述（narrate）

三方分工，各管各的门：

| 方 | 职责 | 落点 |
| --- | --- | --- |
| **Atlas** | 测算（操作目录）、规定（转述卡合同、schema、路线表）、约束（`atlas check`、P0–P4、三值逻辑、可比性）、递归（rsi 闭环） | 代码树 |
| **外部 agent** | 帮用户**理解与决策**：从 Agent 面取数、填规定转述卡、给决策依据和回执链接 | 本 skill + agent 判断 |
| **前端** | **观察、分析、理解动态过程**：`atlas workspace` 桌面按规定的样式渲染 token 流、层响应、机理卡与**转述卡** | `atlas-desktop` |

**约束模式的来源**是 archify 的做法（schema 规矩 + 渲染门 + 内容绑定真实数据），但它内建在 Atlas 自己的前端里，不是外部工具。动态过程（生成 → 观测 → 编辑 → 下一 token）只有动态前端能承载。

**怎么解释不由谁预先规定**：字段、样式、门由 Atlas 的转述卡合同定义；讲什么、怎么讲由 agent 按用户的问题判断。skill 只硬性约束三件事：**数据必须真、门必须过、语义不洗白**。

## 1. 数据必须真（反幻觉的核心）

- 转述卡的**每个数、每条结论必须能追溯到一次 Agent 面命令的真实输出**：`atlas agent result <id> --json`、`atlas check <产物> --json`、`atlas agent coverage --json`、驻留事件流、`ATLAS_WORK/agent/` 回执。
- 卡片必须带 `evidence_digest`（`sha256:<64hex>`）和 `conditions`（至少对象、测量语言、运行条件）。宿主只认证据字节：`atlas agent narrate <card.json> --evidence <回执/制品>` 会自己计算 SHA-256；匹配才置 `verified: true`，不提供证据则显示“未验证”。
- agent 不补数、不估数。缺数据就把 status 写 `needs_backend`、body 写缺什么、哪条命令能补。
- 每个数带条件：对象（哪个模型/标本）、测量语言、运行条件至少出现一次。

## 2. 门必须过

- 用 `atlas agent narrate <card.json> --evidence <证据文件> --json` 提交。宿主校验必填字段、`precision`/`status` 枚举、`conditions` 非空，以及硬矛盾（P3/P4 不能 `certified`）；非零退出就是没通过。
- Python 侧可用 `atlas_runtime/narration.py` 的 `build()` 构造同一合同，`narrate()` 调用上面的 Agent 面命令；不要绕过宿主直接改桌面或事件文件。
- 桌面渲染不出话：检查宿主是否运行、`atlas agent environment --json` 的 `interfaces.workspace.url`、证据摘要是否指向真实字节。

## 3. 语义不洗白（门不会替你查这个）

- `precision` 从证据本身取：P0/P1/P2 的卡才配“证明/认证”，P3 只能“提议/线索”，P4 只能“对照/验证”；`status` 用 `undetermined` 写“未定”、`needs_backend` 写“缺什么、补上能走到哪”。
- 不可比的数不并排：单位不同、条件不同的读数不进同一张卡（`graph.comparability` 拒绝的比较，转述也不许偷做）。
- 术语照 Atlas 检出中的 `docs/INTERPRETABILITY.md` 第 2 节（模型替身、认证等级、常驻会话、零效应带），不自造体例。

## 4. 卡片写法与触发

`build(subject, evidence_digest, precision, status, title, body, next_action=None, conditions=None)`：
- `subject`：这张卡解释什么（receipt / probe / edit / gap / comparison）；
- `title`：一句话结论；`body`：发生了什么、意味着什么、该查什么；`next`：用户可执行的下一步（如 `atlas check <回执.json>`）；
- `conditions`：对象、测量语言、运行条件等可核验字段；不要只写在正文里。

触发：用户问“这是什么意思 / 结果怎么看 / 为什么这么判 / 差多少 / 该选哪个”，或一次研究、检查、比较、修复结束且内容有结构 → 发卡。简短状态、纯命令输出 → 不发。动态过程一律走桌面转述卡；静态页面只用于用户明确要求的已完成研究说明。