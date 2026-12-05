# Atlas 桌面与研究 Agent

## 观察模型

Windows 用户双击同目录的 `atlas-desktop.exe` 或运行 `atlas workspace`。原生窗口订阅本机模型宿主，初次打开不会加载模型。最近的观测会保存在任务根的 `dynamics/`。已打开的驻留会话、正在执行的任务和其他观察窗口都可以继续使用宿主。

沿时间线选择一次前向。侧栏显示实际 token ID、权重修订、设备、Worker 耗时以及可用的 logits。对启用了模块观测的会话，点选热图中的模块可查看其完整路径和最后一个输入位置的激活 RMS。横向比较同一模块随 token 的变化，也可切换到统一色阶比较各行；色阶选择不改变数值。只有真正测到的数据会着色。普通 `worker.generate` 通过运行中的同一宿主报告其可用 token 与 logit，单次生成的协议未提供模块读数。

空格切换跟随或定格，左右键逐帧，F2 切换会话；较小窗口可用 I 打开检查器。定格只固定光标。窗口关闭后，有驻留会话的宿主会继续运行；再次打开可看到后续读数。显示采用可定格的时间轴和选中对象的详情，设计参考了 [Rerun 时间轴](https://github.com/rerun-io/rerun/blob/main/docs/content/reference/viewer/timeline.md) 和 [Archify](https://github.com/tt-a1i/archify)。

## 驱动研究

自己的 Python 包可以用标准入口点提供研究函数。假设 `lab.readouts` 中有函数 `series(worker, request)`，返回某次观测的数列。在这个包的 `pyproject.toml` 登记如下。

```toml
[project.entry-points."atlas.worker_ops"]
"lab.series" = "lab.readouts:series"
```

把包安装到当前 Worker 使用的解释器后，以下对象可直接交给 `atlas agent research`。函数自行解释 `positions`。用 `atlas agent result curve read --value` 取得原始数列，用 `atlas agent show curve` 查看执行记录。

```json
{"id":"curve","goal":"读取所选位置的观测","budget":1,"steps":[
 {"id":"read","kind":"worker","request":{"op":"lab.series","positions":[2,7,11]}}
]}
```

若希望由 Atlas 选择路径，可把已知值和目标类型放在 `solve` 里。`ATLAS_MATH_METHODS` 和 `ATLAS_COMPOSITIONS` 提供的类型化方法与组合也进入该目录。Worker 函数可在显式步骤中运行并将结果交给后续计算。[完整接口](../PROTOCOL.md#自定义研究)

`atlas agent research` 的 `internal` 入口直接改驻留权重。调用方提供模型、互不重复的无标签文本、可写元素数、秩和漂移预算。Agent 从原模型读取各输入位置第一遍、最后一遍 loop 的隐状态，按实际梯度选择物理权重区域，试写后用同一实例复测。合格结果包含可重放的标准补丁和逆补丁。该入口只运行文本解码器到循环出口，生成位置始终为零。[驻留权重实测](LOOP_WEIGHT_EDITING.md)

已有外部参考 token 时，`atlas agent research` 的 `efficiency` 入口可选择物理 FFN 宽度、修正共享权重、核验独立来源并对真实缓存解码计时。调用方给出选择与审计语料和计算预算，Agent 按来源损失和实测速度选取候选；显式给出新的 `destination` 并分配相应步骤预算，还可再导出独立检查点。[计算与结果口径](LOOP_WEIGHT_EDITING.md#外部参考与循环效率)

`atlas agent research <研究.json>` 接收 `id`、`goal`、`budget` 和 `solve`。研究 Agent 按 `atlas.cooperation_request/1` 的具名输入和目标类型查找计算路径，实际结果和缺失条件写入 `capability.cooperate` 步骤。使用 `atlas agent coverage --json` 或 MCP 的 `atlas_catalog {"coverage":true}` 可查每类能力的入口和求解条件。

独立程序用 `atlas workspace --headless` 启动同一宿主，`atlas agent environment --json` 的 `interfaces.workspace.url` 给出本机接口。使用自选数据目录时，启动宿主、CLI 和 MCP 时指定同一个 `--root`，或设置相同的 `ATLAS_WORK`。

## 让外部 Agent 提交转述卡

外部 Agent 用 `atlas agent narrate <card.json> --evidence <回执或制品> --json` 提交理解层卡片。卡片包含 `subject`、`evidence_digest`（`sha256:<64hex>`）、`precision`（P0–P4）、`status`（certified/proposed/undetermined/needs_backend/observed/refuted/rejected）、`title`、`body`、`conditions`（至少对象、测量语言或运行条件）和可选的 `next`。宿主校验字段与层级矛盾（P3/P4 不能 `certified`），再自行计算证据文件的 SHA-256；只有匹配时才置 `verified: true`。省略 `--evidence` 的卡片仍会进入时间线，但显示“未验证”。`atlas_runtime/narration.py` 的 `build()`/`narrate()` 使用同一合同；手写 HTML 或直接改事件文件不属于这条路径。

## 由 Agent 求解编辑程序

`atlas agent evolve <轮次.json>` 和 MCP `atlas_task` 的 `evolve` 接受有明确起始模型边界、资源预算及每轮独立审计样本的研究。会话的 `cooperate` 可从注册组件取得 study，`adopt` 采用合格提案，`restore` 可在同一强指纹基座上重放已保存的矩形权重块。研究者可以对试算回执和补丁运行 `atlas check`。[协同参数编辑](COOPERATIVE_EDITING.md)

## 在生成途中编辑权重

1. 用 `open` 提交因果模型标识或本地目录、非空提示 token ID 和设备。宿主为此会话保持一个模型实例。为了观察特定模块，可在 `open` 加 `"observe":{"modules":["来自模型的实际模块路径"],"top_k":5}`。缺失的路径会报告错误，省略观测配置时仍可读到所选 token 的 logit。
2. 用 `parameters` 查具名参数并用 `step` 生成。对整张量或扁平半开区间 `[start,stop)` 可置零、缩放或赋值，多个切片可一次提交。正整数 `metric_inline_limit` 限制计算范数时送入公式引擎的元素数。
3. 用上一步实际的修订和位置提交 `edit`。写入成功后修订增加，旧 KV 失效。下一步保留已发出的 token，将现有前缀交给新权重重新前向，然后可继续增量解码。若并发请求抢先推进该边界，重新读取状态后再决定是否写入。
4. CLI、MCP 和任务步骤凭会话 ID 接续同一个模型。显式关闭会话或终止宿主会释放内存模型。协同编辑可在 `adopt` 时用 `save_patch: true` 保存本次实际写入的权重块，供同一基座重放。要在存储中派生不可变版本，使用下文的[原生模型接口](#编辑原生模型)。

CLI 使用 `atlas agent live <请求.json|->`，MCP 使用 `atlas_live`，工作台使用 `POST /api/live`。
下面的请求按顺序送给同一个宿主，把 `SESSION` 和参数名换成上一步实际返回的值。

```jsonl
{"action":"open","model":"hf:/path/to/local/model","input_ids":[1,4,5],"device":"cpu"}
{"action":"parameters","session":"SESSION"}
{"action":"step","session":"SESSION","expected_revision":0,"expected_position":0}
{"action":"edit","session":"SESSION","expected_revision":0,"expected_position":1,"edits":[{"parameter":"PARAMETER_FROM_MODEL","op":"scale","value":0.5}],"metric_inline_limit":256}
{"action":"step","session":"SESSION","expected_revision":1,"expected_position":1,"include_logits":true}
{"action":"close","session":"SESSION","expected_revision":1,"expected_position":2}
```

`position` 计数已经推进的 token 位置，排除提示。单独记录的 `emitted_tokens` 和 `reference_positions` 分别计数模型选择和调用方提供的 token。`effective_position: 1` 表示在第一和第二个位置之间生效。
`status` 可查询最新边界，`list` 列出可接手的会话。过期的修订或位置会被拒绝。单次多切片编辑出错会
恢复此前写入的块；无法确认恢复的会话会被释放。重试前读取当前状态。

`step.reference_token` 接受来自语料的实际下一个 token。Atlas 以当前完整输出分布计算该 token 的负对数似然，再将它加入前缀。`hash_logits: true` 同时保存完整词表的摘要。桌面观察窗在时间线上标出语料位置，检查器显示目标 NLL、交接程序和执行方式。

`handoff` 接受已测量的 `atlas.stream_handoff/1` 程序，按会话、位置及修订替换驻留循环的交接。`program: null` 恢复模型提供者的交接。重复安装相同程序保持当前修订。真实切换使旧缓存失效，下一个位置使用新程序重读完整前缀，随后恢复增量解码。零参数交接在改变执行程序的同时保留原权重链。研究程序和实际用法

在持久任务中，可以把 `kind: "live"` 和同样的 `request` 写成步骤。给 `edit`、`handoff`、
`step` 或 `close` 指定 `"after":"前一步的 id"`，运行器从该步的实际回执取会话及 token 边界。
例如先用 `status` 接手现有模型，再用 `{"id":"next","kind":"live","after":"at","request":{"action":"step"}}`
接续名为 `at` 的状态步骤。回执可用 `atlas agent result <任务> next --value` 导出。
宿主保留最近的动态帧。要长期复算一次实验，用任务步骤保存完整回执。

仓库自带一份 CPU [在线编辑任务](../fixtures/model_program/live-task.json)。它使用本机构造的两层
Llama，需要安装 Torch、Transformers 和 NumPy。保持工作台运行，在同一任务根执行以下命令。

```sh
atlas agent create fixtures/model_program/live-task.json
atlas agent run program:live
atlas agent result program:live edit --value
atlas agent result program:live next --value
```

## 供程序调用的 MCP 接口

在采用 `mcpServers` 配置的客户端中，将服务注册为 `atlas`。

```json
{
 "mcpServers": {
 "atlas": {
 "command": "atlas",
 "args": ["agent", "serve"]
 }
 }
}
```

如果客户端的 PATH 里没有 `atlas`，把 `command` 填成可执行文件的绝对路径。服务直接在 Atlas
进程内运行，计算目录、任务和检查随该可执行文件提供。使用同一工作目录和 `--root` 的客户端、
命令行和脚本可以接手相同的任务。[MCP 标准输入输出协议](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)

工具参数可由 `tools/list` 获取。`atlas_environment` 给出实际任务目录、存储路径、Worker 与
Python 的来源、MCP 入口和参数编程协议；相同清单也可用 `atlas agent environment --json` 读取。
其中 `parameter_programming.request_schema` 与 `step_schema` 是可直接用于生成参数和客户端校验的
完整 JSON Schema，不要求调用方另读源码。
`atlas_catalog` 按操作名或输出类型找可用计算，`atlas_schema` 返回请求格式。`atlas_invoke`
执行一次计算，`atlas_task` 发起研究、验证、创建、运行或读取持久任务，`atlas_check` 检查已有产物，
`atlas_live` 控制同一工作台持有的驻留会话。

## 声明式参数编程

环境清单中的 `parameter_programming` 描述声明式任务接口。`atlas.agent_task_request/1` 包含 `id`、`goal`、按执行尝试计数的 `budget`，以及 `invoke`、`worker` 或 `live` 步骤。组件步骤用 `invocation` 指定操作，输入可以绑定为 `inline`、`artifact`、`named`、`step`、`extract` 或 `missing`。一次具体的权重编辑另有 `atlas.model_edit_program/1`，记录所属模型版本上的目标张量地址与编辑请求。[原生模型编辑](#编辑原生模型)

以下程序只检查 Worker，不需要模型或第三方 Python 包：

```json
{
 "schema": "atlas.agent_task_request/1",
 "id": "runtime-check",
 "goal": "检查原生 Worker 环境",
 "budget": 1,
 "steps": [{
 "id": "ping",
 "kind": "worker",
 "actor": null,
 "reason": "验证独立发行环境",
 "request": {"id": "ping-1", "op": "ping", "request": {}},
 "options": {}
 }]
}
```

先验证，再创建和执行：

```sh
atlas agent validate program.json --json
atlas agent create program.json
atlas agent run runtime-check
atlas agent show runtime-check --json
```

`validate` 只解析目录并返回 `valid`、步骤摘要和逐项 `issues`，不创建任务目录、不执行计算、
不写产物。未知操作、缺失或多余输入、schema 不匹配、重复步骤和无效前序引用会在落盘前指出。
`create` 也执行同一套验证。MCP 使用 `atlas_task` 的 `action: "validate"`，`request` 为同一对象。

## 编辑原生模型

[BF16 标本任务](../fixtures/model_program/bf16-task.json)由 `atlas` 在 CPU 上创建模型、查看张量，
测量进入读出头的旧样本激活，然后执行秩一编辑并比较父子 logits 和目标概率。整个任务使用 Rust。

```sh
atlas agent validate fixtures/model_program/bf16-task.json --json
atlas agent create fixtures/model_program/bf16-task.json
atlas agent run program:bf16
atlas agent result program:bf16 edit --value
atlas agent result program:bf16 compare --value
```

MCP 用 `atlas_catalog` 的 `component: "model"` 查看模型操作，再把同一任务提交给 `atlas_task`。
CLI 用 `atlas component catalog --component model` 查看同一目录。`model.tensor` 根据指定版本和 key
返回 `atlas.model_tensor_ref/1`，可用 `step` 绑定到 `model.edit` 的 `target`，不用手填张量元数据。
编辑保存子版本并保留父版本；`edit.within_tolerance` 比较存储权重在保留输入上的累计漂移，旧任务的行为
则由 `compare` 逐样本报告。是否采用候选由调用方决定。

将 `edit` 步骤的 `atlas.model_edit_result/2` 回执交给 `atlas_check`，可重放同一地址上的编辑程序并核对候选字节。
CLI 用 `atlas check <回执.json> --store <原任务的存储目录>`，目录见 `atlas agent show <任务> --json` 的 `store`。
`model.scale_edit` 消费子版本（其内嵌编辑回执），按声明因子缩放 α 派生新候选；factor=0 是合法零候选，
负因子反向。派生候选复用原保留输入；是否采用由调用方决定。
`model.mutate` 按声明指令扰动已存编辑（逐编辑 α 缩放、追加秩一项；未知编辑 id 报错），
`model.crossover` 在声明断点重组同父版本、同一绑定地址的两个已存编辑程序。
`model.search` 把这些派生批量执行：从种子编辑按声明臂位生成兄弟候选，逐臂以种子为参照测合格轨迹
适应度，逐臂记录失败；报告不裁定赢家，调用方按测量结果决定采用哪个候选进入下一轮。


后续任务可用 `extract` 从编辑步骤返回的 `binding` 读取 `/model`，类型为 `atlas.model_ref/1`。
接手者使用同一个 `store`，通过 `model.inspect` 查看版本；续编前用 `model.tensor` 在该子版本上重新寻址，
如需保留输入则在子版本上重新测量。旧地址不能直接用来编辑新版本，即使该张量的字节没有变化。

[因果解码器任务](../fixtures/model_program/causal-task.json)从同一父态派生正、反两个候选，
用 `model.trajectory` 分别测它们在固定旧任务和新任务上的合格续写总概率。`config.kind` 可选择
`bf16_classifier` 或 `bf16_decoder`。解码器使用单头因果注意力、残差和可编辑的 BF16 权重，直接接收 token ID。
一份轨迹报告内，同一模型上的相同前缀共用一次前向。续写集合中的重复项只计一次，重叠前缀会被识别。

```sh
atlas agent create fixtures/model_program/causal-task.json
atlas agent run program:causal
atlas agent result program:causal positive-score --value
atlas agent result program:causal negative-score --value
```

对于单个本地 safetensors 文件，`model.import` 按张量原始字节建立版本，然后可用同一套 `model.inspect`、
`model.edit`、`atlas_check` 和 `model.export`。导出的 `path` 是存储中可直接读取的 safetensors 文件，
编辑以 F64、F32 和 BF16 矩阵为输入。外部文件只定义张量，执行其前向需要另有架构与模型后端。

## 让 Atlas 按目标查找计算

向 `atlas_task` 提交 `action: "create"`，其中 `request` 是 `atlas.agent_task_request/1`。
可在任务的 `solve` 中提供一个 `atlas.cooperation_request/1`。它包含已有的带类型的
`inputs`、所需结果类型 `targets`，以及 `max_solves` 和 `max_routes` 两项预算。
`mode: "discover"` 查找路径，`mode: "evaluate"` 还会执行可用路径。任务预算按执行尝试计数。

用 `atlas_task` 的 `run` 推进任务，`show` 查看进度，`result` 读取步骤 `capability.cooperate`。
选择 `part: "value"` 可直接取得报告交给 `atlas_check`。报告的 `routes` 记录每条路径是否取得结果。
任务完成表示报告已生成，目标是否算出以报告中的可用输出为准。

## 创建与查看

源码检出的 `fixtures/model_program/` 有完整任务示例。`create` 带 `--operation` 时，按组件目录将现有请求
绑定到该操作的单个输入端口，步骤名用操作名。多个输入或多步实验由任务 JSON 声明。

`run --background` 启动后台执行，`show` 查看进度。`atlas agent view` 打开原生模型动态窗口。
`result` 返回原始结果，`result --value --out <产物.json>` 导出已完成组件步骤的值，可以直接交给
`atlas check` 或下一项计算。

## 交接和补测

- `atlas component catalog` 列出可调用的组件操作。`queue <任务> <步骤.json>` 可随时增加后续步骤。
- `run` 按队列执行，遇到缺口或失败时返回。`--next` 执行一步，`--step <id>` 指定已排入队列的一步。
- `pause` 在当前步骤结束后停下。另一位调用方用同一任务目录执行 `show`、`resume` 和 `run`。
- `retry <任务> <步骤> --with <步骤.json>` 用补齐的请求重排同一步。省略 `--with` 会复用先前的请求。
 原结果仍可用 `result --attempt N` 读取。比较已成功步骤的另一种方案时，加入一个新步骤。
- 运行进程消失后，停在执行中的记录会变为 `interrupted`。每次开始执行占用一次预算。
 记录中的时长是墙钟时间，实际前向次数和误差见对应操作的输出。

## 请求与结果

任务的 `id`、`goal` 和 `budget` 由调用方声明。`workspace` 可选，默认是创建时的工作目录。
`store` 可选，默认使用 `ATLAS_STORE` 或任务根目录下的 `store`。创建时记录已选的数学方法包和组合目录。
任务目录优先使用 `--root`，其次使用 `ATLAS_WORK/agent`。源码检出使用项目的 `work/agent`，当前源码构建的 Windows 独立发行使用发行目录下的 `work/agent`。将 `ATLAS_WORK` 指向可写的数据盘目录即可迁移默认落盘位置。由 Atlas 启动的 Worker 使用所选工作区的 `tmp`，也可单独设置 `ATLAS_TMPDIR`。

步骤需要 `id` 和一种操作，可另填 `actor`、`reason` 记录由谁提出及理由。
`kind: "invoke"` 接受公共组件的 `invocation` 和可选的 `variant`。例如，以下绑定将前序成功步骤
`delta` 的差值传给 `explore.sign` 的 `delta` 端口。原始结果保持 `atlas.operation_result/1`。
成功的计算还会返回一份 `binding`，可交给使用相同 `store` 的其他任务。

```json
{"kind":"step","step":"delta","pointer":"","schema":"atlas.explore_delta/1"}
```

`kind: "worker"` 的 `request` 使用现有 [Worker 协议](../PROTOCOL.md)，`options` 可传
`device`、`rows` 等 Worker 参数。模型运行的原始 JSON 行和 Worker 日志会分别保存，
可用 `result` 和 `result --stderr` 读取。

外部程序用 `--json` 获取任务记录。对 `create`、`queue` 或 `retry --with` 传 `-` 可从标准输入读请求。
命令成功表示 Atlas 已处理请求。实验有没有得到可用结果，要看步骤状态和原始输出。
训练和源码改进提案的权限及适用条件见 [Atlas 宗旨](../ATLAS.md)。

运行外部模型的步骤使用调用方提供的模型、检查点和后端。`--python` 或 `ATLAS_PYTHON` 可显式
选择解释器，`--worker` 或 `ATLAS_WORKER` 可显式选择 Worker。发行模式读取当前可执行文件旁的 Atlas 资源。
源码模式读取 `ATLAS_ROOT` 或当前 Atlas 检出，并优先使用该检出自己的 `.venv`。
选定环境没有附带解释器时，使用系统 Python。Worker 内的 `ATLAS_BIN` 由当前 Atlas 设置，
因此模型测量中的 Rust 求值仍回到同一二进制，不依赖调用目录。

## 适配本机硬件与外部后端

研究目录可以与源码检出、发行目录和后端注册目录分开。需要共享任务与结果时，通过 `ATLAS_WORK` 或宿主的 `--root` 将相关调用指向同一任务根。外部后端可用 `--dir` 或 `ATLAS_BACKENDS` 选取注册目录。模型、输入和设备由各次请求指定。

### 先确认需要的能力

从要计算的量和可访问的模型输入出发。普通推理、读权重、观察激活、求梯度和驻留编辑各有执行条件。同一设备能跑前向时，其他操作仍需逐项确认。

```sh
atlas agent environment --json
atlas agent coverage --json
atlas backend list --json
```

第一条确认 Atlas 实际选用的 Python、Worker 和运行时目录。第二条查操作、端口和调用方式。第三条查看后端声明。MCP 中可用 `atlas_environment` 和 `atlas_catalog` 的 `{"coverage":true}` 读取前两项。

| 要适配的对象 | Atlas 入口 |
| --- | --- |
| 模型格式和模型可见性相同，换一块设备 | 在支持该参数的入口显式传 `--device` 或请求的 `device`，也可为 Worker 进程设置 `ATLAS_DEVICE`。 |
| 换模型格式，或需要新的权重、激活、编辑接口 | 用 `atlas.model_adapters` 发布 `ModelAdapter`，在目标解释器中安装包。 |
| 给已有量或执行路径接外部算子、推理服务或专用硬件 | 使用 `atlas.backend/1` 注册执行后端，按 quantity、pathway、unit 和输入选择器声明支持范围。 |
| 新增研究操作或循环算子 | 在同一解释器中经 `atlas.worker_ops` 或 `atlas.loop_operators` 扩展。 |
| 新增非线性、非结构性或结构性计算 provider | 经 `atlas.compute_providers` 发布统一 manifest，并用 `open_compute` Worker 操作解析和调用。 |

入口点与自定义操作示例见[自定义研究](../PROTOCOL.md#自定义研究)。`ModelAdapter` 接口位于源码的 `atlas_runtime/adapters/base.py`，发行版可在 `runtime/atlas_runtime/adapters/base.py` 查看。

新模型格式可以在独立的 Python 包中声明入口。适配器类声明自己认领的模型规格和装载方式，再通过实际模型确认能读取或改变哪些量。安装到 `ATLAS_PYTHON` 指向的环境后，重新启动 Worker 并用自己的模型规格试跑。

```toml
[project.entry-points."atlas.model_adapters"]
vendor_model = "atlas_vendor.model:VendorAdapter"
```

### 显式选择设备并试跑

为对应驱动和运行库选择独立的 Python 环境，把 `ATLAS_PYTHON` 设为该解释器绝对路径。可先把目标设备传给 Worker 做一次传输探活。创建 `ping.json`，写入 `{"id":"device-preflight","op":"ping","request":{}}`，然后运行 `atlas worker --request-file ping.json --device DEVICE`。将 `DEVICE` 替换为你选定的设备名。用 `done` 检查传输，用下一步真实算子检查设备。

对于 Torch 后端，在同一个解释器中运行下面的计算，并传入该运行库接受的设备名。输出会显示结果张量实际所在的设备和精度。

```sh
python -B -c "import sys, torch; d=sys.argv[1]; a=torch.ones((2, 2), device=d); y=a@a; print(torch.__version__, torch.version.cuda, getattr(torch.version, 'hip', None), y.device, y.dtype, y.cpu().tolist()); assert y.cpu().tolist()==[[2.0,2.0],[2.0,2.0]]" DEVICE
```

- NVIDIA CUDA 示例为 `cuda:0`。ROCm 版 PyTorch 也使用 `cuda:0` 设备命名，运行库身份可从 `torch.version.hip` 核对。[PyTorch HIP 设备语义](https://docs.pytorch.org/docs/main/notes/hip.html)
- Apple Metal 和 Intel GPU 分别以运行库提供的 `mps`、`xpu:0` 为起点，按实际算子和精度复验。[PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html) · [PyTorch XPU](https://docs.pytorch.org/docs/main/notes/get_start_xpu.html)
- DCU、NPU 或远程推理服务使用其已安装运行库所接受的设备名，或经外部执行后端接入。先拿到该运行库的实际设备读数，再做 Atlas 请求。

随后对目标 Atlas 操作运行同一最小模型、输入、输出坐标和精度设置，查看实际结果张量与执行回执。确认设备身份使用实际执行证据。用 CPU 或可信实现作配对参照，提前声明比较量与容差。显式设备缺失时保留原异常或结构化缺项。调用方允许回退时，记录原请求、缺失原因和回退后实际执行设备。

使用源码中的 PR 检查工具时，可以用 `scripts/pr_review.py --backend-only --backend-profile <配置.json>` 把同一条设备或后端复验保存成可重复执行的用例。

### 注册与验证外部后端

在实验目录准备 manifest 和一条匹配的请求。可参考发行目录的 `runtime/backends/python-file.json` 或源码检出的 `backends/python-file.json`。对外置程序，可在 manifest 中使用绝对可执行路径，或指定 `transport.cwd` 作为执行工作目录。运行时通过 stdin 发送一份请求，后端通过 stdout 返回一份结果 JSON，诊断日志走 stderr。外部可执行程序可直接由 manifest 的参数数组启动。新模型适配器或 Worker 操作则使用上一节的 Python 入口点。

```sh
atlas backend check manifest.json --json
atlas backend register manifest.json --dir local-backends
atlas backend resolve --dir local-backends --request request.json --backend BACKEND_ID --json
atlas backend run --dir local-backends --request request.json --backend BACKEND_ID --out result.json
atlas backend check result.json --json
atlas check result.json --json
```

`resolve` 给出匹配和缺项。真正运行后检查 `status`、`identity`、`unit` 与来源信息。某些缺项会以退出码 0 返回，应读取 JSON 的 `status`。`needs_backend` 携带缺少的能力，`missing` 携带缺少的输入。只有 `ok` 才能被下游作为该读数使用。

可在选定的实验目录用下面的已知量核对本机协议链。使用源码版时可设置 `ATLAS_ROOT` 选择源码检出。独立发行版从可执行程序旁的 `runtime/` 读取后端。创建五字节 UTF-8 文件 `probe.txt`（内容为 `Atlas`，无换行），将下列 JSON 存为 `request.json`。这里的模型 ID 只占请求的身份字段，本操作只读语料文件。

```json
{
 "schema": "atlas.backend_request/1",
 "quantity": "corpus.utf8_bytes",
 "pathway": "file",
 "unit": "count",
 "model": {"id": "corpus-only"},
 "corpus": {"id": "local-probe", "format": "text_utf8", "uri": "probe.txt"}
}
```

运行 `atlas backend run --request request.json --backend internal-file`，再以 `--backend python-file` 复跑。两次应得到 `status: ok`、`value: 5` 和 `unit: count`，身份分别对应所选后端。把请求中的量换成一个未声明的量，应得到有原因的 `needs_backend`。后端运行时依赖和模型能力应再用目标操作确认。

### 保存可以复核的证据

将源码提交和工作区状态、后端 manifest 及实现版本、OS／设备／驱动／运行库、实际设备和 dtype、模型或输入摘要、请求与结果文件、基准及容差一并记录。数值差异保留原读数。性能声明增加同机基线、预热、设备同步、样本数和波动范围。资源缺失时保存原因和可复跑命令。能解析、能运行、通过配对对照是逐级获得的证据。

## 独立发行目录

Windows 在同一 Cargo 配置下构建两个入口，然后选择含模型依赖的目标 Python 环境。以下命令从源码运行：

```powershell
python -B scripts/build_atlas.py --out-dir target/debug
python scripts/package_atlas.py --atlas-bin target/debug/atlas.exe --desktop-bin target/debug/atlas-desktop.exe --python-home .venv --model-ready --out work/dist/atlas-desktop
```

`scripts/build_atlas.py` 将本次 Cargo 编译中间文件放进工作盘上的独立临时目录，成功后发布可执行文件，构建失败也会释放该目录。`--test` 可在同一缓存里接着运行 Rust 测试。Windows GNU 构建可以通过 `--binutils <目录>` 指定一套完整的目标工具；其他构建可以继续使用自己的工具链环境。发行器把最终包保存在 `--out` 指定的位置。

`--model-ready` 收入目标解释器、标准库和其已安装的后端包，并在隔离环境中运行 CPU 模型探针。Windows venv 的基础解释器和该 venv 的第三方库分别取自各自位置。可用 `--headless` 只交付 Agent/CLI，省略模型选项则适合已有解释器或只做 Rust 计算的环境。默认发行使用独立文件副本。

Windows 模型环境的 Torch 还依赖微软 Visual C++ v14 x64 运行库。用 `--windows-crt <正式 CRT 目录>` 将相应 DLL 放到随包 `python.exe` 旁。本次 Windows CPU 发行包含 14.50.35719.0 的 9 个微软签名文件，Windows 自带的 UCRT 与 Win32 从操作系统加载。[微软的运行库部署说明](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files)

```text
atlas-desktop/
 atlas-desktop.exe
 atlas.exe
 package.json
 docs/AGENT_ENVIRONMENT.md
 docs/COOPERATIVE_EDITING.md
 examples/cooperative_edit.py
 examples/cooperative-tinystories.json
 runtime/
 python/atlas_worker.py
 atlas_runtime/
 backends/ patterns/ ir/ schemas/
 python-home/
```

`package.json` 的 `files` 提供文件摘要，`python` 记录解释器、已装发行库与实际验证过的能力，`direct_python_imports` 和 `caller_inputs` 列出条件依赖。随包 CPU 科学环境可包含 NumPy、Torch、Transformers、safetensors、SciPy、PEFT 和 jsonschema；使用其他安装环境时以该包的清单为准。模型权重、语料、设备驱动和选用的外部引擎由实验指定。导出特定 Archify 格式时需提供其 schema，桌面显示直接在本机窗口绘制。

将完整目录移到干净位置，可用以下命令核对所选运行时。随包解释器和 Worker 对应的 `source` 应为 `packaged`。

```sh
atlas agent environment --json
atlas agent coverage --json
atlas worker --request '{"id":"ping-1","op":"ping","request":{}}'
```

本文提到的 `fixtures/`、源码测试和项目总索引位于 Atlas 源码检出中。运行独立包可直接使用调用方自己的模型、请求 JSON 和数据。
