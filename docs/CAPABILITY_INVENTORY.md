# 查询 Atlas 的能力、理论和数据

`worker_mode:<操作>/<模式>` 可按声明的具体条件调用原 Worker。`collection:<目录>` 可展开本地研究，`atlas capability artifacts` 可定位可复算的对象、内部类型成员和历史 Worker 读数。[实际端口、归档与计算示例](WORKER_DATAFLOW.md)

从 `atlas capability inventory` 查找目前的声明。它读取当前原生目录、注册类型、检查规则、公式编译器、
Worker 声明和后端清单。源码工作区的 `data/`、`fixtures/`、`atlas_runtime/data/` 也可查询。追加数据路径用
`--data <文件或目录>`。目录扫描只登记文件位置与可读的 JSON 标识，较大的 JSON 和其他格式保留文件记录。
由研究者选择的本地数据、外部后端注册目录和公式方法包可以处在任意位置。

```powershell
atlas capability inventory --kind worker --query partition
atlas capability inventory --kind projection
atlas capability explain schema:atlas.partition_law/1 --depth 4
atlas capability explain formula:routing_additive_null_formula
atlas capability explain quantity:corpus.line_count
```

`inventory` 返回条目的 `id`、类别、声明、调用入口和各来源的加载状态。常用前缀有 `operation:`、
`worker:`、`model:`、`projection:`、`formula:`、`operator:`、`backend:`、`backend_capability:`、`quantity:`、
`schema:` 和 `data:`。组件、检查规则和一级 CLI 分组也各有条目。`--query` 对 ID 和声明做文字匹配。
Worker 发现使用现有的探活协议。已安装 Worker 扩展可按入口点列出，扩展实现留待显式调用时加载。开放计算 provider 通过 `atlas.compute_providers` 注册，公共 `open_compute` Worker 操作提供 `inventory`、`resolve`、`invoke` 三种模式；解析结果区分 `resolved`、`missing`、`ambiguous` 与 `unavailable`。

`atlas capability explain projection:partition_odds` 给出 `forward_observe` 的请求和
`derive.sources.*.views` 的视图模板。填写模块、输入或输出以及实际张量位置，再提供投影参数和模型输入。
外部 `atlas.forward_projections` 入口点可以在所属发行包的 `.dist-info/atlas_forward_projections.json`
按入口点名登记 `output_schema`、输入和输出说明及 `required_options`。目录查询读取这些声明，实际投影时才
加载实现。

`explain` 的 `incoming` 和 `outgoing` 列出真实声明的直接关系。例如：

- `produces` / `consumes` 来自原生组件的端口或 Worker 的领域类型声明。
- `declares_value` 表示文件顶层声明了某个 `schema`。准备研究请求时仍须选择文件的实际值、校验并绑定到端口。
- `uses_formula` 来自编译器的算子声明与原生数学方法包的投影。原始公式签名只有数学类型，领域数据须由显式方法解释。
- `provides` 来自后端清单的量声明。选中具体 `backend_capability` 可查看单位、通路、对象选择器与必填参数。

`--depth N` 从条目向上游和下游展开类型连接，每跨一条边计一步。这些路径用于查找候选；
执行前需补齐所有必需端口和条件。已有类型化数据可交给 `atlas capability plan`，计划会列出缺失输入。
Worker 的领域端口也可生成 Agent 任务步骤。旧 Worker 操作与通用 JSON 返回仍可查到并显式调用。

现有的 `loop_capture` 读数可供 `loop_policy` 拟合策略，该策略再供 `loop_audit` 运行独立面板。
`measurement` 的完成回执提供与 `session_path` 文件完全相同的类型化会话。检查点导出明确登记写入效果。
部分方法的输出类型按请求模式变化，或只发出一组流式读数。`port_gap` 记录这些限制。

## 准备并回放一次调用

```powershell
atlas capability prepare worker:ping --write-request ping.json --out call.json
atlas worker --request-file ping.json
```

`prepare` 返回 `call.argv` 和适用时的 `call.request`。在请求模板补上 `call.missing` 所列的 JSON Pointer，
用 `--request <已填写的 JSON>` 更新报告。程序可用 `argv` 逐项传参来回放，路径和参数中的空格无需自行引用。
用 `--write-request` 写请求，报告默认输出到终端。若另用 `--out` 保存报告，请给它独立的文件名。CLI 在写入前解析路径别名。
可选端口、互斥条件、后端可用性和模型环境见 `declaration` 与 `call.conditions`。

- 原生操作生成 `atlas component invoke` 的类型化输入。输入可以是内联值，也可以是带内容摘要的对象。
- 公式生成 `atlas compute run` 的计算包。绑定实际值及其单位，必要时补算子要求的对象和坐标。
 可先运行 `atlas compute check`。已配置的 `ATLAS_MATH_METHODS` 会同时提供附加公式和领域方法。
- 后端生成 `atlas backend run` 的请求。使用 `atlas backend resolve` 先检查选择器是否接受本次输入。
- Worker 操作生成 `atlas worker --request-file`。驻留操作使用 `atlas agent live` 和可访问的任务根。
 模型 API 使用 `atlas model <命令> --json-file`，按相应方法补足输出路径。

## 从 Worker 声明连接真实端口

在实现该操作的 Worker 模块登记 `operation_ports`。输入键是原始请求中的顶层字段，每项声明精确的
`schema` 和 `required`。输出是完成行 `done.output.schema` 实际返回的类型。`operation_effect` 说明作用，
`operation_request` 记录固定请求字段，`operation_required` 可列出除此之外必须由调用方提供的请求字段。

```python
operation_ports = {
 "inputs": {"odds": {"schema": "atlas.partition_odds/1", "required": True}},
 "output": "atlas.partition_law/1",
}
operation_effect = "pure"
operation_required = []
```

当声明包含端口，`explain` 输出可放入 `atlas agent research` 请求的 `research_step`，用实际的
`inline`、`artifact` 或 `step` 绑定替换 `missing`。宿主用同一类型核对实际 Worker 完成回执。
研究预算、模型访问、驻留写入和外部执行由调用方显式提交。查询和准备调用只读取声明，写请求文件需要
调用方给出路径。

## 复算归档观测

`examples.reuse_shared_forward` 读取完成任务的 `attempts.json`，核对其中
`atlas.partition_law/1` 的 SHA-256，并将原始字节导入独立任务的存储目录。为该记录指定新的分组质量。
复算请求的前向预算是 0，分区响应由三项原生数学方法共同使用。验证记录保留实际前向数、实现的概率和
三项数值结果。

```powershell
python -B -m examples.reuse_shared_forward <已有任务目录> <新任务目录> --native `
 --tag replay-partition --probabilities '{"punct":0.32,"digits":0.17,"other":0.51}' `
 --tolerance 1e-11 --iterations 1500
```

`ATLAS_BIN` 指向带有 `agent derive` 的 Atlas 可执行文件。归档必须包含原始研究请求、完成回执和按摘要可读
的分区分布。回放适用于所归档的模型和观测条件。
