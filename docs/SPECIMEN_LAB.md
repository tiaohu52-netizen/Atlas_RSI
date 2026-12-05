# 虚构模型

虚构模型是在声明测量语言与精度层级上构造、拟合或认证的一等模型对象，而非“仅供教学的玩具”。依据[功能分层与精度分级合同](FICTIONAL_MODEL_STRATA.md)，同一构造基础设施承担三类独立研究角色：**F1 等价代表元**（在声明语言上精确或认证等价于原模型，以其有效商维度代替原模型高昂前向）、**F2 透明标本**（自身几何、代数与动力学可被精确研究，直接产出定理级结构常数与定律）和 **F3 校准标准器**（在构造期锁死已知真值与 V1/V2 安慰剂维度，对测量仪器作确定性真伪检定）。它的规模只取决于测量语言的商空间与支撑，和原模型的名义参数量无关；它在 Atlas 中与其它模型走同一套装载、观测、算子变换、版本演化、保存与复算入口。两个在测量语言上等价的对象被同一条路径读成不同，就是该路径本身的缺陷，因而等价性自然导出对 Atlas 自身读数、编辑、恢复与解释一致性的可复算检验。

## 虚构模型的边界与算子

测量语言规定可以改变的输入坐标、读取的输出坐标和可以施加的干预。虚构模型代表在这段语言上与原模型等价的整类模型。算子是模型空间或函数空间到自身的映射，例如一步训练、一次权重编辑、量化，或对输入求导和求期望。

### 等价怎样成立

| 方式 | 条件 | 结论覆盖的范围 | 实现 |
| --- | --- | --- | --- |
| 穷尽测量 | 声明表面上的输入全部测到，参照复测一致 | 拟合模型在该表面每个输入上与原模型读数相等；多线性系数在完整立方体上唯一 | `specimens/active.py` |
| 内部细化 | 浮点坐标上加入切比雪夫基项 | 已测点相等；内部审计点的误差是否在容差内由审计裁定 | `specimens/numeric.py` |
| 区间包络 | 给出全域利普希茨常数 | 坐标盒内每一点的读数落在给出的区间内；没有给出常数时，斜率来自已测点，未测点需要另行验证 | `specimens/envelope.py`、`specimens/recursive.py` |
| 精确判定 | 两个有理数的线性状态表示使用相同的动作、输出和初态名 | 全部可达状态的输出相等即等价，否则给出动作序列作为反例；可达秩超过上限时记未定 | `linear_equivalence.py`、`specimens/linear_model.py` |
| 构造 | 研究者给出机制 | 变体之间的等价由推导给出，例如块展开保持 K/V；再在变体上观测 | `specimens/hf_kv_twins/`、`adapters/foundry.py` |

### 默认的测量语言

只给模型位置时，`atlas agent research` 从两份输入的差别坐标里取轴。只有 `input_ids` 输入的模型默认取 4 个词元位置，轴最多 5 条，读出默认 16 个数值，观测预算默认 24 次。开启 `screen_axes` 后，先在更大的轴池里做轴群筛选，轴池默认是预算位长的 4 倍。读出可以改为指定的输出路径、内部模块或指定位置的 token 对数概率。

参照需要复现。角点研究用容差判断两次参照读数是否一致，默认容差 `1e-6`；递归研究默认要求精确相等，可以声明读数单位下的容差。参照随访问历史变化时，改为比较固定输入下的轨迹。

### 规模

各表示的存量规模与口径统计声明本身是内容寻址的实验对象：大小随测量语言与表示种类变化，与原模型名义参数量无关。

### 哪些算子可以作用

一个算子可以作用在虚构模型上，条件是它在等价类上有定义：等价的两个模型经过这个算子之后，在目标语言上仍然等价。满足时，在小表示上算出的结果就是原模型的结果，不需要再回到原模型。不满足时，算子依赖了测量语言之外的结构，要把这部分结构纳入语言，或者把它表示出来。

| 算子 | 它依赖什么 | 语言需要覆盖什么 | 仓库里的实现 |
| --- | --- | --- | --- |
| 前向、取读出子集、重放 | 声明的输入坐标和读出 | 这些坐标 | `adapters/executable.py` |
| 交互系数、Shapley 值、Sobol 分解、符号诊断、反事实搜索 | 函数值 | 穷尽测量的表面 | `specimens/active.py`、`specimens/interpret.py`，闭式 |
| 区间界 | 函数值和利普希茨常数 | 坐标盒 | `specimens/envelope.py` |
| 低阶重拟合、坐标对称化、门控改写 | 函数值 | 已测点 | `specimens/hypotheses.py`，作为竞争假设 |
| 两个干预的交互项 | 四个读数 | 基线、两个单项和一个联合干预 | `composition.interaction` |
| 带数值参数的干预：权重编辑量、输入插值、模块控制量 | 参数到读数的响应 | 这些参数作为坐标 | `specimens/recursive.py`、`resident_research.py` |
| 有序动作 | 状态迁移 | 初态、动作和读出 | `linear_equivalence.py`、`specimens/linear_model.py` |
| 有限多线性表面与统一算子契约的判定、组合、迭代及最小测量边预言机 | 相对角点的探针读数或代数等价表示 | 目标域内实际读取的角点与输出（含跨格式路由与伙伴归因） | `specimens/operators.py`、`specimens/operator_contract.py`、`specimens/oracle.py`、Worker `specimen_operator`、`specimen_oracle` |
| 连续参数化多项式算子、约束商环消元、符号训练、桥接与交互归因 | 有理多项式、约束理想、多线性桥接或高阶交互信号 | 约束商环上的等价变换；样本位于声明域 | `specimens/polynomial.py`、`polynomial_operators.py`、`continuous_language.py`、`minimal_language.py`、`bridge.py`、`interactions.py`、Worker `specimen_polynomial_operator` |
| 连续非线性 DAG 捕获、仿射区间认证、区域分解、连续微分与局部组合 | 直线程有理/超越 DAG 与区域内分支路径 | 区域内部 (box, shadow) 合同与 P0/P1/P2/P3/P4 证据分级 | `examples/exact_graph.py`、`examples/affine.py`、`examples/regional_operators.py`、`specimens/evidence_levels.py` |
| 权重编辑：共享、展开、单副本、同步 | 参数及其共享关系 | 各个编辑状态 | `specimens/hf_kv_twins/`、`external/executors/specimen_weight_edit.py` |
| 训练：SFT、蒸馏、DPO、滚动条件分布、回放、零空间更新、量化感知训练 | 参数化 | 训练规则和检查点 | `external/executors/specimen_*.py`，在构造的模型上 |

最后一列是仓库里已有的实现，不是边界的定义。表外的算子只要满足等价保持条件（或显式扩展格式/后端声明），同样可以接入与运输。多线性角点表示与连续参数化多项式之间已由 `specimens/bridge.py` 双向桥接，并支持零前向符号梯度训练证书（`training_certificate`）；`specimens/idempotency.py` 与 Worker `specimen_bridge` 的 `idempotency_certificate` 模式进一步将**桥接往返恒等式**与**编辑算子幂等分类**（如投影、`clamp_corner` 精确覆写为幂等，权重缩放与梯度步为非幂等并附精确有理数反例见证 $T^2 - T$）纳入 P0 法律证书；在此之上，`specimens/transformer_hybrid.py`（`worker.specimen_transformer`）将 Token Embedding + Pre-RMSNorm + RoPE 多头注意力 + KV Cache + SwiGLU/Top-k 矢量 MoE 路由组合成统一可自回归微型 Transformer 混成替身，支持连续权重微扰对离散翻牌余量的 P1/P0 混成认证、同源四阶段生命周期演化（Pretrain -> SFT -> DPO -> INT8）与 Zipf 长尾分布对照，并通过 `atlas_runtime/live_probes.py`（`worker.live_probe` 与 `live.probe`）将 LEACE、ROME、LLM.int8() 与 Diff-Certification 直接挂载到真实模型会话的 token 边界；`specimens/revision.py` 支持亲本修订后的无拟合精确参数替换（carry-over）；`specimens/operator_contract.py` 统一封装跨格式运算的认证信封与能力路由。仅声明 `forward` 而未附带代数结构的函数表，可通过能力矩阵显式请求求值类操作，结构类操作则 fail-closed 指明所需参数化结构，而非模糊地"暂未实现"。

### 有限表面的算子实验室

Worker `specimen_operator` 把“算子能否从虚构模型运输到原模型”变成可执行判定。它接收两份 `atlas-multilinear-specimen-v1` 声明（内联对象或本地路径）、显式等价域、命名算子和步骤序列，不执行模型前向。

- `domain` 必须非空，用角点列表声明该角点的全部输出，或用 `{"mask": [...], "outputs": [...]}` 只声明部分输出。
- 算子的每个输出是一棵声明式多项式树：`const`、`probe`、`add`、`sub`、`mul`。`probe.mask` 相对当前求值角点翻转轴，因此空 mask 是恒等读数，单轴 mask 可表达有限差分。
- `steps` 接受算子名或 `{"operator": "名称", "repeat": 次数}`。每次迭代都重新检查实际依赖，并在上一步变换后的表面上求值。
- 判定先把等价域内的读数代入符号多项式。只有化简后每个目标角点都不再含非零域外变量项，才返回 `transportable`；因此域内恒零因子不会被误判为外部依赖。若有非零域外项，返回 `not_admissible`，列出 `missing_edges` 和含求值角点、相对探针、绝对缺边、代入后非零系数及已代入读数的见证。
- 源与替代模型在等价域上不一致时返回 `different`；点数、读出宽度、域边数、探针数、项数、次数、步数、系数/中间值位长或总算术量超限时返回 `budget_exceeded`，不静默缩小语义。
- 纯函数 `study` 保留上述状态供程序判定；公共 Worker 只把 `transportable` 包成 `done`。其余状态包成 `error`，完整报告放在 `error.report`，进程以非零状态退出，持久任务不会把失败研究记成 `Ready`。

算术使用有理数；JSON 浮点系数和常量按其精确二进制值解释。`result.equal` 只表示声明域上相等，`full_table_equal` 单独表示整张角点表是否相等。`specimens/operators.py` 实现有限布尔多线性表面的符号引擎，`specimens/polynomial_operators.py` 实现连续参数化多项式商环引擎；公共入口 `worker.specimen_operator` 与 `specimens/operator_contract.py` 已把两者统一到同一个能力声明与证书信封 `atlas-operator-certificate-v1` 下，并由 `specimens/bridge.py` 提供两类表示之间的精确无损往返转换。

```sh
ATLAS_PYTHON=.venv/Scripts/python.exe atlas worker --device cpu \
 --request-file fixtures/specimen_lab/specimen_operator_request.json
```

[请求示例](../fixtures/specimen_lab/specimen_operator_request.json) · 安全运输响应 · 缺边拒绝响应

### 连续参数化多项式算子实验室

Worker `specimen_polynomial_operator` 接收两份 `atlas-parametric-polynomial-specimen-v1` 声明。每个输出项是输入单项式乘以一个参数多项式；连续输入坐标和自由参数坐标进入同一个精确有理多项式环。`domain.constraints` 生成输入约束理想，源与替代模型相等当且仅当每个输出差在词法单项式序下模该理想的标准余式为零。约束可以表达 `x-y=0`、`x²-1=0` 等代数关系，不必逐个列举连续点。

- 点算子支持 `const`、`var`、`probe`、`coefficient`、`add`、`sub`、`mul`、`pow`。`probe` 读取当前迭代的输出，步骤支持命名算子和重复迭代。
- `derivative`、`translate`、有限加权 `average` 和解析区间 `average` 都精确执行。平均会真正消去被平均变量的指数，有限平均代入样本并除以总权重，均匀平均使用有理端点上的单项式矩。
- 微分、平移和平均还须把每个生成元映射回原理想。否则返回 `not_admissible`，给出具体约束及变换后的非零余式；点算术和参数无关的约束不需要额外测量边。
- `coefficient_map` 在标准输入单项式上编辑参数多项式，可引用其他系数和参数；不同约束等价声明先规范化，再执行同一编辑。
- `gradient_step` 对声明样本计算加权平方误差，对每个标准输入单项式的系数分别求偏导并更新 `c ← c - learning_rate * gradient`。样本违反输入约束时返回 `sample_outside_domain`。重复步骤给出精确参数化训练轨迹。
- `different` 保留输出序号、精确差多项式及可用见证点；`budget_exceeded` 覆盖变量、宽度、点数、约束、项数、次数、步数、样本、系数位长、总算计量、Groebner 基和 S-多项式对。空理想合法，矛盾理想直接拒绝。
- Worker 只把 `transportable` 包成 `done`，`n_forward=0`；其他状态包成非零退出的 `error`，完整报告放在 `error.report`。`result.equal` 与 `canonical_polynomial_equal` 都只断言约束商环上的相等，不宣称域外字面相等。

```sh
ATLAS_PYTHON=.venv/Scripts/python.exe atlas worker --device cpu \
 --request-file fixtures/specimen_lab/specimen_polynomial_operator_request.json
ATLAS_PYTHON=.venv/Scripts/python.exe atlas worker --device cpu \
 --request-file fixtures/specimen_lab/specimen_polynomial_operator_unsafe_request.json
```

[安全请求：训练→平方→求导→有限平均](../fixtures/specimen_lab/specimen_polynomial_operator_request.json)[不安全请求：约束商上的求导](../fixtures/specimen_lab/specimen_polynomial_operator_unsafe_request.json) · 安全响应 · 理想破坏响应

现有 Atlas 二进制的安全示例在 `w=1,2` 得到 `252/25,288/25`，源与替代逐点相同且零前向。`x-y=0` 上的求导被拒绝，约束 `x-y` 变换为 `1`，Worker 退出码为 1。

虚构模型的核心基础设施（多线性与参数化统一算子契约、`bridge.py` 双向桥接与零前向符号梯度训练、`revision.py` 精确 carry-over、`interactions.py` 纯 $k$ 路精确消元、`provenance.py` 溯源与 `evidence_levels.py` 精度分级、`continuous_language.py` / `minimal_language.py` 商环极小语言、以及连续非线性 DAG + 仿射算术区域分解 `exact_graph.py` / `affine.py` / `regional_operators.py`）均已落地并经回归锁定。可判定家族的范围按下列三类分别界定，每类的判定方法与证书形式不同：

1. **超越函数的构造性等价替代盲目判定**：由 Richardson 定理可知，含 `exp` 与 `erf` 等一般超越成分的闭式等式不存在通用判定算法；Atlas 因此采用**构造性直线程 DAG 捕获 + 仿射算术认证求值 + 区域分解**路径（见[连续内部精确等价的数学纲领](EXACT_CONTINUOUS_EQUIVALENCE.md)），对有限域与各单区域给出 P0/P1/P2 定理级证书。
2. **有理状态判定的可判定岛扩展**：除 `linear_equivalence.py` 的有理线性状态系统外，`monomial_lift.py`（线性转移 + 多项式读出）与 `pwl_island.py`（分段线性系统有界视界精确等价）已并入可判定家族；向一般无界非线性递推的推广属于开放数学前沿。
3. **非代数函数表与不透明执行器**：只有黑盒 `forward` 采样点而无符号结构的模型表按 `evidence_levels.py` 标注 P3/P4 与适用容差，并在 `operator_contract.py` 的能力矩阵中显式声明可运算集合；一旦模型提供模块代码或参数化表示，即可提升进入精确符号链与 DAG 链。

## 让 Atlas 自主研究陌生模型

提供模型文件、检查点目录或已安装适配器能打开的位置，Agent 就能开始。下面的例子在运行时构造几个小模型。研究命令只接收其中一个工件，模型的实现名、真实系数和应测的输入位置都不用填写。示例中的 `<实验目录>` 是运行者选定的可写工作目录，位于发布树之外，由运行者创建并在需要复现时保留；构造样本与后续工件都落在它下面。

```sh
python -m examples.autonomous_models <实验目录>/unknown-models --seed 41
atlas agent research --model <实验目录>/unknown-models/parent.artifact --id first-study --trials 18
atlas agent result first-study explore --value
```

研究在后台运行。`atlas agent show first-study` 可以查看进度。省略 `--id` 时，提交结果给出自动分配的任务 ID。先等第一项完成，再在同一任务根研究 `unseen.artifact`，即可观察实验策略是否迁移。换用一个空的 `--root` 研究同一个文件，可得到无历史对照。

**下一步由观测决定。** Agent 可从模型随附的输入、词表或调用签名取得起点。缺少样例时，它会在预算内尝试输入，并用实际报错修正形状。它先复测同一输入，再做一次干预、回到原输入。如果结果随访问历史改变，Agent 转为记录固定输入下的轨迹，比较沿用上次读数和线性趋势的事前预测。

普通 Hugging Face 检查点使用其声明的模型类。对省略架构声明的本地 safetensors 检查点，Atlas 用安装库支持的类构造只有形状的模型，对照全部存储张量的名称、形状和共享关系。唯一匹配且重新装载后没有缺失或多余张量时才用它执行；多个类具有相同权重布局时会记录歧义。这个选择过程无需分配候选模型的权重。

对可复现的响应，Agent 会提出作用于不同输入组合的解释，也会尝试交换两个输入坐标。能解释已有读数的几个模型若在另一输入上有分歧，Agent 先保存各自的预测，再向研究对象取值。某个组合的所有子集都已测到时，多线性系数就是该条件下的混合有限差分。只有部分组合得到测量时，未测点上的输出是预测。

浮点输入还能取区间内部的值。一个构造模型在正方形四个顶点都返回零，中心却返回一。Agent 可以在同一次研究中发现这个反例，加入在端点为零的切比雪夫基函数，再用冻结模型预测留出点。新增观测如果仍符合现有解释，Agent 会继续寻找反例，无须增加拟合阶数。对内置张量入口，留出点按实际精度换算后查重；相邻 BF16 值之间可能没有第三个可测输入。

**保存后的重放核验。** 每次保存标本后，Agent 会通过公共适配器重新加载它，复查拟合点和先前记录的冻结预测。报告把标本重放误差与预测目标模型的误差分别列出。再次把报告里的 `specimen_path` 传入 `--model`，可以研究这个虚构模型本身。再次研究所派生的读数不会给原模型的假设增加独立票数。

**下一模型能继承什么。** 任务根的 `research.sqlite3` 保存已经实测的交互位置和检验结果。输入结构可对应时，换了参数名也能优先试同一组位置。Agent 在新模型上重测整个相关子集，重新求系数，记录假设在第几次观测得到确认或被否决。同一来源位置的重复任务只占一份记录。

只有权重时，Agent 可以先调用 `weights.structure`，再从可读 safetensors 张量中取一个有界切片，实测这组存储系数对输入的作用。报告标明切片、读数和整模型前向次数。对完全不透明、没有可调用接口或可读权重的文件，任务以 `undetermined` 结束，保留读到的文件事实和还缺的接口。模型输出无法读取、但普通 PyTorch 子模块确有响应时，Agent 还可自动改测一次实际模块访问。

在四个开关中任取三个的全部四种组合上，迁移实验位置让新模型的交互在第 10 次观测得到确认，无历史时需要 14 至 17 次。用同一入口研究独立的中文预训练编码器时，两个留出输入推翻了小预算标本的预测。原始记录含每组实际观测次数、保存后重放的误差、留出误差和用于复算的输入。[Windows CPU 实验记录](../fixtures/specimen_lab/evidence/active-model-study.json)

## 构造和研究不同形态的模型

对多输入模型，Agent 可从保存的样例、子模型的声明和消费输入的算子提出形状与类型，再用实际前向检验。整数索引和浮点图像可以一同进入实验。每个可读输出保留路径、原始类型、形状、抽取索引和在读数向量中的起点。预算未覆盖的分支保留路径和空索引，可用 `output_paths` 单独选测。

多 token 预测可以从多个单独的头或一个含头维度的张量读取。`experiment.token_targets` 接受一组绑定，每项提供 `name`、`output_path`、`input_path` 和有符号的 `offset`。打包的头可给出 `head_axis` 和 `head_index`。选出头以后，位置轴和词表轴默认是最后两维，可用 `position_axis` 和 `vocab_axis` 指定。Agent 在同一次前向中取已知序列的目标对数概率，报告保留每个分数所用的绑定。

要自行定义结构，可在任务中使用 Worker 操作 `onnx_model`。它接收标准 ONNX ModelProto JSON 或已有 ONNX 模型，按图中指定的算子、连接、权重和输出构造可执行工件。用 `intermediates` 选择中间值，或给出数量，让 Agent 在具有类型信息的中间值中取样。下一步可从任务结果绑定新模型的路径。下面的例子构造由浮点向量和布尔开关共同决定符号的模型，并同时观测取负、选择和求和。[可运行的两步任务](../examples/compose-onnx.json)

```sh
atlas agent research examples/compose-onnx.json
atlas agent result inspect-signed-sum observe --value
```

ONNX 的 CPU 参考执行器使用可选依赖 `onnx`，外部权重按图中的文件引用加载。PyTorch 导出图保留保存时的参数布局。[ONNX 外部张量规范](https://onnx.ai/onnx/repo-docs/ExternalData.html)[ONNX 参考执行器](https://onnx.ai/onnx/api/reference.html)

以下程序通过原生 Agent 复算联合干预和跨格式读数，以独立的 PyTorch 前向检验实际输出。构造程序还可改变随机种子、宽度、预测头数和图像通道数。重新载入拟合标本时，也可以用原来的输出路径和已测索引单独取某个头的预测。[构造程序](../examples/architecture_studies.py)[对照实验](../examples/study_architecture_surfaces.py)[逐项测量与留出结果](../fixtures/specimen_lab/evidence/architecture-surfaces.json)

```sh
python -m examples.study_architecture_surfaces --atlas <atlas可执行文件> --out <实验目录>/new-surface-study --with-onnx
```

概率层面的反事实可以单独复算。将同一头的所有 logits 平移时，softmax 中的公共因子会消去。只改变一个类别时，归一化常数也会改变。实验在相同输入上同时检查三个头的目标对数概率，并在每个位置用原始分布推导期望变化量。[逐类别偏置干预](../examples/study_mtp_probabilities.py)

## 用等价模型研究量化与训练

如果不确定一份前缀缓存将来会服务哪一种查询，可以构造分别读取两个头或同时读取其差值的标本，逐项计算解析 KL，再对真实解码器运行同样的搜索和留出确认。[缓存研究与数值反例](CACHE_PRECISION_RESEARCH.md)

一个因果解码器在每个位置给出隐状态 `x` 和全词表 logits。将一组通道乘以正对角矩阵 `D`，并将偏置为零的读出权重从 `W` 换成 `W D⁻¹`，浮点线性函数保持相同。这样可以主动制造激活离群通道，单独测量通道单位、分组宽度、激活精度和训练如何影响量化。配方中的稠密解码器有因果注意力和门控 MLP，MoE 解码器逐位置选择专家。两种通道表示共享相同的模型参数来源、输入和教师分布。[第一轮配方](../fixtures/specimen_lab/quantization-study.json)

在项目目录执行以下命令。外部执行器在新的实验目录中保存模型读数、训练后的整数权重、输入 token 和 Agent 请求。它只把训练序列交给优化器。Agent 收到请求后可从拟合面板的完整词表 KL 和实际权重载荷字节数挑选候选。审计步骤通过任务绑定取得选择记录，读取独立序列并重放相同的整数候选。两个模型视图共用输入，统计区间按序列配对抽样。[执行器](../external/executors/specimen_quantization.py)[测量实现](../atlas_runtime/quantization_study.py)

```sh
python -B -m external.executors.specimen_quantization fixtures/specimen_lab/quantization-study.json <实验目录>/quant-local
atlas agent research <实验目录>/quant-local/task.json
atlas agent result readout-quantization fit --value
atlas agent result readout-quantization audit --value
atlas agent result readout-quantization repeated --value
```

同样的执行器可使用第二轮配方，换一个空目录。任务 ID 为 `readout-qat-checkpoints`。这项研究将第 1、4、16、32、64 步的整数状态分别交给 Atlas。固定步长和可学习步长共享训练批次。后者在直通估计下更新浮点主权重和每组步长的对数。激活量化、权重保持连续直到保存时再舍入的对照臂，允许单独检验训练时将权重舍入的作用。储存格式按低位优先排列有符号码字，范围为 `[-(2^(b-1)-1), 2^(b-1)-1]`，每个分组存一个 FP32 步长，最后一组允许不足指定长度。读数来自重新展开的硬整数状态。[第二轮配方](../fixtures/specimen_lab/quantization-checkpoints.json)[整数格式及读出](../atlas_runtime/specimens/quantized_readout.py)

**哪些预测可以检验。** 输入二阶矩 `M = XᵀX/N` 给出固定输入下权重误差引起的平均平方 logit 偏差 `sum((ΔW @ M) * ΔW) / 词表大小`，其中 ΔW 已换回相同通道单位。开启激活量化时，报告另外测量总 logit 误差。对概率分布，`0.5 * Var_p(Δlogit)` 是 KL 的局部二阶近似。一个两词读出头给两个类同时加上相同 logit 时，均方误差可以很大，KL 严格为零。给两个类加上相反的偏移 `(+a,-a)`，均匀教师的 KL 则为 `log(cosh(a))`。这两个解析例子可独立检查实现。[解析与留出检验](../atlas_runtime/tests/test_quantized_readout.py)

此处沿用了 SmoothQuant 的逐通道重标度、GPTQ 的层输出重构目标、低比特 QAT 的直通估计和学习量化步长的思想。配方采用读出头蒸馏和自己的整数网格、优化器设置。训练和推理计算在本地 CPU 进行，字节数只计候选的整数、组步长和额外通道缩放，适用范围是相应读出头的数值保真度。[SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html)[GPTQ](https://arxiv.org/abs/2210.17323)[ParetoQ](https://arxiv.org/abs/2502.02631)[Learned Step Size Quantization](https://arxiv.org/abs/1902.08153)

## 从一个反例改进加载器

远端的混合精度加载器曾保证，量化数据校验失败会保留全部 BF16 权重。用两层各为 8 × 8 的线性模型，保留第一层的正确数据，只改第二层的一个 int8 系数。旧加载器报告跳过，第一层权重却已被移除，模型指纹和同一输入的输出都变了。这个反例已经回答了关于 Atlas 的问题，整个实验没有生成文本。[修复前后的 GPU 读数](../fixtures/specimen_lab/evidence/quant-load-atomicity.json)

修复后的加载器先核对全部权重，再一起替换。下面的实验先装载有效数据，再依次破坏每一层，读取真实参数、全模型指纹和前向结果。有效数据的参照由独立的逐行量化计算产生。改变层数、宽度、种子或设备，就能在相同操作上扩大搜索范围。

```sh
python -m examples.specimen_quant_mount --layers 2 --width 8 --seed 923 --device cpu
python -m examples.specimen_quant_mount --layers 3 --width 13 --seed 61 --device cpu
```

同一问题也经过小型 Llama 检查点的普通 `hf:` 入口复查。测试从导出文件重新装载，比较完整 logits，并检查拒绝装载后原权重和输出能否逐位复原。[可变构造实验](../examples/specimen_quant_mount.py)[检查点装载、共享权重与多批次实验](../atlas_runtime/tests/test_specimen_quant_mount.py)

## 怎样选择下一次实验

从一个关于 Atlas 的具体疑问出发。例如，“两次单独允许的编辑，合起来还保留旧能力吗？”可以分别构造共享和独立权重，改变编辑顺序、循环复用次数、缓存是否已建立，找出结论从哪一步开始变化。能穷举的小范围可以全部跑完，范围扩大后按需要选择新结构。保留最小反例，修复它实际经过的公共实现，再换一个机制或另一条正常入口复查。只有要把效果量推广到某个真实模型时，才需要补该模型的读数。

值得继续追的两个问题是，共享权重在两个调用位置间被编辑时，下一位置会读到哪一版，以及缓存已经捕获的计算在编辑、撤销、重放后能否与直接计算一致。每个问题都可以从两次调用开始。已有的标本对照还发现过，多步更新逐次通过局部容差后仍会累积出超限损失，促使 Atlas 把初始模型也纳入比较。

下面的标本实验提供了另一种用法。给定理论可以先预测干预结果，再执行模型核对。这里的“每题最多一个答案”属于这项实验的选择。旧 `atlas.coevolution_report/1` 中“启用的公式有一条命中”衡量公式库覆盖率。

## 提交标本请求

[README](../README.md) 演示怎样将标本请求保存为可接手的任务。下面的命令可直接取得一次报告。

```sh
atlas machine specimen fixtures/specimen_lab/request.json --out study.json
atlas check study.json --json
atlas schema --kind specimen_lab_request
atlas schema --kind specimen_lab_report
```

`machine specimen` 调用 `recursion.specimen_lab`。也可用 `atlas component invoke` 调用同一操作。
将 `inputs.request` 设为 `inline` 类型值，`schema` 填 `atlas.specimen_lab_request/1`，`value` 填请求文件的内容。
任务导出的值也使用 `atlas.specimen_lab_report/1`。

## 研究者能改变什么

- **共享与展开注意力。** 给出输入、Q/K/V 映射、读出方式、精度和修改位置。分别修改共享参数、展开后的单个副本和所有对应副本，用声明的容差比较各头读数。固定 Q/K 时，本标本中 V 的编辑与指定读出呈线性关系。共享参数的导数等于各使用位置的导数之和。
- **两轮路由。** 比较两次调用同一组参数与分别调用两个副本。第一轮分别试原参数和改后参数，第二轮分别固定专家和允许自然路由。`composition.interaction` 使用这四个读数计算交互效应。这个实验用两轮标量门控递推。
- **中位数约定。** 题面指出要算上中位数还是中间两项的平均。公式从旋转后的矩阵计算。实验用不等距的偶数项谱，让均值、上中位数和中间两项平均给出不同结果。
- **训练后的检索。** 在同一组题上比较更新前后的权重。题目分为线索一致和线索冲突两类，并可指定路径干预。外部执行器更新权重。标本报告用配对的测量结果判断任务表现是否变化。
- **自定义理论。** 在 `theories.sources` 加入本次实验使用的 `.atlas` 公式，在 `definitions` 给出理论名、目标、公式和来自题面的参数。示例 `partial_transport` 预测一次编辑影响部分绑定的结果。`records[].formula_uses` 记录实际用于预测的公式。理论只能读取公开输入，缺输入时可以弃答。

## 让标本使用公共数学方法

`atlas capability cooperate` 从已有值出发，查找哪些计算能得到指定类型的结果。`atlas formula survey` 列出输入签名相容的公式。把 `ATLAS_MATH_METHODS` 指向 `atlas.math_method_manifest/1` 文件，可以让本进程加载文件中声明的方法。公式写在 `formula_sources`。用 `atlas check` 复算报告时加载同一份方法包。

方法的 `output.schema` 可用 `atlas.math_method_value/1`，也可在方法包中声明一个版本化的结果类型，如 `example.routing_response/1`。后续操作的输入要声明相同类型。包内类型在加载该包的目录中有效。两种写法的数值都在 `/value`，并带有对象、条件、量、估计器、单位、轴和计算来源。用 `atlas schema --kind math_method_value` 查看字段。

下面两个面板使用同一批路由标本。消融配置排除 `math.gate_difference`，并保留 `math.additive_null` 供比较。

```sh
atlas machine specimen fixtures/cooperation/routing-panel-base.json --discover-cooperation fixtures/cooperation/routing-config.json --out routing.json
atlas machine specimen fixtures/cooperation/routing-panel-base.json --discover-cooperation fixtures/cooperation/routing-ablated-config.json --out routing-ablated.json
atlas check routing.json --json
atlas check routing-ablated.json --json
```

## 怎样读结果

`records` 保存全部测量和预测，供评估后查看。选择答案的策略只读取 `Question`。四组实验分别保持双方原样、只调整模型构造、只调整 Atlas 的选题与计算、同时调整两者。开发集用于改进策略，封存集用于最后比较。检查预测时看策略最终提交的答案。检查旧能力时，先确认原模型已经答得出相同任务。检查判定规则时，分别统计应接受的案例有多少被拒绝、应拒绝的案例有多少被接受。

预算记录候选预测、评分、回答和揭晓次数。一次前向可以提供多道题的读数。比较开销时分别看这些计数、实际前向次数和可用的硬件测量。

## 外部权重的证据怎样进入

预测、观测是两份独立产物。预测绑定权重 SHA-256、条件 SHA-256、case、target、理论、数值与绝对容差，`observations` 留空。用仓内已封存的小型 Llama 实测附件重放（不启动模型）：

```sh
atlas machine specimen fixtures/specimen_lab/request.json \
 --predictions fixtures/specimen_lab/evidence/hf-predictions.json \
 --observations fixtures/specimen_lab/evidence/hf-observations.json --out paired.json
atlas check paired.json --json
```

附件可以是裸 `atlas.specimen_transfer/1` 或含 `anchor` 的报告。`--predictions` 只接预报；`--observations` 不接受观察后回填的预报。去掉后一个参数，预报仍可独立复核，状态为 `awaiting_observation`；没有事前预报的观测只列为未配对。内容摘要能绑定文件内容，**不能证明提交时间**。`atlas check` 重放标本算术、裁判与比较，不会再次执行外部模型，也不证明附件来自声称的机器。

### 从实际权重取得新的测量

在仓根使用已有 `atlas`，把 `ATLAS_PYTHON` 指向本地带 torch、transformers 和 safetensors 的解释器。下列是 Git Bash 示例。`prepare` 需要一个**尚不存在**的输出目录，且 fixture 明确授予创建派生快照的权限。重复研究时另选新目录，保持设备和线程口径一致。不会下载模型。

```sh
export PYTHONUTF8=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
atlas worker --device cpu --request '{"op":"foundry_specimen","experiment_file":"fixtures/foundry/hf_kv_twins/request.json"}'
atlas worker --device cpu --request '{"op":"foundry_specimen","mode":"predict","prepared_dir":"<实验目录>/hf_kv_twins_tiny","prediction_out":"<实验目录>/hf_kv_twins_tiny/predictions.json","tolerance":1e-5}'
atlas worker --device cpu --request '{"op":"foundry_specimen","mode":"observe","prepared_dir":"<实验目录>/hf_kv_twins_tiny"}'
atlas machine specimen fixtures/specimen_lab/request.json \
 --predictions <实验目录>/hf_kv_twins_tiny/predictions.json \
 --observations <实验目录>/hf_kv_twins_tiny/observed/anchor.json --out paired.json
```

`predict` 只读父模型；`observe` 对父、展开、共享编辑、单副本编辑、同步编辑五个状态分别采集 `o_proj` 输入及 logits，缓存与无缓存帧分开保留。每帧的 `capture_request` 可直接交回 `atlas measurement capture --request … --dir …`。`mode=read` 另提供 `index/slice/tensor/full`，`explicit_control=true` 会用同一权重的整文件读作对照。`parent.local_dir` 可指向本地受支持的 Llama 单文件 safetensors；跨预训练模型迁移只有拿到对应运行才能声称。

## 把仪器的反馈交给训练器

`recursion.retrieval_feedback` 是只读公共操作：输入只有冻结父权重、开发样例、候选训练池、预算与出处。它没有最终留出题或子权重端口。外部训练器必须由研究者显式调用；只读操作本身不能更新权重。在仓根执行：

```sh
python -I external/executors/specimen_retrieval.py --seed 17 --batch-examples 4 --prepare-probe --out <实验目录>/lab-probe.json
atlas component invoke <实验目录>/lab-probe.json --out <实验目录>/lab-proposal.json
python -I external/executors/specimen_retrieval.py --seed 17 --batch-examples 4 --feedback <实验目录>/lab-proposal.json --out <实验目录>/lab-child.json
```

第三步消费的是第二步的**完整 operation result**：反馈支使用 `output.value.indices`，FIFO 对照仍使用原顺序。第二步产出的子标本参数是新的 `retrieval` 研究对象；将其放入研究请求的 `cases`，由 `atlas machine specimen` 做冻结回测，不再训练。装配方式：

```sh
jq --slurpfile child <子标本参数.json> '.cases += [{case_id:"new-child",cohort:"retrieval",split:"sealed",specimen:{family:"retrieval",parameters:$child[0]}}]' fixtures/specimen_lab/request.json > <装配后的研究请求.json>
```

分开保存[这次实际由公共目录产生的提案](../fixtures/specimen_lab/evidence/retrieval-operation.json)，并不把旧的本地选样夹具冒称为该调用的产物。

## 随检查点更新的理想轨迹

Atlas 的早期训练设计把理想轨迹写成基座模型在可接受集合上的条件分布。已有 `atlas.ideal/1` 和 `atlas.ideal_traj/1`
保存训练前的固定参照，供 `atlas prescribe audit` 比较各检查点。旧契约的可接受 token 来自语料
统计与观测 token。下面的标本用独立任务规则判定整条轨迹是否合格。[训练参照](TRAINING_REFERENCE.md#理想轨迹)

给定输入 `x` 和任务规则，把所有合格轨迹记作 `C(x)`。用当前检查点的分布 `p_t` 回答三个问题。

- **抽一次能成功吗？** 成功概率为 `Z_t = P_t(C | x)`。
- **成功时会走哪条路？** 合格轨迹之间的分布为 `q_t = p_t(· | x, C)`。当 `Z_t > 0` 时，
 `KL(q_t ‖ p_t) = −ln Z_t`。当 `Z_t = 0` 时，条件分布无定义。用采样估计时应附估计方法和误差。
- **模型与理想参照各抽一次，会走到同一类吗？** 如果参照为等价类 `a` 指定概率 `r(a)`，
 且两次抽样独立，碰撞概率为 `Σ_a p_t(a) r(a)`。

Karan 等人用条件分布研究如何为固定基座准备 SFT 样本。Atlas 的标本实验会在更新权重后重新计算
`Z_t` 和 `q_t`。在规则固定、合格概率为正时，`∇_θ log P_θ(C)` 等于合格轨迹对数概率梯度在
`q_t` 下的期望。这是最大边际似然训练中已有的梯度形式，也可用来分析一个更新方向。
[信息投影与采样](https://arxiv.org/html/2610.02140v1#S4.SS1)[Guu 等人的边际似然推导](https://aclanthology.org/P17-1097.pdf#page=4)

若有新证据需要修改任务规则，在相邻检查点分别计算新旧两种规则的成功概率，才能区分权重变化
与规则变化。

合格轨迹还可以按成本、路由或干预响应汇总。这样得到的参照分布可以随检查点变化，始终使用同一任务规则。
标本实验按检查点保存轨迹和动作概率。驻留协同研究则在每轮报告中把当前权重的有限续写测量关联到训练前冻结的参照。两条路径使用的任务规则、模型身份和分词坐标见各自的报告。[训练参照与驻留测量](TRAINING_REFERENCE.md#随检查点重算的轨迹概率)

## 在训练和生成中逐次求值

`atlas component invoke --stream` 复用文件调用的 `Invocation` 和 `atlas.operation_result/1`。发送一行 UTF-8 JSON，读回一行结果，再发下一次请求。目录、已批准方法与 store 在进程启动时加载一次。`needs_input` 等操作问题出现在对应结果中，后续请求仍可继续。坏 JSON 行结束流并给出行号。关闭 stdin 结束会话。

以下 Bash 示例从源码根目录运行。`--atlas` 接受可执行文件路径，`command -v atlas` 取 PATH 中选定的 Atlas CLI。也可以直接填写所用发行版或开发构建的绝对路径。

以下 bigram 标本枚举 120 条合格轨迹。外部执行器逐步向 `capability.cooperate` 请求训练方向，
更新权重后使用新的检查点测量。训练结束后，标本逐 token 贪心生成。Atlas 在每个实际生成的前缀
上计算从该前缀继续按模型分布采样能完成任务的概率。

```sh
atlas rsi project fixtures/cooperation/trajectory-projection.json --out <实验目录>/specimen-live-source.json
python -I external/executors/specimen_trajectory.py --atlas "$(command -v atlas)" --source <实验目录>/specimen-live-source.json --methods fixtures/cooperation/trajectory-methods.json --max-traces 120 --refine-uncovered --out <实验目录>/specimen-live
ATLAS_MATH_METHODS=fixtures/cooperation/trajectory-methods.json atlas check <实验目录>/specimen-live/receipts.json --json
```

运行中可以查看 `receipts.ndjson`。`study.json` 保存检查点标识、最终参数、生成前缀和每次计算的记录。

`--refine-uncovered` 额外观察示范和旧主路径之外的合法轨迹。如果这组概率质量相对初始检查点下降，Atlas 会求这组与旧主路径的两方向可行区间。观察到空交集后，执行器再请求包含该组梯度的方向，经有限步余量核对后执行一次更新。两次分析都使用观测到退化后的检查点。

外部 LoRA 执行器在 `--trace-out` 和 `--trace-probe` 之外还支持 `--trace-live`。每次评估后，
它将到目前为止收集的目标 token NLL、熵和命中记录写入 `atlas.traj_trace/1`。训练过程中就能用
`atlas prescribe audit` 读取该文件。该记录目前未提供同一合格轨迹集合在各检查点的概率。
在因果解码器实验中，训练端按当前检查点重算合格**动作**的分布，生成端记录下一 token 的概率。
完整多步轨迹的前缀条件概率已经在上面的 bigram 标本中计算。

## 区分遗忘、表示重合与训练预算

冻结提示表征，只训练线性动作头。先用旧任务练出父检查点，再从同一份头权重比较固定示范 SFT、滚动条件分布、带旧样例回放的滚动条件分布，以及沿旧提示表征零空间更新的滚动条件分布。旧任务和新任务有各自的正确动作集合。不同任务线索强度共用参数形状、父权重和开发题。选择过程只读取开发题和 Atlas 的几何读数，冻结选择后才读取独立的留出提示。

```sh
python -m external.executors.specimen_retention --atlas "$(command -v atlas)" --recipe fixtures/cooperation/retention-head.json --sealed fixtures/cooperation/retention-head-sealed.json --methods fixtures/cooperation/retention-head-methods.json --out <实验目录>/specimen-retention
ATLAS_MATH_METHODS=fixtures/cooperation/retention-head-methods.json atlas check <实验目录>/specimen-retention/receipts.json --json
```

执行器使用 CPU PyTorch 的 float64 矩阵运算。Atlas 通过同一流连接求每步的条件训练分布、每个提示的成功概率、旧任务的分布漂移，以及父模型几何给出的位移界。执行器负责更新权重，并分别记录实际位移、累计移动和每个训练臂消费的旧例数。保留 `selection.json`、逐步 `receipts.ndjson` 与解封后的 `study.json`。两维旧表征张成空间的结论适用于此标本的冻结编码器。

## 让因果解码器出反例并修订探针策略

执行器先训练小型因果解码器识别模式和载荷，再派生带读出旁路的子实例。旁路只在已经读到模式线索的位置打开，新增头权重初始为零。这样父模型的生成分布可以相同，更新头以后，干扰模式仍可借由旁路影响旧提示。标本的独立任务解释器只用开头的模式及载荷决定合格动作。训练期间可重新组合普通、重复和含模式干扰的提示，按实际揭晓的反例调整三类构造的权重。

```sh
python -m external.executors.specimen_decoder_duel --atlas "$(command -v atlas)" --recipe fixtures/cooperation/decoder-retention.json --sealed fixtures/cooperation/decoder-retention-sealed.json --methods fixtures/cooperation/decoder-retention-methods.json --out <实验目录>/specimen-decoder-duel
ATLAS_MATH_METHODS=fixtures/cooperation/decoder-retention-methods.json atlas check <实验目录>/specimen-decoder-duel/receipts.json --json
```

公式 `row_span_residual(A, X, τ)` 保留查询矩阵 `X` 的轴和单位，逐行减去在 `A` 的右奇异向量上的投影。保留的奇异向量由 `σᵢ > τσ₁` 决定，其中相对截断值由请求给出。方法包先出投影读数，再用同一读数预报每个候选旧提示的有限步 log 概率损失。两项结果通过公共协作路径共享投影计算。损失方法绑定投影及观测的内容摘要，因此不同父态或不同锚点的投影不可混用。

开发轮为下一次训练事先选定探针规则。两个规则都只增测一个旧锚点，固定规则取候选池首项，另一个取预报损失最大者。外部裁判随后用完整前向衡量旧任务损失和新任务收益，结果供下一轮提案使用。选出的构造权重与探针规则写入 `policy.json` 后，才读取迁移模型规格。每个迁移模型完成四种训练分支后才打开最终提示；构造器另与统一的冻结对手交手。

`events.ndjson` 在运行中记录提案、实际揭晓、相邻子权重的身份和逐 token 概率；`receipts.ndjson` 记录同一连接返回的数学证据。每次生成观测完成后才继续自回归推进。回放检查复算 Atlas 路径，模型裁决来自独立的 PyTorch 前向。再现实验需 CPU PyTorch，父权重快照与最终头张量随本地结果保存。

### 回合之间怎样传递证据

`recursion.specimen_round` 接收 `atlas.specimen_round_request/1`。候选分成校准窗口和挑战窗口，每个窗口带预算、逐项身份和事前估计。规则可以用声明顺序，也可以在同一窗口按具名估计选值最大的候选。规则本身按此前已测效用选择。提案保留所有收到的估计数量，连同候选和原始读数出处，便于把预评分一并计入实验。

`recursion.specimen_round_feedback` 接收已承诺的提案及 `atlas.specimen_round_observation/1`。父态、基线、各试验臂和可选修复臂都以同一题的旧、新合格集合对数质量计量。旧损失是旧集合从父态到子态的 log 质量降幅，新收益是新集合的 log 质量增幅。逐臂效用由 `specimen_retention_utility` 求值，等于新收益减去超出旧题容许带的损失费用。

认定可修反例需要父态已经掌握旧题、基线旧损失超带、修复臂守住容许带且新收益为正。比较的误差界取两次 log 质量读数的误差界之和。基线超带后可以先返回一条待测修复请求，待子态观测补齐再更新策略。下一轮把反馈放入 `prior` 端口，Atlas 复算反馈并核对策略、实验顺序和同谱系下将要继续使用的子检查点。冻结轮可继续用同一接口选探针，反馈操作只消费开发轮。

两道操作都经 `atlas component invoke --stream` 调用，也可由 `atlas capability cooperate` 在给定窗口与观测的情况下自动衔接。单独保存 `atlas.specimen_round/1` 和 `atlas.specimen_round_feedback/1` 则可交给 `atlas check`。策略更新是可读的提案，执行器消费提案后才重采候选、应用权重并运行下一次前向。

## 读出头的有限步提案与子态反馈

`recursion.readout_step` 读取 `atlas.readout_step_request/1`。请求指定冻结特征和动作坐标、目标动作、旧题在原始参照处和当前检查点的 logits，以及逐题损失容许带。预报的线条来自调用方给出的头部方向，或由目标当前的 softmax score 构造。模型关系可以通过受保护的行表达。例如当两路特征相同时，`[I I]` 使投影后的方向在这两路的和上保持为零。

单答案 NLL 沿仿射 logits 的二阶导数是 logit 速度在当前类别分布下的方差。旧题容许带与固定行的 logit 漂移界共同限定可行区间。Atlas 分开报告已评估的可行上界及其相邻不可行点，也在可行区间内求目标 NLL 的极小点。两个边界各使用请求的 `max_bisections`，总求值数在 `line_evaluations` 中记录。预报、保护漂移和建议步长使用同一坐标 `forecast_step`。

同一个 `answer` 字段可给出单个索引或一组不同的合格动作索引。给定合格集合 `C`，本轮目标是它的总概率 `P_t(C)`。方向缺省时，Atlas 用 `readout_event_conditional` 计算当前条件分布，再用 `q_t − p_t` 构造读出方向。集合 NLL 在合格与不合格两组内分别去掉最大 logit，再用 `readout_event_nll` 求总损失。输入保留完整动作坐标和合格集合。

集合 NLL 的二阶导数是两项速度方差之差，分别来自全分布和合格条件分布。因而旧题允许的步长可能有多个区间。区间搜索用合格与不合格两组的速度极值给一阶导数定界，按目标仍可能获得的收益细分。报告保留实际选中的可行端点、搜索右端点、目标 NLL 下界和仍待细分的区间数。若旧题都是单答案，仍先用凸性求连通可行区间。步长属于一次离散的权重更新，集合搜索认证的是被选端点。

`recursion.dynamic_feedback` 的 `proposal` 端口接收 `atlas.readout_step/1`，`request` 端口接收带提案摘要、父子检查点和真实 logits 的 `atlas.dynamic_feedback_request/1`。缺测时返回具体子态读数请求。预报与实测不符时点名要复采的父子读出特征和 logits。执行的步长碰到旧题可行边界且实测支持预报时，Atlas 可以按声明的锚点预算把限制项加入保护空间，并以实际子态和原始旧题基线求下一步。两个操作都能由 `component invoke --stream` 调用，单独的提案和反馈报告可交给 `atlas check`。

已归档的解码器双边实验快照可以直接驱动实际修复。`--duel` 接收该实验的快照目录：它由运行者从上一节 `specimen_decoder_duel` 的归档结果提供，保存父态与子态的读出特征、真实 logits 与开发旧题面板，MoE 旧题 7 是其中一题。`--caliber` 接收同一实验的 `caliber.json`，也由运行者随快照给出，声明步长、每个边界的二分预算、学习率、SVD 截断、logit 容差和 NLL 误差界。Atlas 从父态直接构造首步方向；指定 `--direction` 可供同一入口评估已有头部方向。

```sh
python -m external.executors.specimen_decoder_feedback --atlas "$(command -v atlas)" \
 --duel <实验目录>/duel-snapshot --caliber <实验目录>/caliber.json \
 --model-seed 97 --arm both --target-index 7 --rounds 2 --additional-anchor-budget 1 \
 --novel-panel-seed 88773 --novel-examples-per-layout 16 --generation-steps 3 \
 --initial-probe-budget 1 --out <实验目录>/specimen-readout-feedback
atlas check <实验目录>/specimen-readout-feedback/step-0.json --json
atlas check <实验目录>/specimen-readout-feedback/feedback-0.json --json
```

执行器从快照重新取得特征和 logits，逐步应用 Atlas 给出的头部更新。设置 `--initial-probe-budget 1` 时，先实际测量目标，再根据 Atlas 的缺测请求在同一子检查点补采旧题。每步保存提案、实测、反馈与头权重身份。示例使用已揭晓并转作修复的旧题。

### 追踪相对训练前的旧题损失

`specimen_decoder_duel --retention-panel` 读取开发旧题的生成参数和求步预算。各对照组使用相同的
已学旧题与校准预算。每轮由协作方法给出头部更新方向，`recursion.readout_step` 计算步长。外部
执行器更新权重，再前向测量。`recursion.dynamic_feedback` 检查实测 logits 是否符合预报，并将
通过检查的测量交给下一轮。

`local_reference` 每轮与更新前的检查点比较，`original_reference` 始终与训练起点比较。
设置 `fixed_per_step` 时，`original_with_fixed_anchors` 还可固定实测指出的旧题 logits，并把这些
限制带到后续训练。报告分别记下前向次数、求步次数和复算开销。所有训练分支结束后再打开最终评估题。

`policy_arm` 可从已有对照臂指定构造和探针规则，缺省沿用 `both`。选择 `constructor_only` 时，构造权重经过开发学习，探针仍按声明顺序选取。

在因果解码器实验命令中加入 `--retention-panel fixtures/cooperation/decoder-retention-panel.json` 即可运行。

### 从表征中发现需要补测的旧题

把 `--retention-panel` 指向 `fixtures/cooperation/decoder-retention-coverage.json`，可用同一批候选比较三种预先声明的选题方法。候选来自开发挑战分区，先共享一次仅到编码器的表征采集。读出头只对选中的候选另外运行完整前向。已有旧题、候选规模、可测题数和训练方向均进入回执。

设当前校准行和已纳入保护的行张成空间 `S`，旧题的残量为 `r = x − P_S x`。Atlas 通过一个共享的行空间投影，同时计算 `‖r‖₂` 与本次拟议方向 `D` 下的 logit 最大差 `osc(D r)`。当各行权重改动的两两差范数有界时，残量控制任意这类更新下的最大 logit 差。对一组接受事件，NLL 的增加量等于全分布和合格条件分布各自对 `exp(D r)` 求期望后的对数差，因而上界为 `osc(D r)`。

`capability.cooperate` 共享两种评分的分解过程，`recursion.specimen_round` 使用声明的评分或候选顺序提出下一道题。执行器在父态补测该题的真实 logits。达到已掌握门槛的题进入下一次打分的基底，也进入训练阶段的固定保护行。三个对照使用同样的打分和实测预算，回执区分候选编码、预评分和入选测量。终评仍在子模型全部冻结后进行。

方法扩展与原方法包在本次子进程里共同加载，合并后的集合保存在实验目录的 `active-methods.json`，供公共回放使用。

### 训练停步后重新求方向

当当前方向找不到有收益的步长，且报告指出某道尚未固定的旧题时，实验在当前检查点复测这道题。
一个对照固定该题的全部 logits，再求一次。另一个对照用旧题合格概率的梯度调整更新方向，再求一次。
两组各有一次复测和一次重求的机会。只有步长满足原有损失限制、执行后的前向也支持预测时，更新才会保留。

如果旧题的负对数成功概率沿原方向的一阶变化率为 `s > 0`，事件概率方案把该变化率改为
`−inward_fraction × s`。本次配置的 `inward_fraction` 为 `0.25`。这是起点处的斜率，有限步
的损失仍由 `recursion.readout_step` 核对。公式由 `capability cooperate` 从停步提案和复测值求出。

```sh
python -m external.executors.specimen_decoder_duel --atlas "$(command -v atlas)" \
 --recipe fixtures/cooperation/decoder-retention.json \
 --sealed fixtures/cooperation/decoder-retention-reorientation-sealed.json \
 --methods fixtures/cooperation/decoder-retention-methods.json \
 --retention-panel fixtures/cooperation/decoder-retention-reorientation.json \
 --out <实验目录>/specimen-reorientation
```

`events.ndjson` 记录停步、复测的旧题和新提案，`study.json` 记录最终评估。两种方案都恢复了训练步数，
对新题和旧题的影响记录在实验证据中。

### 缺失边预言机：问题需要的最小测量语言

`specimen_oracle`（`atlas_runtime/specimens/oracle.py`）回答算子实验室的对偶问题：实验室判定"给定测量域，这个算子能否运输"，预言机回答"这个问题最少需要测哪些边"。输入一份多线性标本、声明式算子序列、目标角点/输出，可选一份候选测量计划。

理论依据是布尔立方上角点值为独立自由度：mobius 逆变换是角点值与多线性系数之间的双射，因此把算子序列全程作精确符号多项式传播后，目标输出完全约化多项式的支撑集就是唯一最小测量语言——支撑中每条边个别必要，且不存在替代组合。推论是谓词级判定在此不弱于值级：任何依赖未测边的结论都可被该边的自由取值翻转，"效应是否为正"与"效应是多少"需要同一语言。

输出三部分：最小语言（每条边附 needed_by 溯源到需要它的目标单元格，及多路交互下的伙伴边说明 `explain`）；若给了 `plan`，判定 decisive 并列出缺失边；反例对证书（含 `counterexample.reading` 可读说明）——一个模型是实测角点表，另一个仅在一条未测支撑边上差 epsilon，两者在计划的全部读数上相同，而结论差恰为该边系数乘 epsilon，精确有理数可复算。全程无模型前向（n_forward=0）。次数、项数、系数位长、总计量超限返回 budget_exceeded 并具名。对于连续代数域，`specimens/continuous_language.py` 与 `specimens/minimal_language.py` 提供对应的 Gröbner 商环最小语言与消元重写/阻碍证书；通过 `specimens/bridge.py`，有限布尔角点与连续参数化多项式训练结果还可相互转换后接入本预言机。

### 全景标本与真理卷宗

`examples/panopticon_dossier.py` 演示"构造即真知"：构造器发射的不只是工件，还有独立高精度重算的全部真值——角点表、闭式归因、机制零依赖、float64 误差证书与训练溯源。`examples/study_panopticon.py` 把 Atlas 自己的研究产物逐项对照这份真值，当前 15/15 行全绿（含两个精确引擎的 triangulation 互证）。连续内部点的误差被如实量化为近似（中位 0.28），不冒充等价。证据与复跑命令


### 多线性标本与参数化多项式的精确桥

`atlas_runtime/specimens/bridge.py` 把角点标本显式化为参数族：`to_parametric` 发射参数化多项式声明（参数即各（项, 输出）系数），`measured_values` 给出测量值，`to_multilinear` 代入参数值材料化回角点形式（输入幂超过 1 时 fail-closed）。组合链全程零前向：测角点 → 桥接 → 符号训练/系数编辑（`specimen_polynomial_operator`）→ 角点精确求值材料化 → 有限算子实验室或缺失边预言机。`training_certificate` 将符号梯度训练步显式表达为系数空间上的精确仿射矩阵方程 `c' = M c + b`（定理级），说明每个更新系数受哪些测量边决定，用于机制解析与算子校准（而非代替特定外部神经网络优化器轨迹的经验测量）。

## 2026-11-25 研究舰队补充登记

本日新增标本层研究模块（全部带穷举/负对照验证）：

| 模块 | 研究内容 | 验证 |
| --- | --- | --- |
| `specimens/continuous_language.py` | 商环正规形测量语言+消元内蕴独立性判定 | 8/8 |
| `specimens/minimal_language.py` | 精确子集极小测量语言（非唯一性是数学内容） | 6/6 |
| `specimens/monomial_lift.py` | 线性转移+多项式读出经单项式提升归入可判定岛 | 6/6 |
| `specimens/counting_events.py` | 计数事件编译为标准 DFA（复用精确 DP） | 6+2/8 |
| `specimens/nested_events.py` | 有界嵌套编译+无界嵌套的定理级边界 | 6/6 |
| `specimens/tokenizer_mapping.py` | 字节锚定跨分词器位置映射三态 | 8/8 真实 |
| `specimens/continuation_porting.py` | 续写判据跨分词器移植三态 | 5+2/7 |
| `specimens/edit_undo_cache.py` | 两次调用编辑/撤销/重放最短失配序列 | 5/5 |
| `specimens/training_rule_comparison.py` | 训练规则遗忘精确对照（稳定-可塑权衡双向定量） | 7/7 |
| `specimens/intervention_controls.py` | 干预对照混杂的精确定量与可识别性边界 | 4/4 |
| `specimens/rsi_calibration.py` | RSI 规则误收/漏收的独立标签穷举校准 | 5/5 |
| `specimens/dynamic_events.py` | 非生成计算的可追踪事件链（不透明引擎类型级诚实） | 5/5 |
| `specimens/adoption_effects.py` | 采用效果等算对照测量设计 | 4/4 |

证据等级与适用声明：依据[功能分层与精度分级合同](FICTIONAL_MODEL_STRATA.md)与 [Atlas §5 模型本体与证据等级](../ATLAS.md#5-模型本体与证据等级)，虚构模型在 F3 仪器校准、F2 代数/几何结构定理及已认证的 F1 等价领域产出 P0/P1/P2 定理级结论；针对特定已部署检查点的经验命题则直接在该检查点上测量，并在 P3/P4 下注明样本与后端条件。每项结论的精确等级、来源及实验复现记录随各模块测试保存。

## 2026-12 虚构模型体系整合：注册表 · 常设闸门 · 单一入口

本节登记一次整合型重构的结果：虚构模型体系的自述从散文收成数据表，检验从一次性测试收成常设闸门。

| 产物 | 位置 | 作用 |
| --- | --- | --- |
| 注册表数据表 | `atlas_runtime/data/fictional_models.json` | 76 条虚构模型对象：角色 / 精度 / 安慰剂层 / 真值来源 / 能力 / 禁令 / 实现入口 / 自检方法 |
| 注册表检查器 | `atlas_runtime/specimens/registry.py` | 完备性（存在实现但没登记 = 红）、自洽性、单一入口 |
| 常设仪器闸门 | `atlas_runtime/specimens/instrument_check.py` | F3 标准器（构造即锁死真值）+ 闸门 + 仪器证书 |
| 单一入口 | `atlas specimen list`；worker op `fictional_models` | 结构化自述：有哪些、各自能做什么、禁止什么 |
| 闸门测试 | `atlas_runtime/tests/test_specimen_instrument_gate.py` | 正确仪器全绿 + 故意弄坏的仪器被定罪 + 安慰剂逐位为零 |
| 注册表测试 | `atlas_runtime/tests/test_fictional_model_registry.py` | 完备性 / 自洽 / 单一入口一致性 |

命令与退出码：

    atlas specimen self_check    # 0 = 完备且自洽
    atlas specimen gate          # 0 = 闸门通过，1 = 有仪器被定罪

F3 校准标准器的真值在**构造时**由构造规格解析导出并随标准对象分发（附 `truth_digest`），
闸门只比对、不重算；安慰剂读数必须恰好为零。仪器证书（`instrument_check.certificate()`）
由 RSI 轮次的提议携带，使"这一轮改进是否真的带来效应"这一问题有一个可复算的仪器前提。
合同细节见[功能分层与精度分级合同](FICTIONAL_MODEL_STRATA.md)第五节。
