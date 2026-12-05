# PR 审查与后端适配

## 在提交前复跑 PR 检查

审查脚本以其所在的源码检出为比较对象。下面是从检出根目录执行的简写，也可从上一级目录通过脚本路径调用。将 `BASE_SHA` 换成 PR 目标分支的基准提交。本地整理未提交改动时可省略 `--base`，脚本会以 `HEAD` 为基准，并纳入暂存、未暂存和未忽略的新文件。

若在包含外层工作区目录的环境中使用共享技能或本地工具链，请通过 `ATLAS_WORK` 和 `--binutils` 传入外部路径，不在源码仓内保留本地实验目录或平台工具链。

```sh
python -B scripts/pr_review.py --base BASE_SHA --plan
python -B scripts/pr_review.py --base BASE_SHA --static-only
python -B scripts/pr_review.py --base BASE_SHA --report work/pr-review.json
```

Windows GNU 可通过 `--binutils` 选择工具链。下面的变量由调用方提供，分别指向 Atlas 源码检出、Python 可执行文件和 GNU 工具所在目录。完整检查会在临时目录中构建。

```powershell
& $AtlasPython -B (Join-Path $AtlasCheckout 'scripts/pr_review.py') --binutils $AtlasBinutils
```

| 检查 | 触发范围 | 自动判断 |
| --- | --- | --- |
| `documentation` | 每个 PR | 检出内的 Markdown 相对链接是否全部可移植有效（禁止悬空链接及指向 `work/` 或仓外的本地链接）。 |
| `portability_hygiene` | 每个 PR | 扫描新增/变更文本与 Git 索引，拦截本机盘符、私有服务器路径、`work/`/缓存/虚拟环境误入库。 |
| `python_discipline` | Python、脚本或规则变更 | 编译变更的 Python 源码，执行 Python 纪律门禁、`acceptance_gate` 与核心集成测试。 |
| `native_tests` | Rust、契约/Schema、后端或显式要求 | 锁定 Cargo 依赖并在临时目录冷构建与测试。默认运行 `core`，可用 `--test-profile fast\|core\|full` 覆盖。 |
| `generated_contract` | 原生检查成功后 | 用本次构建的 Atlas 检查 Rust 注册表与 Python 生成契约、`capability doctor` 及规则清单。 |
| `backend_profiles` | 原生检查成功后，或独立执行 | 用 Atlas 执行配置给出的后端或 Worker 请求，核对调用方声明的结果。默认配置以两条文件后端和一个未声明量验证协议。 |

JSON 报告包含比较基准、实际检出的提交、工作区是否有未提交改动、变更路径和逐项状态。命令日志走 stderr。计划模式输出 `planned`，只执行静态检查时完整检查项标为 `not_run`，总状态为 `partial`。执行失败或结果不符都会返回非零退出码。设备证据附在各请求的结果和断言中。

## 复验自选后端或设备

`--backend-profile` 可重复传入多个配置。完整 PR 检查使用本次构建的 Atlas。`--backend-only` 可使用已安装的 Atlas，按 `--atlas-bin`、`ATLAS_BIN`、PATH 的顺序找可执行程序。复验模式沿用调用方的解释器、Worker 和后端配置，也可以为每个用例显式指定设备。

```sh
python -B "$ATLAS_CHECKOUT/scripts/pr_review.py" --backend-only \
 --atlas-bin "$ATLAS_BIN" --backend-profile "$EXPERIMENT_DIR/backend-review.json" \
 --report "$RESULTS_DIR/review.json" --evidence-dir "$RESULTS_DIR/raw"
```

可从[随仓配置](../fixtures/pr_review/portable.json)开始。下列例子展示调用方自己的注册表、请求文件、数值容差和结果字段。将后端 ID、设备值、文件路径和参照换成本次实验的声明。

```json
{
 "cwd": "runs",
 "registry": "providers",
 "cases": [
 {
 "id": "my-engine-parity",
 "entrypoint": "backend",
 "backend": "my-engine",
 "device": "cuda:0",
 "request": "requests/measure.json",
 "expect": [
 {"pointer": "/status", "equals": "ok"},
 {"pointer": "/identity/backend", "equals": "my-engine"},
 {"pointer": "/provenance/meta/device", "equals": "cuda:0"},
 {"pointer": "/value", "equals": 2.0, "abs_tol": 0.0001}
 ]
 }
 ]
}
```

- `cwd`、`registry` 和 `request` 路径可以是绝对路径，也可以相对于配置文件。省略 `cwd` 时使用配置文件所在目录。请求内的相对数据路径由被调用的 Atlas 或外部程序按自己的工作目录解释。
- `entrypoint: backend` 接收标准 Atlas 后端请求，可指定 manifest 中的后端 ID，省略 `registry` 则用 Atlas 的注册表选择。设备作为 `ATLAS_DEVICE` 交给外部程序。硬件支持声明应断言执行方回报的实际设备，字段按其协议选择。
- `entrypoint: worker` 接收原生 Worker 请求。设备经 `--device` 传入，可用 `/done/device`、`/done/dtype`、`/done/n_forward` 或 `/frames/0/...` 核对返回。测量用例应选用发生目标计算的操作。
- `expect` 使用 JSON Pointer，可精确比较，也可为标量声明 `abs_tol` 或 `rel_tol`。省略 `expect` 会记录 `observed`。使用 `--evidence-dir` 时，每轮保存原始 JSON／NDJSON。报告保留请求摘要、读取到的值和复验结果。

### 开启 GitHub 门禁

[工作流](../.github/workflows/pr-review.yml) 对 PR 和合并队列检查 GitHub 提供的合并提交，在托管 Ubuntu CPU runner 上运行，并保存 JSON 报告。先用普通分支和 fork 的 PR 验证日志，再在目标分支的 Ruleset 中将 `Atlas review` 设为必需检查。保留 `merge_group` 触发器时，同一检查可用于合并队列。工作流持续触发，纯文档 PR 在脚本里减小检查范围。[GitHub 必需检查](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks)

托管检查以只读权限执行 PR 代码。维护者需要审查工作流、审查脚本和规则基线的改动。硬件复验在经维护者审阅的固定提交上单独执行。若后续接入专用 runner，将真实设备测试放到受控环境，分别记录每个提交与运行条件。[GitHub Actions 安全使用](https://docs.github.com/en/actions/reference/security/secure-use)

### 发行构建与包

先跑 `python -B scripts/preflight.py`，再用 `python -B scripts/build_atlas.py --cold --test --test-profile core --out-dir .atlas-bin` 做一次冷构建与 core 档测试。发行目录用 `python -B scripts/package_atlas.py --atlas-bin .atlas-bin/atlas.exe --out <新目录>` 生成；包内包含 `package.json`（Atlas 版本、平台、逐文件 SHA-256）、LICENSE/NOTICE/第三方声明、runtime 依赖清单和 `integrations/`。`release.yml` 在 tag 或手动触发时执行同一流程并产出 zip 与 SHA256SUMS。包内 README 的本地链接由发行测试逐条核对。

### 使用报告审查变更

1. 对照 [ATLAS.md](../ATLAS.md) 和 [协议](../PROTOCOL.md) 检查受影响的 CLI、MCP、任务及旧产物读取路径。公共契约或计算语义变化时，运行受影响 crate 或 Worker 的定向用例，附原有调用与负例复验。
2. 对设备、精度、后端选择和证据等级的变化，按[硬件与外部后端适配手册](AGENT_ENVIRONMENT.md#适配本机硬件与外部后端)提供目标端的最小实测。验收声明变更时，按原有验收口径，用声明所绑定的对象和证据运行 `atlas tool acceptance_gate --after discipline/acceptance_debt_active.json`。部分验收证据保存在本地 `work/`。
3. 每项审查发现应给出文件和行、可触发的输入、预期与实际结果，以及复现命令。报告中的失败项和未运行项可以直接传给 Agent。判断 PR 是否满足某项支持声明时，核对该声明所需的实测记录。

## 借鉴的开源做法

- PyTorch 维护可生成的构建矩阵，并为 PR 使用较小的矩阵。Atlas 先跑可移植的 CPU 检查，设备专项测试随改动范围和可用硬件执行。[PyTorch 构建矩阵](https://github.com/pytorch/test-infra/blob/main/tools/scripts/generate_binary_build_matrix.py)
- ONNX Runtime 通过 Execution Provider 的能力查询分配可执行子图。Atlas 用 manifest 和 `resolve` 做请求级匹配，并在回执中核对实际执行身份。[ONNX Runtime Execution Providers](https://onnxruntime.ai/docs/execution-providers/)
- vLLM 通过插件扩展平台和模型。Atlas 已有模型适配器、循环算子和 Worker 入口点，可在各自解释器中提供适配。[vLLM 插件系统](https://docs.vllm.ai/en/latest/design/plugin_system/)
