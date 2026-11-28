# Atlas

English | [简体中文](README.md)

## About This Project

Hi everyone — this is the largest open-source result I have produced since entering the AI field: roughly 400,000 lines of Rust covering LLM inference and training. Atlas takes the dynamic model interior as its object of study: through measurement and computation, it dissects precisely what a model actually computes and how it changes inside. It is ideally suited for studying model architectures and training. It is not an inference or training framework — and precisely because of that, it keeps its computing capability pure. It is designed to be called by agents, performing real-time computation during inference and training. Latency and memory were heavily compressed during design, so there is no need to worry about Atlas putting excessive pressure on your hardware.

Atlas already implements real-time parameter editing natively: while a model is generating, you can edit its parameters directly and watch the model change in response. It is ideal for studying a model's internal representations.

Atlas_RSI also contains one distinctive result: the **model stand-in** (fictional model). Treat it as a proving ground where you can verify, at negligible cost, whether your training operators actually produce real effects.

A note: Atlas_RSI is in its early days, but its discipline is already strong enough to support large-scale computation and continued development. Try it out and share your feedback. The project is PR-friendly and supports unit-style, component-based development — new computing capabilities are welcome.

QQ group: 1129995914

Atlas is a local model research environment. The Windows desktop shows what a model is generating right now, which layers respond, and from which token a weight edit starts taking effect. The bundled research agent, workers, command line, and MCP share the same tasks, model sessions, and evidence.

**The documentation entry is Atlas's own agent face**: routes, the operation catalog, contracts, and check rules are described by the system itself, as live inventories rather than in-tree documents. Development narratives (experiment history, review records, status snapshots) are not kept in the code tree.

## Getting Started

Prerequisites: Python ≥ 3.10, Rust ≥ 1.75, about 2 GiB free disk; Windows GNU builds additionally need `dlltool` (pass `--binutils` to point at it). Run the environment preflight first — anything missing is reported before the build:

```sh
python -B scripts/preflight.py
```

| Step | What you do | Command / action | What you see |
| --- | --- | --- | --- |
| 0 | Check the environment | `python -B scripts/preflight.py` | Per-item Python/Rust/disk/`ATLAS_WORK` results; missing pieces surface before the build |
| 1 | Get `atlas` | Double-click `atlas-desktop.exe` in the release directory; or inside the source tree run `python -B scripts/build_atlas.py --cold --out-dir .atlas-bin` | `.atlas-bin/` now holds `atlas.exe` and `atlas-desktop.exe`; the console keeps only summaries and failure tails, full detail lands in `ATLAS_WORK/logs/` |
| 2 | Check version and all routes | `atlas --version`; `atlas agent guide` | Version, core research routes, soundness rules, and CLI/MCP command templates |
| 3 | Open the observatory | `atlas workspace` | Timeline and layer-response heatmap; empty until a generation is recorded |
| 4 | First verification run without a model (requires the workspace from step 3 to be running) | `atlas agent narrate fixtures/quickstart/card.json --evidence fixtures/quickstart/evidence.json --json` | The host verifies the evidence bytes and returns `verified: true`; a verified narration card appears on the desktop timeline |
| 5 | First research run once a model is connected | `atlas agent research --goal "attention cache error upper bound"` | A task receipt: which computation path was taken, the conclusion, or exactly which input is missing |
| 6 | Review the conclusion | `atlas check <receipt file> --json` | Per-rule replay verdicts |

Without a model or backend you can still inspect the capability surface: `atlas check --list-rules --json`, `atlas component catalog`, `atlas capability doctor --json`.

Daily development omits `--cold` to reuse the hot cache; use it for releases and final verification. To exercise a single tier quickly use `--test-profile fast`; the declared tier today is core.

### Enter by role

- **Researcher**: `atlas agent research --goal "<question>"`, together with [Research Capabilities](docs/RESEARCH_CAPABILITIES.md) and the [Protocol](PROTOCOL.md).
- **Agent builder**: take the live catalog from `atlas agent coverage --json` and wire up MCP and skills per [integrations/README.md](integrations/README.md).
- **Observer**: `atlas workspace` to watch processes unfold; without a model, first validate the narration path with the step 4 quickstart card.

## Learn Atlas through its own interface

| To learn | Command |
| --- | --- |
| Core routes, soundness rules, and command templates | `atlas agent guide --json` |
| Live inventory of operations, formulas, workers, CLI, and schemas | `atlas agent coverage --json` |
| Inputs, outputs, and neighbors of one operation | `atlas capability explain <op> --json` |
| Computation paths from one type to another | `atlas capability route --from <schema> --to <schema> --json` |
| All contract schemas | `atlas schema --list` |
| All check rules | `atlas check --list-rules --json` |
| Task roots, interpreters, workers, and backends | `atlas agent environment --json` |

## Integrate external agents

- MCP config sample: [integrations/mcp/atlas.json](integrations/mcp/atlas.json); replace `<ATLAS_TASK_ROOT>` with your task root, and replace `atlas` with an absolute path if the binary is not on PATH.
- Research and narration skills: `python -B scripts/install_agent_skills.py --target <agent skills directory>`; the skills carry no absolute checkout paths or hand-copied counts.
- Narration cards: `atlas agent narrate <card.json> --evidence <receipt or artifact> --json`; the desktop marks it verified only after the host checks the evidence bytes.

## In-tree documentation

- [README.md](README.md) — 简体中文版
- [ATLAS.md](ATLAS.md) — research goals and invariants
- [PROTOCOL.md](PROTOCOL.md) — request and result formats
- [docs/AGENT_ENVIRONMENT.md](docs/AGENT_ENVIRONMENT.md) — tasks, resident sessions, desktop observation, and release runs
- [docs/INTERPRETABILITY.md](docs/INTERPRETABILITY.md) — authoritative terminology, review chains, and the skeptic playbook
- [docs/RESEARCH_CAPABILITIES.md](docs/RESEARCH_CAPABILITIES.md) — research questions mapped to operations and schemas
- [docs/PR_REVIEW.md](docs/PR_REVIEW.md) — pre-submit checks and device adaptation
- [AGENTS.md](AGENTS.md) — workspace conventions
- [integrations/README.md](integrations/README.md) — MCP and skill installation

License: [LICENSE](LICENSE) (Apache-2.0); bundled third-party components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
