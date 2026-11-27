---
name: atlas-research
description: Authoritative guide for discovering, running, extending, and verifying Atlas (from the active Atlas source root, e.g. Atlas_RSI/) — covering the native CLI groups, MCP server, component catalog and planner, Python Worker, direct model versioning & live/cooperative editing, unified HookBus & DAG/conditional/loop workflows, fictional models / executable specimens (F1-F3 x P0-P4 x V1-V3, unified operators, bridge, Gröbner quotient rings, continuous DAG + affine certification), and soundness gates. Counts are live: query `atlas agent coverage --json`.
---

# Atlas Research & Development Skill

> **Active release source tree**: `Atlas_RSI/` (or `$ATLAS_ROOT`). Never write experimental `work/` artifacts, `.venv/`, or build caches into the release repository; direct runtime state to `$ATLAS_WORK`.

Atlas is a formal language, typed execution substrate, model-editing runtime, and mathematical/empirical laboratory for studying models — **both deployed/arbitrary neural checkpoints and first-class constructive or fitted fictional models (executable specimens)**.

**Entry = the Agent face itself.** Authoritative discovery is the system describing itself: `atlas agent guide --json` (routes + soundness rules), `atlas agent coverage --json` (live op/formula/Worker/CLI/schema inventory), `atlas capability explain/route`, `atlas schema --list`, `atlas check --list-rules --json`. The source tree carries only the release doc set — `README`, `AGENTS`, `ATLAS`, `PROTOCOL`, and `docs/{AGENT_ENVIRONMENT, INTERPRETABILITY, RESEARCH_CAPABILITIES, PR_REVIEW}.md`. Development narratives (experiment manuals, the development log, audit records, status snapshots) live outside the tree; historical evidence is cited through the development log, never restated as capability.

Never rely on stale disclaimers claiming Atlas "cannot modify weights", "only has small toy tables", or "has closed allowlists". Use this skill to discover and drive what the codebase actually implements, while preserving genuine epistemic & type soundness.

---

## 1. Live System Surfaces & Environment

Counts are not copied into this skill. Read the live inventory:

| Surface | Entry Point | How to discover |
| --- | --- | --- |
| **CLI binary** | `atlas` (`$ATLAS_BIN`) | `atlas agent coverage --json` → `cli.groups`; `native.<group>` catalog ops |
| **MCP server** | `atlas agent serve --root <dir>` | `atlas agent environment --json` → `interfaces.mcp` |
| **Component Catalog & Planner** | `atlas component catalog` / `atlas_catalog` | `atlas agent coverage --json` → components, operations, planner eligibility |
| **Formula Engine** | `atlas formula` / `compute.evaluate` | `atlas agent coverage --json` → formulas; extend via `ATLAS_MATH_METHODS` |
| **Python Worker** | `python/atlas_worker.py` (`atlas worker` / `kind: "worker"`) | `atlas agent coverage --json` → worker ops; extend via `[project.entry-points."atlas.worker_ops"]` |
| **Backends & Desktop** | `backends/` (`atlas backend`) & `atlas-desktop` / `atlas workspace` | `atlas backend list --json`; `atlas agent environment --json` |
| **Verification & Discipline** | `atlas check` / `atlas capability doctor` | `atlas check --list-rules --json`; `atlas capability doctor --json` |

### Portable Environment Commands

- Set `ATLAS_ROOT` to your Atlas checkout (e.g., `Atlas_RSI/`) and `ATLAS_WORK` to a writable scratch/experiment directory outside the source tree.
- Set `ATLAS_PYTHON` (or use `python` / `python3` from your active virtual environment).
- Inspect runtime & JSON schemas: `atlas agent environment --json`
- Inspect live operation/formula/Worker/CLI inventory: `atlas agent coverage --json` (or MCP `atlas_catalog` with `{"coverage": true}`).
- Verify a narration card before it reaches the desktop: `atlas agent narrate <card.json> --evidence <artifact> --json`.
- Native build + core Rust tests (`--test-profile` supports `fast` / `core` / `full`; pass `--binutils $ATLAS_BINUTILS` on Windows GNU if needed):
  ```sh
  python -B scripts/build_atlas.py --cold --out-dir "$ATLAS_WORK/bin" --test --test-profile core
  ```
- Portable documentation & PR self-review check:
  ```sh
  python -B scripts/check_doc_links.py --portable --check --json
  python -B scripts/pr_review.py --base HEAD --static-only
  ```

---

## 2. Core Workflow Routing (Pick the Right Surface)

1. **Goal-Driven Autonomous Planning (`atlas agent research` / `capability.cooperate`)**
   - Natural language or typed target search:
     - `atlas agent research --goal "<research question>"`
     - `atlas agent research --model <path> [--trials N]` (autonomous active exploration of unfamiliar models: recovers input shapes, detects history/state dependence, explores continuous/discrete surfaces, writes replayable specimens)
     - `atlas agent research <research.json>` (combines `solve` `atlas.cooperation_request/1` with `steps`)
   - Path inspection & unrestricted route queries:
     - `atlas capability explain <schema|op> [--depth N] --json`
     - `atlas capability route --from <schema> --to <schema> [--depth N] [--limit M] [--all] [--json]`
     - `atlas capability plan`, `atlas capability closure`, `atlas capability basis`, `atlas capability basis-cost-select`, `atlas capability crystallize`, `atlas capability doctor`

2. **Persistent Declarative Task Pipelines & Hooks (`atlas.agent_task_request/1`)**
   - Validate before running: `atlas agent validate <task.json> --json` (or `atlas_task` `action: "validate"`).
   - Step kinds: `"invoke"` (any catalog op), `"worker"` (any registered Worker op), `"live"` (resident session actions chained by `"after": "<step_id>"`), `"native"` (any registered native CLI group). Query `atlas agent coverage --json` for the live list.
   - Workflow control & lifecycle hooks: `depends_on` DAG scheduling, `when` conditional branching (`step_status`, `pointer_equals`, `all`/`any`/`not`; false branches record `"skipped"` at zero budget cost), bounded `loop_spec` (`max_iterations`, `until`), `continue_on_non_ready`, and declarative `hooks` (`pre_task`, `post_task`, `pre_step`, `post_step`, `on_status`, `on_failure`, `on_skipped`, `on_loop_iteration` -> `emit_telemetry`, `invoke`, `worker`, `guard` logged to `hooks.ndjson`).
   - Python unified `HookBus` (`atlas_runtime/hooks.py`): unifies `pre_forward`, `post_forward`, `pre_step`, `post_step`, `on_edit`, `on_probe`, `on_error` across both PyTorch `nn.Module` and fictional specimens (`specimen:micro`, `BlackBoxModel`, `StatefulModel`, `LiveGeneration`).
   - Bindings: `"inline"`, `"artifact"`, `"named"`, `"step"` (JSON pointer into prior output), `"extract"`, `"missing"`.
   - Deep JSON Schemas live directly inside `atlas agent environment --json` under `parameter_programming.request_schema` and `step_schema`.

3. **Direct Weight Versioning, Live Token-Boundary Edits & Cooperative Evolution**
   - **Immutable model versioning & search (`model.*`)**: `model.inspect`, `model.import`, `model.export`, `model.tensor` (`atlas.model_tensor_ref/1`), `model.edit`, `model.scale_edit`, `model.mutate`, `model.crossover`, `model.search`, `model.trajectory`. Every child preserves parent bytes and emits an `atlas.model_edit_result/2` replayable via `atlas check`.
   - **Resident session live editing (`atlas agent live` / `atlas_live`)**: `open` (with optional `"observe": {"modules": [...], "top_k": 5}`), `parameters`, `step` (supports `reference_token` NLL & `hash_logits: true`), `edit` (guarded by `expected_revision` & `expected_position`, rebuilds KV on prefix), `handoff` (live swap of loop residual handoff programs), `cooperate`, `adopt`, `restore`, `status`, `list`, `close`.
   - **Multi-round cooperative editing (`atlas agent evolve` / `atlas_task` `evolve`)**: Iteratively fits rank-bounded edits against protected/validation/independent-audit cases (`prescribe.edit_study`, `recursion.edit_direction`, `recursion.edit_decision`), adopts passing revisions or stops cleanly at guard bounds, and exports replayable `atlas.cooperative_patch/1` patches.
   - **Recurrent / Loop model research**: `atlas agent research` `internal` & `efficiency` modes plus `worker.loop_*` (`loop_capture`, `loop_audit`, `loop_footprint`, `loop_policy`, `loop_weight_edit`, `loop_distribution`, `loop_efficiency`).

4. **Fictional Models / Executable Specimens & Exact Equivalence**
   See `references/specimens-and-equivalence.md` for full schemas and APIs:
   - **Taxonomy (`FICTIONAL_MODEL_STRATA.md`, `specimens/evidence_levels.py`)**:
     - Functional roles: **F1** (equivalent surrogate), **F2** (transparent algebraic/geometric specimen), **F3** (planted-truth calibration standard including V1/V2 placebo dims).
     - Precision levels: **P0** (exact rational), **P1** (certified affine/interval), **P2** (structural graph reachability), **P3** (numerical float — propose only), **P4** (statistical sample — validation only).
   - **Symbolic & Operator Workbench**:
     - Worker ops: `specimen_operator` (unified router & `atlas-operator-certificate-v1` across `"multilinear"` and `"parametric_polynomial"`), `specimen_polynomial_operator` (`gradient_step`, `coefficient_map`, `derivative`, `translate`, finite & uniform `average`, Gröbner ideal constraints), `specimen_oracle` (unique minimal measurement language + quantitative rational counterexamples with `explain` partner attribution), `foundry_specimen`, `linear_equivalence`, `explore_model`.
     - Python library (`atlas_runtime/specimens/`): `bridge.py`, `continuous_language.py`, `minimal_language.py`, `monomial_lift.py`, `pwl_island.py`, `interactions.py`, `revision.py`, `provenance.py`, `idempotency.py`, `counting_events.py`, `nested_events.py`, `tokenizer_mapping.py`, `continuation_porting.py`, `edit_undo_cache.py`, `training_rule_comparison.py`, `intervention_controls.py`, `rsi_calibration.py`, `dynamic_events.py`, `adoption_effects.py`.
   - **Continuous Nonlinear Exact Equivalence (`atlas_runtime/specimens/continuous/` & `examples/`)**:
     - Constructive hash-consed DAG capture -> affine arithmetic certification -> region decomposition -> local `(box, shadow)` symbolic composition.

---

## 3. Open Extensibility & Non-Negotiable Soundness Invariants

**What is ALWAYS open (never treat as fixed boundaries)**:
- Adding Python Worker ops (`python/worker_op_<name>.py` or external `[project.entry-points."atlas.worker_ops"]`)
- Adding pure mathematical formulas (`ATLAS_MATH_METHODS`) or typed compositions (`ATLAS_COMPOSITIONS` after `atlas capability crystallize`)
- Registering new external execution backends (`atlas backend register`)
- Increasing search/budget overrides (`--depth`, `--limit`, `--all` in `atlas capability route/discover`, `limits` / `extra_limits` in specimen & Gröbner modules)

**What MUST ALWAYS hold (genuine soundness, not artificial limitation)**:
1. **No three-valued collapse**: `missing`, `needs_backend`, and `undetermined` never fold into `0` or `false`.
2. **Comparability & units**: `graph.unit_equality` and `graph.comparability` (`split`/`skeleton`/`estimator` digest equality) refuse mismatched arithmetic.
3. **Precision-level discipline**: `P3`/`P4` results guide where to search (`propose`), never masquerade as `P0`/`P1`/`P2` proof (`convict`); failed certification restates as `undetermined`.
4. **Provenance & replay**: Forecast commitments bind weights/conditions via SHA-256 prior to observation (`awaiting_observation`); `atlas check` performs pure arithmetic & byte-level replay.
5. **External separation**: Runtime must not import `external/executors/` or `external/producers/` (`AGENTS.md`).

---

## 4. Detailed References

- CLI, MCP tools, Task schemas, and full Worker op map: read `references/cli-mcp-and-ops.md`
- Fictional models, Worker requests, symbolic modules, continuous DAG, and verified test commands: read `references/specimens-and-equivalence.md`
