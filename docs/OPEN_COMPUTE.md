# Atlas open computation providers

Atlas already has open seams for Worker operations, loop operators, forward projections, model adapters, backends, formulas, and compositions. `atlas.compute_providers` adds one cross-family contract for computation providers that do not fit a single built-in operator table.

## Capability families

| Family | Purpose | Built-in provider | Evidence |
|---|---|---|---|
| `nonlinear` | Certified evaluation of nonlinear expression DAGs over declared intervals | `atlas.nonlinear.interval` | P1 |
| `unstructured` | Deterministic facts and extraction over inline text/JSON artifacts | `atlas.unstructured.artifact` | P0 |
| `structural` | Typed DAG validation and exact rational execution with receipts | `atlas.structural.dag` | P0/P2 |

The family is descriptive, not a trust boundary. Every provider carries the same manifest, evidence, authority, resource, and provenance fields.

## Provider contract

An installed package can expose an entry point:

```toml
[project.entry-points."atlas.compute_providers"]
my_provider = "my_package.provider:PROVIDER"
```

The exported object implements:

```python
class ComputeProvider:
    manifest: ProviderManifest
    def invoke(self, request: ComputeRequest) -> ComputeResult: ...
```

`ProviderManifest` declares stable ID, semantic version, family, capabilities, input/output schema identities, evidence level, determinism, read-only status, authority, resource requirements, and description.

`ComputeRequest` carries a request ID, capability name, typed inputs, explicit parameters, and provenance. `ComputeResult` is fail-closed:

- `ready` requires a value and evidence;
- `needs_input`, `needs_backend`, `undetermined`, and `error` forbid a value;
- every result preserves request ID, provider ID, capability, evidence level, and provenance.

## Resolution

`inventory()` reads declarations and reports unavailable providers without hiding import failures. `resolve()` selects exactly one available version-compatible provider. Zero candidates are `missing`; multiple candidates are `ambiguous`; a claimed provider whose dependency failed is `unavailable`, never `no_provider`.

## Built-in providers

### Nonlinear interval provider

`atlas.nonlinear.interval` evaluates a declarative expression tree with directed-rounding MPFR intervals in the native Rust kernel. Supported nodes are `const`, `symbol`, `add`, `sub`, `mul`, `div`, `exp`, `sqrt`, `erf`, and `pi`. Inputs are exact rational intervals. The result includes lower/upper endpoints, width, working precision, and P1 provenance. The editable `mpmath.iv` implementation remains available as an explicit Python debug backend; a missing native binary is `needs_backend`, never a silent fallback.

### Unstructured artifact provider

`atlas.unstructured.artifact` computes SHA-256, UTF-8 byte length, line count, and RFC 6901 JSON Pointer extraction from inline content in Rust. It does not read arbitrary filesystem paths. Results are deterministic P0 facts with content digests; Python retains an explicit debug implementation for parity checks.

### Structural DAG provider

`atlas.structural.dag` validates unique node IDs, grounded references, acyclicity, and declared outputs before executing exact rational `const`, `add`, `sub`, `mul`, and `div` nodes in Rust. It returns topological order, values, and per-node receipts. Unknown operators and missing inputs fail explicitly. The Python debug backend uses the same wire contract.

### Native protocol

The three built-ins default to `atlas open-compute invoke` through a JSON subprocess boundary. `ATLAS_OPEN_COMPUTE_BACKEND=python` or `params.backend="python"` selects the editable debug backend. File, stdin, and NDJSON stream modes share one Rust request/result type and one Python dataclass contract. See [RUST_COMPUTE_MIGRATION.md](RUST_COMPUTE_MIGRATION.md) for the proof/test-retirement policy.

## Provider-layer responsibilities and composition

The provider layer does not execute model forward passes, install backends, infer missing evidence, or promote P3/P4 evidence to certification. It provides registration, resolution, provenance, and fail-closed composition around caller-supplied implementations.

## Remote validation

The current implementation was validated on the SSH execution host with one cgroup-selected CPU, `nice 19`, idle I/O priority, and no GPU:

- native CLI build: `cargo build --locked -p atlas-cli` exited 0 (`job-mx73klen-58fd`);
- file/stdin/NDJSON smoke and native-vs-Python parity across all four capabilities: `open_compute_smoke_ok`;
- open-compute regression with the native binary: `13 passed`;
- post-retirement targeted regression (`test_open_compute.py`, `test_panopticon.py`, `test_specimen_bridge.py`): `22 passed`;
- Lean full build including `Atlas.OpenCompute.Structural` and `Atlas.OpenCompute.Interval`: `Build completed successfully.` (`job-mx732bo4-1e45`);
- axiom audit and HTML/Markdown rendering: `audit_render_ok` (`job-mx732utv-c6f4`), with the final catalog render regenerated and verified in `job-mx73n7j0-70d9`; no `sorryAx`;
- lightweight formal package verified locally against its SHA-256 manifest.
