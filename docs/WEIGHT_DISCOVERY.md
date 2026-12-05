# Weight discovery without family registration

`atlas.weight_structure/1` is the compatibility path for the data-driven tensor-name matcher. It is useful when an existing naming rule applies, but tensor names are not a universal model language.

`atlas.weight_discovery/1` is the index-only mathematical discovery path. It consumes `atlas.weight_index/1` and does not read tensor payloads, instantiate a model, or run a forward pass.

```text
atlas.weight_index/1
 -> weights.discover
 -> atlas.weight_discovery/1
```

The discovery path uses names only as locators and grouping hints. Its candidate evidence comes from:

- repeated numeric path coordinates and their cardinalities;
- repeated shape bundles;
- shape-only matrix contraction compatibility;
- exact `.scale`/`.weight` pairing and integer shape ratios;
- shape cohort frequency.

For example, on the DeepSeek-V4.1-Flash-1017 index it observed numeric coordinate cardinalities of 40 and 384 under `layers`, 3 and 128 under `mtp`, and 32 under `vision.blocks`. It found 15,360 shape-consistent two-coordinate bundles under `layers`, 384 under `mtp`, 47,589 shape-compatible scale pairs, and 54 distinct shape cohorts. These are index-level candidates. They do not by themselves prove layer semantics, router semantics, expert usage, Engram execution, or forward topology.

The output intentionally keeps shape alternatives and limitations. A matrix compatibility entry says only that the left matrix's final dimension equals the right matrix's first dimension; it does not assert that a graph edge connects those tensors. A numeric cardinality match says only that an observed coordinate cardinality also appears as a tensor dimension; it does not name that axis.

Use the generic component route:

```bash
atlas component invoke request.json --out result.json
atlas check result.json --json --kind weight_discovery
```

The operation is deterministic and read-only. A future `model_graph` producer can cross-check these candidates with `atlas-structure` repeated blocks, open patterns, shape constraints, and equation rendering. A disagreement between index-only and graph evidence must remain visible as a conflict.
