"""Acceptance evidence for the non-Torch open-family execution paths."""

import pytest

from atlas_runtime import adapters


def test_black_box_entry_has_forward_readout_and_provenance():
    loaded = adapters.load("blackbox:deterministic", seed=7)
    assert loaded.manifest["execution"]["status"] == "ready"
    assert loaded.manifest["capabilities"]["torch"] is False
    first = loaded.forward([1, 2])["logits"]
    second = loaded.forward([1, 2])["logits"]
    assert first == second
    result = loaded.readout([1, 2], [2, 3])
    assert {"hit", "nll", "entropy"} <= set(result)
    assert result["provenance"]["source"] == "atlas_runtime.adapters.open_families"


def test_stateful_entry_changes_until_explicit_reset_then_replays():
    loaded = adapters.load("stateful:counter", seed=11)
    first = loaded.readout([1, 2], [2, 3])
    second = loaded.readout([1, 2], [2, 3])
    assert first["state_before"] == 0
    assert second["state_before"] == 2
    assert first["nll"] != second["nll"]
    loaded.model.reset()
    replay = loaded.readout([1, 2], [2, 3])
    assert replay["state_before"] == 0
    assert replay["nll"] == first["nll"]


def test_open_family_specs_are_visible_and_aliases_resolve():
    names = {row["name"] for row in adapters.available()}
    assert {"blackbox", "stateful", "specimen"} <= names
    assert adapters.resolve("nontorch:small").name == "blackbox"
    assert adapters.resolve("synthetic-stateful:small").name == "stateful"
    assert adapters.resolve("specimen:micro").name == "specimen"
    assert adapters.resolve("fictional:transformer").name == "specimen"


def test_specimen_family_executes_readout_live_probes_and_edits():
    loaded = adapters.load("specimen:micro", seed=5)
    assert loaded.manifest["execution"]["status"] == "ready"
    assert loaded.manifest["capabilities"]["torch"] is False
    assert loaded.manifest["capabilities"]["hooks"] is True
    assert loaded.manifest["capabilities"]["editable"] is True
    assert "attn" in loaded.roles and "ffn" in loaded.roles

    out = loaded.forward([1, 2, 3])
    assert len(out["logits"]) == 3
    readout = loaded.readout([1, 2], [2, 3])
    assert {"hit", "nll", "entropy"} <= set(readout)
    assert readout["provenance"]["fictional_stratum"] == "F2"

    # Resident LiveGeneration + live_probes run directly on the non-Torch specimen
    from atlas_runtime.live_generation import LiveGeneration
    from atlas_runtime.live_probes import run_live_probe

    live = LiveGeneration("spec-sess", "specimen:micro", loaded, "cpu", [1, 2], None, True)
    step1 = live.step(include_logits=False)
    assert step1["token_advanced"] is True
    assert step1["forward"] in ("prefill", "decode")

    leace = run_live_probe(
        live,
        {
            "action": "leace_audit",
            "module_name": "blocks.0.attn",
            "input_ids_batch": [[1, 2], [2, 3], [3, 4], [4, 5]],
            "Z": [[1.0], [0.0], [1.0], [0.0]],
        },
    )
    assert leace["status"] == "ready"
    assert leace["mechanism"]["precision"] == "P1"


def test_synthetic_rejects_path_like_location_and_unknown_kwargs():
    with pytest.raises(ValueError):
        adapters.load("blackbox:/tmp/anything")
    with pytest.raises(TypeError):
        adapters.load("blackbox:deterministic", location="forged")


def test_synthetic_token_ids_are_strict_and_bounded():
    loaded = adapters.load("blackbox:deterministic")
    with pytest.raises(TypeError):
        loaded.forward([1.0])
    with pytest.raises(TypeError):
        loaded.forward([True])
    with pytest.raises(ValueError):
        loaded.forward([17])


def test_stateful_failed_readout_does_not_advance_state_and_reset_is_manifested():
    loaded = adapters.load("stateful:counter")
    assert loaded.manifest["capabilities"]["reset"] is True
    with pytest.raises(ValueError):
        loaded.readout([1], [17])
    assert loaded.model.state == 0
    loaded.model.reset()
    assert loaded.model.state == 0
