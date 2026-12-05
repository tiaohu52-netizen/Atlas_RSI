"""A degraded episode must not pin the schema layer off for the rest of the process.

The validator cache used to hold the *availability* decision: one call made while the
standard validator was unavailable cached ``None`` for that kind, and the cache outlived
the degraded episode.  Every later validation of that kind then reported
"validator-unavailable: jsonschema 未安装，schema 层未执行" even though the standard
validator was available again.

Both halves are pinned here: the degraded episode must still be reported honestly, and
the same kind must validate again once the episode is over.
"""
from __future__ import annotations

import atlas_runtime.schema as schema


def test_a_degraded_episode_does_not_pin_the_validator_off(monkeypatch):
    assert schema._validator("bundle") is not None

    monkeypatch.setattr(schema, "HAVE_JSONSCHEMA", False)
    schema._validator.cache_clear()
    assert schema.validate("bundle", {}) == [
        "validator-unavailable: jsonschema 未安装，schema 层未执行"
    ]

    monkeypatch.undo()
    assert schema._validator("bundle") is not None, (
        "一次降级把 bundle 的校验器永久钉成了「未执行」"
    )


def test_a_degraded_episode_does_not_pin_the_root_validator_off(monkeypatch):
    kind = next(iter(schema.ROOT_SCHEMA_IDS))
    assert schema._root_validator(kind) is not None

    monkeypatch.setattr(schema, "HAVE_JSONSCHEMA", False)
    schema._root_validator.cache_clear()
    assert schema.validate_root(kind, {}) == [
        "validator-unavailable: jsonschema 未安装，root schema 层未执行"
    ]

    monkeypatch.undo()
    assert schema._root_validator(kind) is not None, (
        "一次降级把 root 校验器永久钉成了「未执行」"
    )
