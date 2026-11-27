"""Versioned wire and digest tags from the packaged contract embedded by atlas-core."""
from functools import lru_cache
from importlib.resources import files
import json


@lru_cache(maxsize=1)
def _format_tags():
    source = files("atlas_runtime").joinpath("data").joinpath("worker_protocol.json")
    return json.loads(source.read_text(encoding="utf-8"))["format_tags"]


def worker_protocol_format(name: str) -> str:
    value = _format_tags()[name]
    if not isinstance(value, str) or not value:
        raise ValueError(f"worker_protocol.json requires a string at format_tags.{name}")
    return value
