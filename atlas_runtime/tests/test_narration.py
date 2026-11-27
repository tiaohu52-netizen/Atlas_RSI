"""规定转述卡的合同测试：字段约束、摘要绑定、三态不折叠、经事件流出门。"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas_runtime.narration import build, emit, sha256_of_text
from pathlib import Path
import hashlib

import pytest


def test_card_requires_real_evidence_binding_and_known_tiers():
    card = build("receipt", sha256_of_text("回执字节"), "P1", "undetermined",
                 "缺参照，结论未定", "两次读数口径不同，不可比；补同口径配对即可裁定。",
                 next_action="atlas check <回执.json>",
                 conditions={"object": "fixture", "measurement": "receipt", "run": "test"})
    assert card["evidence_digest"].startswith("sha256:")
    assert len(card["evidence_digest"]) == 7 + 64
    conditions = {"object": "fixture", "measurement": "receipt", "run": "test"}
    with pytest.raises(ValueError):
        build("receipt", "deadbeef", "P1", "undetermined", "t", "b", conditions=conditions)
    with pytest.raises(ValueError):
        build("receipt", sha256_of_text("x"), "P9", "undetermined", "t", "b", conditions=conditions)
    with pytest.raises(ValueError):
        build("receipt", sha256_of_text("x"), "P1", "接近成立", "t", "b", conditions=conditions)
    with pytest.raises(ValueError):
        build("receipt", sha256_of_text("x"), "P1", "undetermined", " ", "b", conditions=conditions)
    with pytest.raises(ValueError):
        build("receipt", sha256_of_text("x"), "P3", "certified", "t", "b", conditions=conditions)
    with pytest.raises(ValueError):
        build("receipt", sha256_of_text("x"), "P1", "undetermined", "t", "b",
              conditions={"model": " "})
    with pytest.raises(ValueError):
        build("receipt", sha256_of_text("x"), "P1", "undetermined", "t", "b")


def test_quickstart_card_binds_committed_evidence():
    root = Path(__file__).resolve().parents[2]
    card = json.loads((root / "fixtures/quickstart/card.json").read_text(encoding="utf-8"))
    evidence = (root / "fixtures/quickstart/evidence.json").read_bytes()
    assert card["evidence_digest"] == "sha256:" + hashlib.sha256(evidence).hexdigest()


def test_emit_publishes_narration_record_through_event_stream():
    card = build("probe", sha256_of_text("事件字节"), "P0", "certified",
                 "翻转余量被证书覆盖", "margin 落在认证区间内。",
                 conditions={"model": "fixture", "session": "s-1"})
    with tempfile.TemporaryDirectory() as workdir:
        stream = Path(workdir) / "events.ndjson"
        emit(stream, card)
        first, cursor = Path(os.environ.get("ATLAS_STREAM", stream)).read_text(
            encoding="utf-8"), None
        row = json.loads(first.splitlines()[0])
        assert row["narration"]["status"] == "certified"
        assert row["narration"]["evidence_digest"] == card["evidence_digest"]
        assert row["narration"]["conditions"] == {"model": "fixture", "session": "s-1"}
