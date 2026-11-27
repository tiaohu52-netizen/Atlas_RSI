"""A third-party distribution supplies both the goal and its execution entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import pytest

ROOT=Path(__file__).resolve().parents[2]


def test_installed_question_is_discovered_without_import_and_runs_only_when_selected(tmp_path):
    binary=Path(os.environ.get("ATLAS_BIN",""))
    if not binary.is_file():
        pytest.skip("requires the native Atlas CLI")
    work=tmp_path/"work"
    work.mkdir()
    question="a new scientific target "+uuid.uuid4().hex
    marker=tmp_path/"executed"
    env=dict(os.environ,ATLAS_ROOT=str(ROOT),ATLAS_WORK=str(work),ATLAS_PYTHON=sys.executable,
             ATLAS_TMPDIR=str(tmp_path/"tmp"),PYTHONPATH=os.pathsep.join([str(tmp_path),str(ROOT)]))
    env.pop("ATLAS_RESEARCH_CONTEXT",None)
    module=tmp_path/"portable_study.py"
    module.write_text(f"from pathlib import Path\n"
                      f"def evaluate(worker,request):\n    Path({str(marker)!r}).write_text('yes')\n    return 3\n"
                      "evaluate.output_schema='portable.answer/1'\n",encoding="utf8")
    dist=tmp_path/"portable_study-1.dist-info"
    dist.mkdir()
    (dist/"METADATA").write_text("Metadata-Version: 2.1\nName: portable-study\nVersion: 1\n",encoding="utf8")
    (dist/"entry_points.txt").write_text("[atlas.worker_ops]\nportable_study=portable_study:evaluate\n",encoding="utf8")
    (dist/"atlas_worker_ops.json").write_text(json.dumps({"portable_study":{"ports":{"output":"portable.answer/1"},
        "required":[],"goals":[question],"effect":"pure"}}),encoding="utf8")
    def call(*args):
        p=subprocess.run([str(binary.resolve()),*args,"--json"],capture_output=True,check=True,env=env,cwd=tmp_path,timeout=90)
        return json.loads(p.stdout)
    assert call("agent","derive","--goal",question)["plan"]["status"]=="ready"
    assert not marker.exists()
    assert call("agent","research","--goal",question)["result"]["values"]["portable.answer/1"]==3
    assert marker.read_text()=="yes"
