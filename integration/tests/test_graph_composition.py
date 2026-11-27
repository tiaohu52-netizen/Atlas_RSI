import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import pytest

ROOT=Path(__file__).resolve().parents[2]


def run_composition(directory, executable):
    out = Path(directory)
    out.mkdir(parents=True,exist_ok=True)
    template=json.loads((ROOT/"examples/compose-onnx.json").read_bytes())
    template["steps"][0]["request"]["directory"]=str(out/"models")
    template["steps"][1]["request"]["specimen_dir"]=str(out/"fits")
    path=out/"request.json"
    path.write_text(json.dumps(template),encoding="utf8")
    def agent(*args):
        result=subprocess.run([str(executable),"agent",*map(str,args),"--root",str(out/"tasks"),"--json"],
                              cwd=ROOT,capture_output=True,text=True,encoding="utf8",timeout=150)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    agent("research",path)
    ident=template["id"]
    deadline=time.monotonic()+240
    while time.monotonic()<deadline:
        steps=agent("show",ident)["steps"]
        completed=[s["attempts"][-1] for s in steps if s["attempts"] and s["attempts"][-1].get("ended_ms")]
        assert all(a["status"]=="ready" for a in completed),completed
        if len(completed)==2:
            break
        time.sleep(.5)
    else:
        raise TimeoutError("composition")
    def body(step):
        r=agent("result",ident,step,"--value")
        return r.get("value",r)
    composed, measured = body("compose"), body("observe")
    artifact = Path(composed["model"])
    assert artifact.stem==hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert composed["added_outputs"]==["negated","selected"]
    e=measured["experiment"]
    leaves=e["specimen"]["readout"]["leaves"]
    assert [l["path"] for l in leaves]==[["sum"],["negated"],["selected"]]
    for row in e["trials"]:
        x=[float("values[%d]"%i in row["changed"]) for i in range(2)]
        y=[v if "switch[%d]"%i in row["changed"] else -v for i,v in enumerate(x)]
        assert row["observed"]==[sum(y),-x[0],-x[1],*y]
    assert measured["replay"]["consistent"]
    (out/"measured.json").write_text(json.dumps(measured,indent=2),encoding="utf8")
    return dict(graph_sha256=artifact.stem, added_outputs=composed["added_outputs"], readout=leaves,
                direct_comparisons=len(e["trials"]), actual_forwards=measured["model_forward_calls"],
                replay=measured["replay"])


@pytest.mark.skipif(not os.environ.get("ATLAS_BIN") or importlib.util.find_spec("onnx") is None,
                    reason="requires native Atlas and optional ONNX")
def test_agent_constructs_and_measures_an_open_graph(tmp_path):
    run_composition(tmp_path,os.environ["ATLAS_BIN"])


def test_composed_graph_and_derived_outputs_follow_the_selected_work_directory(tmp_path,monkeypatch):
    pytest.importorskip("onnx")
    from atlas_runtime.specimens.onnx_model import materialize
    monkeypatch.setenv("ATLAS_WORK",str(tmp_path))
    req = json.loads((ROOT/"examples/compose-onnx.json").read_bytes())["steps"][0]["request"]
    original = materialize(dict(req, intermediates=[]))
    assert Path(original["model"]).parent == tmp_path/"constructed"
    derived = materialize({"source":original["model"], "intermediates":["selected"]})
    assert derived["added_outputs"] == ["selected"] and original["model"] != derived["model"]
    assert Path(original["model"]).exists()


def test_materialized_standard_definition_owns_the_external_values_it_was_given(tmp_path):
    onnx=pytest.importorskip("onnx")
    import numpy as np
    from google.protobuf.json_format import MessageToDict
    from onnx import TensorProto,helper,numpy_helper
    from onnx.reference import ReferenceEvaluator
    from atlas_runtime.specimens.onnx_model import materialize

    value=numpy_helper.from_array(np.asarray([3.5],dtype=np.float32),"value")
    graph=helper.make_graph([helper.make_node("Neg",["value"],["out"])],"constant graph",[],
                            [helper.make_tensor_value_info("out",TensorProto.FLOAT,[1])],[value])
    original=tmp_path/"graph"
    onnx.save_model(helper.make_model(graph),original,save_as_external_data=True,all_tensors_to_one_file=True,
                    location="table.data",size_threshold=0)
    definition=MessageToDict(onnx.load(original,format="protobuf",load_external_data=False))
    built=materialize(dict(definition=definition,external_data_dir=tmp_path,directory=tmp_path/"constructed"))
    (tmp_path/"table.data").unlink()
    assert ReferenceEvaluator(onnx.load(built["model"])).run(None,{})[0].tolist()==[-3.5]
