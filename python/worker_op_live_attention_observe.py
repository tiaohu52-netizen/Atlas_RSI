"""Ask the native host for one read of an already-open model session."""

import json
from pathlib import Path
import subprocess

from atlas_runtime.attention_observation_contract import OBSERVATION_SCHEMA


operation_description = "向原生宿主请求一次已打开会话的注意力读数，按钉住的边界、位置与修订号核对回执后交出观察。"
operation_when_not = "它只读常驻前缀、不接受调用方自带的前向输入；宿主回执与钉住的边界不一致时直接报错，要重新取会话状态；会话没打开或没有原生宿主时不可用。"

operation_effect = "read"
operation_required = ["session"]
operation_ports = {"output": OBSERVATION_SCHEMA}
operation_goals = [
   "向原生宿主请求已开会话的一次注意力读数", "常驻会话注意力读取", "read attention once from an already open host session",
   "live attention observation from the resident session", "已开会话的注意力读取"]
operation_context = {"session": "/session"}
operation_context_optional = {"session_root": "/session_root", "boundary": "/boundary", "boundary_version": "/version",
                              "position": "/position", "expected_model": "/model", "expected_revision": "/revision",
                              "device": "/device", "expected_readout_revision": "/readout_revision"}
operation_subject = "/subject"
operation_source_calls = 1
operation_evidence_check = "atlas_runtime.attention_observation_contract:verify_observation"


def _native_request(executable, root, request):
    args = [executable, "agent", "live", "-", "--json"]
    if root is not None:
        args.extend(["--root", str(root)])
    run = subprocess.run(args, input=json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                         capture_output=True, check=False)
    if run.returncode:
        raise ValueError(run.stderr.decode("utf-8", errors="replace").strip() or "native live request failed")
    response = json.loads(run.stdout)
    if not isinstance(response, dict) or response.get("session") != request["session"]:
        raise ValueError("native live response does not attest the selected session")
    return response


def op_live_attention_observe(worker, request):
    from atlas_runtime.paths import native_executable

    allowed = {"session", "session_root", "boundary", "boundary_version", "version", "position", "expected_model", "expected_revision",
               "expected_readout_revision", "device", "calls", "retain", "max_retained_bytes", "op", "id"}
    if request.keys() - allowed:
        raise ValueError("live attention reads the resident prefix from the host without caller-supplied forward inputs")
    session = request["session"]
    if not isinstance(session, str) or not session.strip():
        raise ValueError("live attention requires the host's open session ID")
    root = request.get("session_root")
    if root is not None:
        if not isinstance(root, str) or not root.strip():
            raise ValueError("session_root must identify the native host task directory")
        root = Path(root).expanduser().resolve()
    candidates = [request[key] for key in ("boundary", "boundary_version") if request.get(key) is not None]
    # Native requests carry a string Worker protocol version, independently of the live revision.
    if type(request.get("version")) is int:
        candidates.append(request["version"])
    boundary = candidates[0] if candidates else None
    if any(value != boundary for value in candidates):
        raise ValueError("boundary and boundary_version refer to different host revisions")
    revision = request.get("expected_revision")
    if type(revision) is int:
        if boundary is not None and boundary != revision:
            raise ValueError("numeric revision differs from the selected live boundary")
        boundary, revision = revision, None
    position = request.get("position")
    for key, value in (("boundary", boundary), ("position", position)):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"live {key} must be a nonnegative integer")
    study = {"method": "attention_observe"}
    study.update({key: request[key] for key in ("calls", "retain", "max_retained_bytes", "expected_model",
                                              "expected_readout_revision", "device")
                  if key in request and (key != "device" or request[key] != "auto")})
    if revision is not None:
        study["expected_revision"] = revision
    executable = native_executable()
    status = None
    if boundary is None or position is None:
        status = _native_request(executable, root, {"action": "status", "session": session})
        boundary = status["revision"] if boundary is None else boundary
        position = status["position"] if position is None else position
        if "readout_revision" in status:
            study.setdefault("expected_readout_revision", status["readout_revision"])
    state = _native_request(executable, root, {"action": "research", "session": session, "expected_revision": boundary,
                                              "expected_position": position, "study": study})
    research = state["research"]
    value = research["observation"]
    subject = value["subject"]
    if (research.get("committed") is not False or research.get("prediction_invalidated") is not False
            or research.get("method") != study["method"] or value.get("schema") != OBSERVATION_SCHEMA
            or any(receipt.get("root_forward_calls", receipt.get("model_forward_calls")) != 1 for receipt in (research, value))
            or (state.get("revision"), state.get("position")) != (boundary, position)
            or (subject.get("session"), subject.get("boundary"), subject.get("position")) != (session, boundary, position)
            or value.get("resident_replay", {}).get("input_ids") != state.get("tokens")):
        raise ValueError("native live attention receipt differs from the pinned read boundary")
    if status is not None and any(state.get(field) != status.get(field) for field in ("tokens", "weight_chain", "readout_revision")):
        raise ValueError("native live state changed after the boundary was selected")
    value["native_host"] = {"session_root": str(root) if root is not None else None, "status_reads": int(status is not None),
                            "research_requests": 1}
    return [{"done": {"output": {"schema": OBSERVATION_SCHEMA, "value": value}, "n_forward": research["root_forward_calls"],
                      "n_rows": len(value["events"]), "device": state["device"]}}]
