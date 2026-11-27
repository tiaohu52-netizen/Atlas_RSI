"""在 foundry HF 工件上执行权重空间编辑程序（Atlas 提案 → 写回 → 前向对账 → 回滚）。

分工与标本实验一致：Atlas 只做数学（方向投影、漂移证书、逆程序），本执行器
负责真实动作（读 safetensors、写派生快照、可选前向）。产物全部可被
`atlas check` 复算；前向缺后端时诚实记 needs_backend，不伪造读数。

流程：
  1. 读工件索引（safetensors header，不读 payload）→ `weights.address` 编译符号表；
  2. 读目标张量 payload → 装配 `atlas.weight_edit_request/1`（父摘要按 f64 小端字节）；
  3. `component invoke --stream` 调 `weights.edit` 取提案（authority=proposal）；
  4. 证书满足容差才写派生快照（新目录，不覆盖原工件）；
  5. 可选 L2 对账：受保护输入行的真实前向 logit 漂移 vs 证书界（需 torch+transformers）；
  6. 用逆程序对编辑后矩阵再调 `weights.edit`，核对回到父摘要（回滚验证）。

用法（仓根）：
  python -I external/executors/specimen_weight_edit.py \
      --atlas target/debug/atlas.exe \
      --artifact fixtures/foundry/artifacts/task_vector_base \
      --tensor model.layers.0.mlp.down_proj.weight \
      --edit fixtures/weight_edit/edit-rank-one.json \
      --out work/weight-edit-demo

依赖：标准库 + numpy（读 safetensors）。L2 对账另需 torch/transformers；
缺失时该步记 needs_backend，其余步骤照常。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from hashlib import sha256


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def matrix_digest(values):
    """与 Rust matrix_digest 同口径：f64 小端字节序列的 SHA-256。"""
    payload = b"".join(struct.pack("<d", float(v)) for v in values)
    return "sha256:" + sha256(payload).hexdigest()


def inline(value):
    return {"kind": "inline", "value": {"schema": value["schema"], "value": value}}


class AtlasStream:
    """单进程 component invoke --stream 连接（与标本执行器同一协议）。"""

    def __init__(self, atlas: Path, receipts: Path):
        env = dict(os.environ)
        self.process = subprocess.Popen(
            [str(atlas), "component", "invoke", "--stream"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env=env)
        self.receipts = open(receipts, "w", encoding="utf-8")

    def invoke(self, operation, inputs):
        call = {"operation": operation,
                "inputs": {name: inline(value) for name, value in inputs.items()}}
        self.process.stdin.write(encode(call) + "\n")
        self.process.stdin.flush()
        row = self.process.stdout.readline()
        if not row:
            raise RuntimeError("Atlas closed the component connection before replying")
        self.receipts.write(row)
        self.receipts.flush()
        result = json.loads(row)
        if result["status"] != "ready":
            raise RuntimeError(f"{operation} 未就绪：{encode(result.get('issues'))}")
        return result["output"]["value"]

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=30)
        finally:
            self.receipts.close()


def read_safetensors_index(path: Path):
    """只读 header：张量名 → (dtype, shape)。不读 payload。"""
    with open(path, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len))
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        tensors[name] = {"dtype": entry["dtype"], "shape": entry["shape"],
                         "offsets": entry["data_offsets"]}
    return tensors, header_len


def read_tensor_f64(path: Path, entry, header_len: int):
    """按声明 dtype 读一个张量并转 f64 列表（row-major）。"""
    import numpy as np
    dtype_map = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": None,
                 "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1", "U8": "u1"}
    code = dtype_map.get(entry["dtype"])
    start, end = entry["offsets"]
    with open(path, "rb") as handle:
        handle.seek(8 + header_len + start)
        raw = handle.read(end - start)
    if entry["dtype"] == "BF16":
        # bf16 → f32：高 16 位补零。
        widened = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        array = widened.view("<f4")
    elif code is None:
        raise ValueError(f"不支持的 dtype {entry['dtype']}")
    else:
        array = np.frombuffer(raw, dtype=code)
    return array.astype(np.float64).reshape(entry["shape"]).tolist()


def flatten(matrix):
    if isinstance(matrix, list):
        out = []
        for row in matrix:
            out.extend(flatten(row))
        return out
    return [matrix]


def write_derived_snapshot(artifact: Path, out_dir: Path, tensor: str, new_values, shape):
    """写派生快照：复制工件全部文件，只替换目标张量（保持原 dtype）。"""
    import numpy as np
    if out_dir.exists():
        raise FileExistsError(f"派生快照目录已存在：{out_dir}（不覆盖既有实验）")
    out_dir.mkdir(parents=True)
    index, header_len = read_safetensors_index(artifact / "model.safetensors")
    entry = index[tensor]
    dtype_np = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}.get(entry["dtype"])
    if dtype_np is None:
        raise ValueError(f"写回暂支持 F64/F32/F16，得到 {entry['dtype']}")
    flat = np.array(flatten(new_values), dtype=np.float64).astype(dtype_np)
    with open(artifact / "model.safetensors", "rb") as handle:
        blob = handle.read()
    start, end = entry["offsets"]
    base = 8 + header_len
    patched = blob[:base + start] + flat.tobytes() + blob[base + end:]
    (out_dir / "model.safetensors").write_bytes(patched)
    for item in artifact.iterdir():
        if item.name != "model.safetensors" and item.is_file():
            (out_dir / item.name).write_bytes(item.read_bytes())
    return out_dir


def forward_drift(artifact: Path, edited_dir: Path, rows, input_ids):
    """L2 对账：受保护输入行在父/子工件上的真实 logit 漂移。

    需要 torch+transformers。缺失 ⇒ 返回 needs_backend 记录，不伪造。
    rows 是编辑请求里的受保护行（特征空间）；本对账用 input_ids 走完整前向，
    测量最后一个位置的 logits 差。受保护行与 input_ids 的对应由调用方在
    --probe-ids 里声明（每个受保护行一条提示）。
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as error:
        return {"state": "needs_backend", "reason": f"torch/transformers 不可用：{error}",
                "measured": None, "bound": None}
    torch.set_num_threads(1)
    parent = AutoModelForCausalLM.from_pretrained(str(artifact), torch_dtype=torch.float64,
                                                  local_files_only=True, attn_implementation="eager")
    child = AutoModelForCausalLM.from_pretrained(str(edited_dir), torch_dtype=torch.float64,
                                                 local_files_only=True, attn_implementation="eager")
    parent.eval(); child.eval()
    drifts = []
    with torch.no_grad():
        for ids in input_ids:
            tokens = torch.tensor([ids], dtype=torch.long)
            lp = parent(tokens).logits[0, -1]
            lc = child(tokens).logits[0, -1]
            drifts.append(float((lc - lp).norm(p=2)))
    return {"state": "measured", "measured": drifts,
            "max_drift": max(drifts) if drifts else 0.0}


def certify_transfer(atlas, predictions_path: Path, observations_path: Path, out_dir: Path,
                     axis_evidence_path: Path | None = None):
    """逐量替代证书：把已封存的预报/实测对装配成 substitution_request，
    调 `foundry.substitute` 重算判定。四条判据缺哪条记哪条，不外推。

    判据映射（诚实口径）：
      1. 独立真值：预报是事前理论值，truth_ref 指向预报文件行，
         tolerance_source 指向预报自带的 tolerance 字段；
      2. 单轴孪生：V 编辑轴（v_edit）。孪生指纹需两次真实前向
         （axis_twins 重算），无 torch 时**不伪造**：axis_realized=None
         ⇒ 判据 Missing ⇒ 整量 undetermined。有后端时用 --axis-evidence
         提供 {axis: bool} 的实测指纹结论；
      3. 真实锚点留出对账：anchor_measured=实测，anchor_expected=预报，
         anchor_tolerance=预报容差；
      4. 适用域：预报的 prediction_scope（缺省 ⇒ 域未声明 ⇒ undetermined）。

    预期诚实结果：无 axis 证据时 16 量全部 undetermined（判据 2 缺）。
    这不是失败——它精确指出「虚构≡真实」还差哪一步证据。
    """
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    observations = json.loads(observations_path.read_text(encoding="utf-8"))
    observed = {row["case_id"]: row for row in observations.get("observations", [])}
    scope = predictions.get("prediction_scope") or ""
    axis_evidence = {}
    if axis_evidence_path:
        axis_evidence = json.loads(axis_evidence_path.read_text(encoding="utf-8"))
    rows = []
    for index, pred in enumerate(predictions.get("predictions", [])):
        case_id = pred["case_id"]
        obs = observed.get(case_id)
        rows.append({
            "quantity": pred["target"],
            "location": case_id,
            "truth_ref": f"{predictions_path.name}#/predictions/{index}",
            "tolerance_source": f"{predictions_path.name}#/predictions/{index}/tolerance",
            "axis": "v_edit",
            "axis_realized": axis_evidence.get("v_edit"),
            "anchor_measured": obs["value"] if obs else None,
            "anchor_expected": pred["value"],
            "anchor_tolerance": pred.get("tolerance"),
            "domain": scope or None,
            "in_domain": bool(scope),
            "verdict": "undetermined",
            "provenance": f"specimen_transfer:{predictions_path.name}+{observations_path.name}",
        })
    request = {
        "generator": "specimen_weight_edit.py",
        "generator_version": "1",
        "spec_digest": predictions.get("model_digest", ""),
        "anchor_digest": observations.get("model_digest", ""),
        "rows": rows,
    }
    certificate = atlas.invoke("foundry.substitute", {"request": request})
    (out_dir / "substitution-certificate.json").write_text(encode(certificate), encoding="utf-8")
    return certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, help="foundry HF 工件目录（编辑路径必需）")
    parser.add_argument("--tensor", help="目标张量名（编辑路径必需）")
    parser.add_argument("--edit", type=Path,
                        help="编辑声明 JSON：{id, edits:[...], preservation:[...], drift_tolerance, numeric_tolerance}")
    parser.add_argument("--probe-ids", type=Path, help="L2 对账提示 JSON：[[token,...],...]")
    parser.add_argument("--certify", action="store_true",
                        help="只签发替代证书（消费 --predictions/--observations），不做编辑")
    parser.add_argument("--predictions", type=Path, help="已封存预报 atlas.specimen_transfer/1")
    parser.add_argument("--observations", type=Path, help="已封存实测 atlas.specimen_transfer/1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.certify:
        if not args.predictions or not args.observations:
            raise SystemExit("--certify 需要 --predictions 与 --observations")
        args.out.mkdir(parents=True, exist_ok=True)
        atlas = AtlasStream(args.atlas, args.out / "receipts.ndjson")
        try:
            certificate = certify_transfer(atlas, args.predictions, args.observations, args.out)
            print(encode({"state": "certified", "counts": certificate["counts"]}))
        finally:
            atlas.close()
        return

    if not args.artifact or not args.tensor or not args.edit:
        raise SystemExit("编辑路径需要 --artifact --tensor --edit")

    args.out.mkdir(parents=True, exist_ok=True)
    safetensors = args.artifact / "model.safetensors"
    index, header_len = read_safetensors_index(safetensors)
    if args.tensor not in index:
        raise SystemExit(f"工件没有张量 {args.tensor}")
    entry = index[args.tensor]
    if len(entry["shape"]) != 2:
        raise SystemExit(f"目标张量秩 {len(entry['shape'])} 不是矩阵")
    rows, cols = entry["shape"]

    atlas = AtlasStream(args.atlas, args.out / "receipts.ndjson")
    try:
        # 1. 符号表：索引级寻址（真值指针可选，由编辑声明携带）。
        declaration = json.loads(args.edit.read_text(encoding="utf-8"))
        address_request = {
            "schema": "atlas.weight_address_request/1",
            "index": {"schema": "atlas.weight_index/1", "origin": str(args.artifact),
                      "kind": "safetensors", "metadata": {},
                      "tensors": {name: meta["shape"] for name, meta in index.items()}},
            "truth_pointers": declaration.get("truth_pointers", []),
            "identifiability": declaration.get("identifiability", []),
        }
        book = atlas.invoke("weights.address", {"request": address_request})
        (args.out / "address-book.json").write_text(encode(book), encoding="utf-8")

        # 2. 父矩阵 + 编辑请求。
        parent_matrix = flatten(read_tensor_f64(safetensors, entry, header_len))
        request = {
            "schema": "atlas.weight_edit_request/1",
            "id": declaration["id"],
            "target": args.tensor,
            "parent_matrix": parent_matrix,
            "rows": rows, "cols": cols,
            "parent_digest": matrix_digest(parent_matrix),
            "edits": declaration["edits"],
            "preservation": declaration.get("preservation", []),
            "drift_tolerance": declaration["drift_tolerance"],
            "numeric_tolerance": declaration["numeric_tolerance"],
        }
        for edit in request["edits"]:
            edit.setdefault("target", args.tensor)
        for constraint in request["preservation"]:
            constraint.setdefault("target", args.tensor)
        (args.out / "edit-request.json").write_text(encode(request), encoding="utf-8")

        # 3. Atlas 提案。
        result = atlas.invoke("weights.edit", {"request": request})
        (args.out / "edit-result.json").write_text(encode(result), encoding="utf-8")
        if result["authority"] != "proposal":
            raise RuntimeError("Atlas 返回了非 proposal 权限；拒绝执行")
        if not result["all_within_tolerance"]:
            (args.out / "verdict.json").write_text(encode(
                {"state": "rejected", "reason": "漂移证书超出声明容差；不写回"}), encoding="utf-8")
            return

        # 4. 写派生快照（调用方动作，不在 Atlas 内）。
        edited_dir = args.out / "edited-artifact"
        write_derived_snapshot(args.artifact, edited_dir, args.tensor,
                               result["result_matrix"], entry["shape"])

        # 5. 回滚验证：逆程序对编辑后矩阵重放，必须回到父摘要。
        inverse = result["inverse"]
        rollback_request = {
            "schema": "atlas.weight_edit_request/1",
            "id": inverse["id"], "target": inverse["target"],
            "parent_matrix": result["result_matrix"],
            "rows": rows, "cols": cols,
            "parent_digest": inverse["parent_digest"],
            "edits": inverse["edits"], "preservation": inverse["preservation"],
            "drift_tolerance": inverse["drift_tolerance"],
            "numeric_tolerance": inverse["numeric_tolerance"],
        }
        rollback = atlas.invoke("weights.edit", {"request": rollback_request})
        (args.out / "rollback-result.json").write_text(encode(rollback), encoding="utf-8")
        rollback_ok = rollback["result_digest"] == request["parent_digest"]

        # 6. 可选 L2 对账。
        l2 = {"state": "not_requested"}
        if args.probe_ids:
            probe_ids = json.loads(args.probe_ids.read_text(encoding="utf-8"))
            l2 = forward_drift(args.artifact, edited_dir, request["preservation"], probe_ids)
            if l2["state"] == "measured":
                bound = max((c["protected_drift_bound"] for c in result["certificates"]), default=0.0)
                l2["bound"] = bound
                l2["within_bound"] = l2["max_drift"] <= bound + request["numeric_tolerance"]
        (args.out / "l2-drift.json").write_text(encode(l2), encoding="utf-8")

        verdict = {"state": "executed", "rollback_restores_parent": rollback_ok,
                   "parent_digest": request["parent_digest"],
                   "result_digest": result["result_digest"],
                   "l2": l2["state"],
                   "certificates_within_tolerance": result["all_within_tolerance"]}
        (args.out / "verdict.json").write_text(encode(verdict), encoding="utf-8")
        print(encode(verdict))
    finally:
        atlas.close()


if __name__ == "__main__":
    sys.exit(main())