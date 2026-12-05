#!/usr/bin/env python3
"""Execute one Atlas-approved Prism training request and retain raw NDJSON evidence.

This executor deliberately contains no training mathematics and no configuration defaults.
Every training field comes from the caller's Atlas plan. Derived metrics belong to Atlas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REQUIRED_PLAN_FIELDS = (
    "schema",
    "id",
    "model",
    "adapter",
    "windows",
    "train_ctx",
    "lr",
    "kl_beta",
    "max_grad_norm",
    "dry_run",
    "output",
)
REQUIRED_STEP_FIELDS = ("lr", "kl_beta", "max_grad_norm", "dry_run")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _emit(handle, event: str, **payload: Any) -> None:
    row = {"event": event, "at_ms": int(time.time() * 1000), **payload}
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def _validate_plan(plan: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_PLAN_FIELDS if key not in plan]
    if missing:
        raise ValueError(f"training plan missing fields: {', '.join(missing)}")
    if plan["schema"] != "atlas.training_run_request/1":
        raise ValueError(f"unsupported training plan schema: {plan['schema']!r}")
    if not isinstance(plan["windows"], str) or not Path(plan["windows"]).is_file():
        raise ValueError("plan.windows must name an existing window manifest")
    if not isinstance(plan["model"], str) or not Path(plan["model"]).is_file():
        raise ValueError("plan.model must name an existing model file")
    if not isinstance(plan["adapter"], str) or not Path(plan["adapter"]).is_file():
        raise ValueError("plan.adapter must name an existing adapter initialization")
    if not isinstance(plan["output"], str) or not plan["output"]:
        raise ValueError("plan.output must be a non-empty path")
    if int(plan["train_ctx"]) <= 0:
        raise ValueError("plan.train_ctx must be positive")
    authority = plan.get("authority")
    if not isinstance(authority, dict) or authority.get("status") != "approved":
        raise ValueError("plan.authority.status must be approved")
    for key in REQUIRED_STEP_FIELDS:
        if key not in plan:
            raise ValueError(f"plan missing rl_step field: {key}")
    lineage = plan.get("lineage")
    if not isinstance(lineage, dict):
        raise ValueError("plan.lineage is required")
    if lineage.get("base_model") != plan["model"] or lineage.get("root_model") != plan["model"]:
        raise ValueError("training lineage must be base-derived")
    if lineage.get("initialization") == "fresh":
        if lineage.get("parent_adapter") is not None:
            raise ValueError("fresh training lineage must not name a parent adapter")
    elif lineage.get("initialization") == "continued":
        if not lineage.get("parent_adapter") or not lineage.get("parent_run_id") or not lineage.get("parent_adapter_sha256"):
            raise ValueError("continued training lineage requires parent_adapter, parent_run_id, and parent_adapter_sha256")
        if lineage.get("parent_adapter") != plan["adapter"]:
            raise ValueError("continued parent_adapter must equal the input adapter")
    else:
        raise ValueError("training lineage initialization must be fresh or continued")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_adapter_seed(plan: dict[str, Any], model_sha256: str) -> str:
    adapter = Path(plan["adapter"])
    adapter_sha256 = _sha256(adapter)
    if plan.get("lineage", {}).get("initialization") == "continued":
        if plan["lineage"].get("parent_adapter_sha256") != adapter_sha256:
            raise ValueError("continued parent adapter digest does not match")
        return adapter_sha256
    meta_path = Path(plan["adapter"] + ".meta.json")
    if not meta_path.is_file():
        raise ValueError(f"missing fresh-adapter metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != "atlas.bonsai.lora_seed/1":
        raise ValueError("adapter metadata has an unsupported schema")
    if Path(meta.get("adapter", "")).resolve() != adapter.resolve():
        raise ValueError("adapter metadata names a different adapter")
    if Path(meta.get("base_model", "")).resolve() != Path(plan["model"]).resolve():
        raise ValueError("adapter metadata names a different base model")
    if meta.get("base_model_sha256") != model_sha256:
        raise ValueError("adapter metadata base-model digest does not match")
    if meta.get("adapter_sha256") != adapter_sha256:
        raise ValueError("adapter digest does not match its fresh-initialization metadata")
    return adapter_sha256


def _hardware_snapshot():
    try:
        proc = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,name,driver_version,utilization.gpu,power.draw,power.limit,temperature.gpu,memory.used,memory.total,clocks.sm', '--format=csv'], capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _engine_args(plan: dict[str, Any], engine: str) -> list[str]:
    train_ctx = int(plan["train_ctx"])
    return [
        engine,
        "--model", plan["model"],
        "--lora", plan["adapter"],
        "--train-lora",
        "--inf-ctx", str(int(plan.get("inf_ctx", max(2048, train_ctx + 512)))),
        "--train-ctx", str(train_ctx),
        "--max-seq", str(int(plan.get("max_seq", 1))),
        "--gpu-layers", str(int(plan.get("gpu_layers", 99))),
    ]


def run(plan_path: Path, engine_path: Path, out_dir: Path, telemetry_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _validate_plan(plan)
    model_sha256 = _sha256(Path(plan["model"]))
    adapter_sha256 = _validate_adapter_seed(plan, model_sha256)
    output_state_base = Path(plan["output"] + ".opt")
    input_state_base = None
    reset_optimizer = bool(plan.get("reset_optimizer")) or os.environ.get("ATLAS_RESET_OPT", "0") == "1"
    if plan["lineage"].get("initialization") == "continued" and not reset_optimizer:
        input_state_base = Path(plan["adapter"] + ".opt")
        if not Path(str(input_state_base) + ".bin").is_file() or not Path(str(input_state_base) + ".json").is_file():
            raise ValueError("continued training requires the parent optimizer state")
    engine_path = engine_path.resolve()
    if not engine_path.is_file():
        raise ValueError(f"engine does not exist: {engine_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    windows_doc = json.loads(Path(plan["windows"]).read_text(encoding="utf-8"))
    windows = windows_doc["windows"]
    if not isinstance(windows, list) or not windows:
        raise ValueError("window manifest contains no windows")
    if int(windows_doc["train_ctx"]) != int(plan["train_ctx"]):
        raise ValueError("plan.train_ctx differs from window manifest train_ctx")

    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(engine_path.parent) + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    if "LLAMA_TRAIN_FLASH_PREFIX" in plan:
        env["LLAMA_TRAIN_FLASH_PREFIX"] = str(plan["LLAMA_TRAIN_FLASH_PREFIX"])
    if "LLAMA_TRAIN_FUSED_GDN" in plan:
        env["LLAMA_TRAIN_FUSED_GDN"] = str(plan["LLAMA_TRAIN_FUSED_GDN"])
    if plan.get("loop") is not None:
        env["LLAMA_WORLD_AGENT_LOOP"] = str(plan["loop"])

    started = time.monotonic()
    with telemetry_path.open("w", encoding="utf-8") as telemetry:
        _emit(telemetry, "run_start", run_id=plan["id"], engine=str(engine_path),
              model=plan["model"], adapter=plan["adapter"], windows=plan["windows"],
              authority=plan.get("authority"), dry_run=bool(plan["dry_run"]))
        stderr_path = out_dir / "engine.stderr.log"
        stderr_file = stderr_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            _engine_args(plan, str(engine_path)),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            env=env,
        )

        def call(request: dict[str, Any]) -> dict[str, Any]:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine closed rc={proc.poll()}; see {stderr_path}")
            reply = json.loads(line)
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error"))
            return reply

        try:
            info = call({"op": "info"})
            _emit(telemetry, "engine_info", info=info)
            loaded_state = None
            if reset_optimizer:
                _emit(telemetry, "reset_optimizer", reason="fresh Adam state; momentum not carried across blocks")
            if input_state_base is not None:
                loaded_state = call({"op": "load_opt_state", "path": str(input_state_base)})
                _emit(telemetry, "load_opt_state", state=loaded_state)
            local_steps = max(1, int(os.environ.get("ATLAS_LOCAL_STEPS", "1")))
            decay = float(os.environ.get("ATLAS_LR_DECAY", "0.7"))
            step = None
            for local_index in range(local_steps):
                step_request = {
                    "op": "rl_step",
                    "windows": windows,
                    "lr": float(plan["lr"]) * (decay ** local_index),
                    "kl_beta": float(plan["kl_beta"]),
                    "max_grad_norm": float(plan["max_grad_norm"]),
                    "dry_run": bool(plan["dry_run"]),
                }
                for key in ("wd", "beta1", "beta2", "eps", "kl_clip"):
                    if key in plan:
                        step_request[key] = plan[key]
                if plan.get("dump_grads"):
                    step_request["dump_grads"] = str(plan["dump_grads"])
                step = call(step_request)
                _emit(telemetry, "rl_step", local_index=local_index,
                      lr=step_request["lr"], step=step)
            saved = None
            saved_state = None
            if not plan["dry_run"]:
                saved = call({"op": "save_lora", "path": plan["output"]})
                _emit(telemetry, "save_lora", saved=saved)
                saved_state = call({"op": "save_opt_state", "path": str(output_state_base)})
                _emit(telemetry, "save_opt_state", state=saved_state)
            proc.stdin.close()
            proc.wait(timeout=120)
            stderr_file.close()
            receipt = {
                "schema": "atlas.training_run_receipt/1",
                "run_id": plan["id"],
                "plan": plan,
                "engine": str(engine_path),
                "engine_sha256": _sha256(engine_path),
                "model_sha256": model_sha256,
                "adapter_sha256": adapter_sha256,
                "hardware": _hardware_snapshot(),
                "info": info,
                "step": step,
                "saved": saved,
                "optimizer_state": {
                    "input": str(input_state_base) if input_state_base is not None else None,
                    "output": str(output_state_base),
                    "loaded": loaded_state,
                    "saved": saved_state,
                },
                "wall_s": time.monotonic() - started,
                "telemetry": str(telemetry_path),
                "engine_stderr": str(out_dir / "engine.stderr.log"),
            }
            _write_json(out_dir / "run-receipt.json", receipt)
            _emit(telemetry, "run_end", status="ok", wall_s=receipt["wall_s"],
                  receipt=str(out_dir / "run-receipt.json"))
            return receipt
        except BaseException as exc:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            stderr_file.close()
            _emit(telemetry, "run_end", status="error", error=f"{type(exc).__name__}: {exc}")
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prism_train")
    parser.add_argument("--plan", required=True, help="Atlas-approved atlas.training_run_request/1 JSON")
    parser.add_argument("--engine", required=True, help="Path to llama-rl-engine")
    parser.add_argument("--out", required=True, help="Run output directory")
    parser.add_argument("--telemetry", required=True, help="Raw NDJSON event path")
    args = parser.parse_args(argv)
    try:
        run(Path(args.plan), Path(args.engine), Path(args.out), Path(args.telemetry))
    except Exception as exc:
        print(f"prism_train: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
