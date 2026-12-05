"""L1 generative measurements for explicit multi-expert residual-depth schedules.

装载、shell 等式检查与调度语义与 op_expert_schedule 相同；读数是**真实思考预算下的
贪心生成**（模板默认 thinking、数百 token 的 CoT 空间），不是 teacher-forced 排序。

通用性核心：调度栈以**展开视图**运行——N 个虚拟步模块替换物理层列表，
每虚拟步一个独立 KV 槽（DynamicCache 子类按虚拟步选槽），增量解码 O(1)/token。
跨轮注意力状态策略（global_kv 等）实现为**跨槽只读**：round>0 的 first_kv 步
读取 round-0 同物理层槽位的 K/V（当轮 Q 查询首轮记忆），自身不写入。
原 scheduled_stack 的跨深度守卫在此不需要：缓存以虚拟步为键，同一物理层的
两次深度访问拿到两个不同槽位，不存在静默串写。
"""
import gc
import json
import sys
import time
from pathlib import Path
from functools import cache

from atlas_runtime import adapters as AD
from atlas_runtime.expert_schedule import layer_stack
from worker_protocol import digest_json

operation_description = "在多 expert 调度栈下跑真实思考预算的贪心生成，交出逐臂逐样本的生成 token。"
operation_when_not = "它是生成面不是损失面：只要 teacher-forced 损失用 expert_schedule；调度序列里带 input_scale 会被拒绝，跨步 KV 口径就变了。"

operation_effect = "write"
operation_goals = [
   "多 expert 调度栈下的真实思考预算贪心生成", "调度生成读数", "greedy generation under multi expert schedule stacks",
   "generate tokens with scheduled experts and KV slots", "调度栈贪心生成"]
operation_port_gap = "Generation returns per-arm and per-case records and a caller-named evidence file."


@cache
def _view_classes():
    """Load the optional cache backend when a schedule needs it."""
    import torch
    from transformers import DynamicCache

    class _Step(torch.nn.Module):
        """虚拟步：调度里第 index 步 = 某 expert 的某物理层模块。

        只负责：(1) 前向时把 current 指到自己，让缓存代理按虚拟步选槽；
        (2) 把 layer_type / round / module 暴露给外层 forward 的掩码路由与策略映射。
        """

        def __init__(self, index, source, round=0, module=None, alpha=1.0, is_bridge=False):
            super().__init__()
            self.index = index
            self.source = source
            self.round = round
            self.module = module
            self.layer_type = getattr(source, "layer_type", "bridge" if is_bridge else None)
            self.alpha = float(alpha)
            self.is_bridge = bool(is_bridge)
            self.proxy = None

        def forward(self, *args, **kwargs):
            if self.proxy is not None:
                self.proxy.current = self.index
            if self.is_bridge:
                hidden = args[0] if args else kwargs["hidden_states"]
                out = self.source(hidden)
                return out if self.alpha == 1.0 else hidden + self.alpha * (out - hidden)
            if self.alpha == 1.0:
                return self.source(*args, **kwargs)
            # 残差步长缩放：out = h + alpha * (propagation - h)。与逐虚拟步 KV 缓存
            # 兼容：每步的 K/V 由它自己的输入隐藏态算出，缩放只作用于步间残差。
            out = self.source(*args, **kwargs)
            return args[0] + self.alpha * (out - args[0])


    class _PolicyCache(DynamicCache):
        """按**虚拟步**选槽的缓存代理。

        Spark 注意力用物理 layer_idx 调 update()；展开视图下同一物理层出现两次，
        槽位必须由虚拟步决定。first_kv 步（round>0 且其 kind 策略为 first_kv）
        读取 round-0 对应槽位的已有 K/V 并不写入自己的槽（当轮 Q 查询首轮记忆）；
        其余步正常写入自己的槽。
        """

        def __init__(self, config, steps, policies):
            # 不带 config 初始化：config-aware 的 DynamicCache 在有 sliding_window 的
            # 模型上会把滑动层槽位截断到窗口宽（512），而掩码按 max_cache_shape 统一
            # 造宽 → first_kv 跨槽读到的全长 K/V（523）对上 512 宽掩码即形状爆炸。
            # 无界槽位 + 掩码 -inf 带强制滑动窗，注意力输出等价、显存略多。
            super().__init__()
            self.current = 0
            self._first_kv = {}
            self._first_attn_slot = next((i for i, st in enumerate(steps) if not getattr(st, "is_bridge", False)), 0)
            # 展开视图的虚拟步数可以多于物理层数（36 步调度跑两轮 = 72 槽），逐个补齐。
            from transformers.cache_utils import DynamicLayer
            while len(self.layers) < len(steps):
                self.layers.append(DynamicLayer())
            for i, st in enumerate(steps):
                if getattr(st, "is_bridge", False) or st.layer_type == "bridge":
                    continue
                if policies.get(st.layer_type) == "first_kv" and st.round > 0:
                    base = next((j for j, s2 in enumerate(steps)
                                 if not getattr(s2, "is_bridge", False) and s2.round == 0 and s2.module == st.module), None)
                    if base is None:
                        raise ValueError("first_kv 步 %d 找不到 round-0 对应步" % i)
                    self._first_kv[i] = base
            for st in steps:
                st.proxy = self

        def _slot_for(self):
            i = self.current
            if i in self._first_kv:
                return self._first_kv[i], False
            return i, True

        def update(self, key_states, value_states, layer_idx=None, cache_kwargs=None):
            slot, write = self._slot_for()
            if not write:
                layer = self.layers[slot] if slot < len(self.layers) else None
                if layer is None or not getattr(layer, "is_initialized", False) or layer.keys.numel() == 0:
                    raise RuntimeError("first_kv 步读取的 round-0 槽位尚未写入（调度顺序错误）")
                return layer.keys, layer.values
            return super().update(key_states, value_states, slot, cache_kwargs)

        def get_seq_length(self, layer_idx=0):
            slot = self._first_attn_slot if layer_idx == 0 else layer_idx
            if slot >= len(self.layers):
                return 0
            layer = self.layers[slot]
            if not getattr(layer, "is_initialized", False) or layer.keys.numel() == 0:
                return 0
            return int(layer.keys.shape[-2])
    return _Step, _PolicyCache


def _build_view(experts, arm, req, bridges=None):
    """展开视图：返回 (steps, policies, 外层模型)。direct 臂 = 该 expert 的恒等视图。"""
    Step, _ = _view_classes()
    bridges = bridges or {}
    if "direct_expert" in arm:
        model = experts[arm["direct_expert"]]
        requested = arm.get("stack_path", req.get("stack_path"))
        try:
            path, _, _, stack = layer_stack(model, requested)
        except ValueError:
            if requested is not None:
                raise
            return None, {}, model
        steps = [Step(i, layer, 0, f"{path}.{i}") for i, layer in enumerate(stack)]
        return steps, {}, model
    layer_attributes = req.get("layer_attributes", [])
    steps = []
    for spec in arm["sequence"]:
        if float(spec.get("input_scale", 1.0)) != 1.0:
            raise ValueError("generate 视图不支持 input_scale（输入缩放会改变已写槽位的 K/V 口径）")
        if "bridge" in spec:
            bname = spec["bridge"]
            if bname not in bridges:
                raise KeyError("unknown bridge in generate sequence: %r" % (bname,))
            source = bridges[bname]
            st = Step(len(steps), source, spec.get("round", 0), "bridge:" + bname,
                      spec.get("alpha", 1.0), is_bridge=True)
            for attr in layer_attributes:
                if hasattr(source, attr):
                    setattr(st, attr, getattr(source, attr))
                elif attr in spec:
                    setattr(st, attr, spec[attr])
        else:
            source = experts[spec["expert"]].get_submodule(spec["module"])
            st = Step(len(steps), source, spec.get("round", 0), spec["module"], spec.get("alpha", 1.0))
            for attr in layer_attributes:
                setattr(st, attr, getattr(source, attr))
        steps.append(st)
    policies = dict((arm.get("attention_state") or {}).get("policies", {}))
    return steps, policies, experts[req["shell_expert"]]


def op_expert_schedule_generate(session, req):
    if "experiment_file" in req:
        if any(k in req for k in ("experts", "cases", "arms")):
            raise ValueError("experiment_file cannot be mixed with inline experiment fields")
        req = json.loads(Path(req["experiment_file"]).read_text())
        if req.get("op") != "expert_schedule_generate":
            raise ValueError("experiment_file must describe op=expert_schedule_generate")
    import torch
    from transformers import DynamicCache
    _, PolicyCache = _view_classes()
    definitions, cases, arms = req["experts"], req["cases"], req["arms"]
    if not definitions or not cases or not arms:
        raise ValueError("experts, cases and arms must be nonempty")
    for collection in (definitions, cases, arms):
        if len({x["id"] for x in collection}) != len(collection):
            raise ValueError("ids must be unique within experts, cases and arms")
    default_new = int(req.get("max_new_tokens") or 512)
    eos = req.get("eos_token_id")
    started = time.monotonic()
    loaded_models, experts, manifests, bridges, bridge_manifests = [], {}, {}, {}, {}
    output = Path(req["evidence_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for definition in definitions:
            adapter = AD.resolve(definition["model"])
            kwargs = adapter.load_kwargs(session.device)
            kwargs.update(definition.get("load_kwargs", {}))
            loaded = adapter.load(definition["model"], device=session.device, **kwargs)
            loaded_models.append(loaded)
            model = loaded.model
            peft_list = list(definition.get("peft_paths") or [])
            if definition.get("peft_path"):
                peft_list.insert(0, definition["peft_path"])
            if peft_list:
                from peft import PeftModel
                for ppath in peft_list:
                    model = PeftModel.from_pretrained(model, ppath).merge_and_unload(safe_merge=True)
                loaded.model = model
            model.eval()
            experts[definition["id"]] = model
            manifests[definition["id"]] = {"base_manifest": loaded.manifest, "definition": definition,
                                           "n_params": sum(p.numel() for p in model.parameters()),
                                           "dtype": str(next(model.parameters()).dtype)}
        anchor = experts[req["shell_expert"]]
        for name in req["equal_shell_parameters"]:
            ref = anchor.get_parameter(name)
            for expert in experts.values():
                other = expert.get_parameter(name)
                if ref.shape != other.shape or not torch.equal(ref, other):
                    raise ValueError("outer shell parameter differs between experts: " + name)
        bridge_defs = req.get("bridges") or []
        if bridge_defs:
            if len({b["id"] for b in bridge_defs}) != len(bridge_defs):
                raise ValueError("ids must be unique within bridges")
            from atlas_runtime.bridges import resolve_bridge
            anchor_dtype = next(anchor.parameters()).dtype
            for bdef in bridge_defs:
                bmod, bman = resolve_bridge(bdef, device=session.device, dtype=anchor_dtype)
                bridges[bdef["id"]] = bmod
                bridge_manifests[bdef["id"]] = bman
        output.with_suffix(".manifest.json").write_text(json.dumps({"experts": manifests,
            "bridges": bridge_manifests,
            "request_digest": digest_json(req), "equal_shell_parameters_verified": req["equal_shell_parameters"],
            "resident_parameter_count": sum(m["n_params"] for m in manifests.values())
                + sum(int(m["parameter_count"]) for m in bridge_manifests.values()),
            "shared_parameter_storage": False,
            "decode": "per-virtual-step KV slots; first_kv = cross-slot read-only"},
            ensure_ascii=False, indent=2))
        records = []
        with output.open("w") as handle:
            for index, arm in enumerate(arms):
                arm_started = time.monotonic()
                steps, policies, model = _build_view(experts, arm, req, bridges=bridges)
                proxy = None
                original_layers = None
                if "sequence" in arm:
                    _, parent, field, original_layers = layer_stack(model, arm.get("stack_path", req.get("stack_path")))
                    setattr(parent, field, torch.nn.ModuleList(steps))
                arm_forwards = 0
                try:
                    for case in cases:
                        # Cache persists across tokens of one case, never across
                        # independent cases. Rebind scheduled steps to the new cache.
                        if "sequence" in arm:
                            proxy = PolicyCache(anchor.config, steps, policies)
                        else:
                            proxy = DynamicCache(config=model.config)
                        cache_start_length = proxy.get_seq_length()
                        ids = case["input_ids"]
                        max_new = int(case.get("max_new_tokens") or default_new)
                        seq_len = len(ids)
                        with torch.no_grad():
                            out = model(input_ids=torch.tensor([ids], dtype=torch.long,
                                                               device=session.device),
                                        past_key_values=proxy, use_cache=True)
                            generated = []
                            decode_forwards = 0
                            while len(generated) < max_new:
                                nxt = int(torch.argmax(out.logits[0, -1]).item())
                                if eos is not None and nxt == eos:
                                    break
                                generated.append(nxt)
                                if len(generated) >= max_new:
                                    break
                                out = model(input_ids=torch.tensor([[nxt]], device=session.device),
                                            past_key_values=proxy, use_cache=True)
                                decode_forwards += 1
                        arm_forwards += 1 + decode_forwards
                        row = {"generate": {"case_id": case["id"], "arm": arm["id"],
                                            "generated_ids": generated, "n_new": len(generated),
                                            "cache_start_length": cache_start_length,
                                            "n_steps": len(steps) if steps is not None else None,
                                            "first_kv_steps": sorted(getattr(proxy, "_first_kv", {}) or {})}}
                        handle.write(json.dumps({"row": row}, ensure_ascii=False) + "\n")
                        handle.flush()
                finally:
                    if original_layers is not None:
                        setattr(parent, field, original_layers)
                record = {"done": {"arm": arm["id"], "n_rows": len(cases), "n_skipped": 0,
                                   "n_forward": arm_forwards,
                                   "elapsed_sec": round(time.monotonic() - arm_started, 3),
                                   "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                                   if str(session.device).startswith("cuda") else None,
                                   "level": "l1", "n_errors": 0}}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n"); handle.flush()
                records.append(record)
                print("expert_schedule_generate %d/%d %s" % (index + 1, len(arms), arm["id"]),
                      file=sys.stderr, flush=True)
        records.append({"done": {"n_rows": len(cases) * len(arms), "n_skipped": 0, "n_errors": 0,
                                 "n_forward": sum(int(r["done"]["n_forward"]) for r in records
                                                  if isinstance(r, dict) and isinstance(r.get("done"), dict)),
                                 "elapsed_sec": time.monotonic() - started,
                                 "device": session.device, "level": "l1",
                                 "ir_digest": digest_json(req),
                                 "model_digest": digest_json({"experts": manifests,
                                                              "bridges": bridge_manifests}),
                                 "dtype": str(next(experts[req["shell_expert"]].parameters()).dtype),
                                 "seed": req.get("seed"),
                                 "n_hits": 0,
                                 "cost_peak_memory": max(
                                     (r["done"]["cuda_peak_allocated_bytes"] for r in records
                                      if isinstance(r, dict) and isinstance(r.get("done"), dict)
                                      and r["done"]["cuda_peak_allocated_bytes"] is not None),
                                     default=None)}})
        return records
    finally:
        for loaded in loaded_models:
            loaded.detach(); loaded.close()
        experts.clear(); bridges.clear(); loaded_models.clear()
        gc.collect()
