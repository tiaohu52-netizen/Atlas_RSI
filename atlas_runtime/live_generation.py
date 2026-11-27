"""Greedy token-boundary generation and edits on one resident Torch model."""
from __future__ import annotations

from typing import Any

from .nodes.generation import (
    _call_forward, _call_plain, _is_kwarg_rejection, _last_logits, _signature, _split_output,
    CacheLengthObservation, forward_accepts_kv_cache, inferred_output_width, looks_like_causal_lm,
)
from .hooks import HookBus
from .parameter_edit import ParameterEditSpec, apply_parameter_edit
from .live_observation import LiveObservations


class LiveGeneration:
    """The prefix is authoritative. A KV cache belongs to exactly one weight revision."""

    def __init__(self, session: str, spec: str, loaded: Any, device: str,
                 tokens: list[int], eos_token_id: int | None, use_cache: bool, observe=None,
                 fingerprint_chunk_bytes: int | None = None):
        self.loaded = loaded
        self.model = loaded.model
        self.hooks = HookBus()
        self._specimen_detach = None
        if hasattr(self.model, "attach_hook_bus"):
            self._specimen_detach = self.model.attach_hook_bus(self.hooks)
        self._is_specimen = bool(
            hasattr(self.model, "forward_token")
            and hasattr(self.model, "empty_cache")
            and hasattr(self.model, "named_parameters_2d")
        )
        self._execution_profile = (getattr(loaded, "meta", {}) or {}).get("loop_execution", {})
        self._execution_graph = getattr(loaded, "graph_execution", None)
        manifest = getattr(loaded, "manifest", {}) or {}
        if not self._is_specimen and (
            not looks_like_causal_lm(self.model, manifest)
            or not callable(getattr(self.model, "named_parameters", None))
        ):
            raise NotImplementedError("needs_backend: live generation requires token-level "
                                      "causal forward logits and named parameters or an Atlas specimen")
        if hasattr(self.model, "eval") and callable(self.model.eval):
            self.model.eval()
        self._expected_vocab = (
            int(getattr(self.model, "vocab_size", 0))
            if self._is_specimen
            else inferred_output_width(self.model, manifest)
        )
        self.observations = LiveObservations(self.model, observe)
        forward_parameters = {} if self._is_specimen else (_signature(self.model.forward) or {})
        self._tail = ({"logits_to_keep": 1} if "logits_to_keep" in forward_parameters
                      and self.observations.last_position_only else {})
        self._tail_rejection = None
        self._prediction = None
        self._readout = None
        self._readout_revision = 0
        self._readout_pending = {}
        self._readout_probe = None
        self._prefill_length = None
        self._distribution_reference = None
        self.session = session
        self.spec = spec
        self.device = device
        self._fingerprint_chunk_bytes = fingerprint_chunk_bytes
        modules = () if self._is_specimen else getattr(self.model, "modules", lambda: ())()
        self.execution_program_id = next((m._atlas_handoff_program_id for m in modules
                                          if getattr(m, "_atlas_handoff_program_id", None)), None)
        self.reference_positions = 0
        if fingerprint_chunk_bytes is None:
            self.base_model_digest = manifest.get("weight_hash") or f"specimen:{spec}"
            self.weight_digest_kind = "adapter_fingerprint"
        else:
            from .model_identity import state_sha256
            self.base_model_digest = state_sha256(self.model, fingerprint_chunk_bytes)
            self.weight_digest_kind = "torch_state_sha256"
        self.weight_chain = self.base_model_digest
        self.tokens = list(tokens)
        self.prompt_length = len(tokens)
        self.revision = 0
        self.finished = False
        self.eos_token_id = eos_token_id
        self.forward_calls = 0
        self._past = None
        self._cooperative_pending = None
        self._cooperative_campaign = None
        self._cache_kwargs = True if self._is_specimen else forward_accepts_kv_cache(self.model)
        self._cache_enabled = use_cache and self._cache_kwargs
        self._cache_reason = None
        if not self._cache_enabled:
            self._cache_reason = ("disabled by caller" if not use_cache else
                                  "forward does not declare past_key_values and use_cache")

    @property
    def position(self) -> int:
        return len(self.tokens) - self.prompt_length

    def state(self) -> dict:
        state = {"session": self.session, "model": self.spec, "revision": self.revision,
                "readout_revision": self._readout_revision,
                "position": self.position, "prompt_length": self.prompt_length,
                "tokens": list(self.tokens), "finished": self.finished,
                "base_model_digest": self.base_model_digest, "weight_digest_kind": self.weight_digest_kind,
                "weight_chain": self.weight_chain, "device": self.device,
                "execution_program_id": self.execution_program_id, "reference_positions": self.reference_positions,
                "emitted_tokens": self.position - self.reference_positions}
        controller=getattr(self,"_state_controller",None)
        if self._readout is not None:
            binding=self._readout
            state["readout_rows"]=dict(handle=binding.handle,head=binding.path,amplitude=binding.level,
                                        storage=binding.storage(self))
        if controller is not None:
            state["state_controller"]={"id":controller.id,"policy_sha256":controller.policy_hash,
                                       "amplitude":controller.level,"candidate_sha256":controller.candidate_sha256}
        if self._execution_profile:
            state["execution_operators"] = {
                name: {"status": op["status"], "bound_modules":op.get("bound_modules"),
                       "calls":dict(op.get("calls", {}))}
                for name, op in self._execution_profile.get("operators", {}).items()
            }
        return state

    def _refresh_execution(self, result):
        if self._execution_graph is not None and result.get("edits"):
            from .loop_graph_profile import invalidate_writes
            invalidate_writes(self._execution_graph, result["edits"])
        return result

    def check_boundary(self, expected_revision: Any, expected_position: Any) -> None:
        for name, expected, actual in (("revision", expected_revision, self.revision),
                                       ("position", expected_position, self.position)):
            if type(expected) is not int or expected != actual:
                raise ValueError(f"expected_{name}={expected!r}, current {name}={actual}")

    def parameters(self) -> list[dict]:
        if self._is_specimen:
            return [
                {"name": name, "shape": [len(mat), len(mat[0]) if mat else 0], "dtype": "float64"}
                for name, mat in self.model.named_parameters_2d().items()
            ]
        return [{"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype)}
                for name, parameter in self.model.named_parameters()]

    def _forward(self):
        if self._is_specimen:
            import torch

            self.forward_calls += 1
            self.observations.reset()
            if self._cache_enabled:
                incremental = self._past is not None
                cache = self._past if incremental else self.model.empty_cache()
                start = len(self.tokens) - 1 if incremental else 0
                seq = self.tokens[-1:] if incremental else self.tokens
                rows = []
                for offset, tok in enumerate(seq):
                    step_logits, _ = self.model.forward_token(int(tok), start + offset, cache)
                    rows.append(step_logits)
                self._cache_clock = CacheLengthObservation()
                self._cache_clock.length = len(self.tokens)
                self._cache_clock.source = "specimen_kv_cache"
                if not incremental:
                    self._prefill_length = len(seq)
                logits = torch.tensor([rows], dtype=torch.float64, device=self.device)
                return logits, cache, ("decode" if incremental else "prefill")
            cache = self.model.empty_cache()
            rows = []
            for pos, tok in enumerate(self.tokens):
                step_logits, _ = self.model.forward_token(int(tok), pos, cache)
                rows.append(step_logits)
            logits = torch.tensor([rows], dtype=torch.float64, device=self.device)
            return logits, None, "full_prefix"
        try:
            return self._forward_once()
        except TypeError as exc:
            message = str(exc)
            if not self._tail or "logits_to_keep" not in message or "unexpected keyword" not in message:
                raise
            # A wrapper can declare the argument but pass it to a backend which rejects it.
            # The failed call may have touched the KV in place. Replay from the full prefix.
            self.invalidate_predictions()
            self._tail = {}
            self._tail_rejection = message
            return self._forward_once()

    def _forward_once(self):
        import torch

        if self._cache_enabled:
            incremental = self._past is not None
            if not incremental:
                self._cache_clock = CacheLengthObservation()
            ids = self.tokens[-1:] if incremental else self.tokens
            inputs = torch.tensor([ids], device=self.device, dtype=torch.long)
            self.forward_calls += 1
            self.observations.reset()
            try:
                output = _call_forward(self.model, inputs, past=self._past, use_cache=True, **self._tail)
            except TypeError as exc:
                if "logits_to_keep" in str(exc) or not _is_kwarg_rejection(exc):
                    raise
                self._cache_kwargs = False
                self._cache_reason = f"forward rejected KV arguments: {exc}"
            else:
                logits, past, _ = _split_output(output)
                observed_length = self._cache_clock.observe(past, len(ids))
                if past is not None and (observed_length is None or observed_length == len(self.tokens)):
                    if not incremental:self._prefill_length=len(ids)
                    return logits, past, "decode" if incremental else "prefill"
                self._cache_reason = ("forward returned no KV cache" if past is None else
                                      f"cache length {observed_length} disagrees with prefix {len(self.tokens)}")
                if not incremental:
                    self._cache_enabled = False
                    return logits, None, "full_prefix"
            self._cache_enabled = False
            self._past = None
        inputs = torch.tensor([self.tokens], device=self.device, dtype=torch.long)
        if self._cache_kwargs:
            self.forward_calls += 1
            self.observations.reset()
            try:
                output = _call_forward(self.model, inputs, use_cache=False, **self._tail)
            except TypeError as exc:
                if "logits_to_keep" in str(exc) or not _is_kwarg_rejection(exc):
                    raise
                self._cache_kwargs = False
            else:
                logits, _, _ = _split_output(output)
                return logits, None, "full_prefix"
        self.forward_calls += 1
        self.observations.reset()
        logits, _, _ = _split_output(_call_plain(self.model, inputs, **self._tail))
        return logits, None, "full_prefix"

    def invalidate_predictions(self):
        """Discard revision-dependent scores and KV after a write. The CPU comparison anchor survives."""
        self._prediction = None
        self._readout_pending = {}
        self._past = None

    def _read(self, include_logits, reference_token, hash_logits, *, advance, distribution_reference=None):
        import torch
        from .live_distribution import measure, score_digest

        if self.finished:
            raise ValueError("generation is finished")
        if distribution_reference not in (None, "capture", "compare", "release"):
            raise ValueError("distribution_reference requires capture, compare, or release")
        if distribution_reference == "compare" and self._distribution_reference is None:
            raise ValueError("capture a distribution at this token boundary first")
        chunk = self.observations.vocab_chunk_size or 4096
        with torch.inference_mode():
            try:
                reused = self._prediction is not None
                if reused:
                    row, past, mode, footprint = self._prediction
                    hidden=self._readout_pending
                else:
                    from contextlib import nullcontext
                    path=self._readout.path if self._readout is not None else self._readout_probe
                    if path is None:
                        taps=nullcontext(None)
                    else:
                        from . import live_readout_rows
                        taps=live_readout_rows.capture(self,path)
                    with taps as candidates, self.observations.attached():
                        logits, past, mode = self._forward()
                    last = _last_logits(logits, self._expected_vocab)
                    if last.shape[0] != 1 or not last.numel() or not last.is_floating_point():
                        raise ValueError("expected one nonempty row of floating next-token logits")
                    row = last[0]
                    hidden=live_readout_rows.verified(candidates,row) if candidates is not None else {}
                    if candidates is not None:candidates.clear()
                    lo, hi = torch.aminmax(row)
                    if not bool(torch.isfinite(lo) & torch.isfinite(hi)):
                        raise ValueError("expected finite next-token logits")
                    footprint = dict(returned_logits_shape=list(logits.shape), returned_logits_bytes=logits.nbytes,
                                     next_row_bytes=row.nbytes, last_position_requested=bool(self._tail))
                    if self._tail_rejection:
                        footprint["last_position_rejection"] = self._tail_rejection
                    if not advance:
                        # Detach this observation from a potentially much larger prefill output.
                        row = row.detach().clone()
                        self._prediction = row, past, mode, footprint
                        self._readout_pending = hidden
                        self._past = None
                    del last, logits
                if self._readout is not None:
                    row=self._readout.project(self,row,hidden,self._readout.active)
                if reference_token is not None and (type(reference_token) is not int
                                                    or not 0 <= reference_token < row.numel()):
                    raise ValueError("external reference token outside the measured vocabulary")
                token = int(row.argmax().item()) if reference_token is None else reference_token
                result = {"token": token, "forward": mode, "prediction_reused": reused, "token_advanced": advance,
                          "readout_storage": dict(footprint, retained_prediction_bytes=0 if advance else row.nbytes)}
                if past is not None:
                    result["cache_len"] = self._cache_clock.length
                    result["cache_length_source"] = self._cache_clock.source
                    if self._cache_clock.axes:
                        result["cache_growth_witnesses"] = self._cache_clock.growth_witnesses()
                result.update(self.observations.readings(row, token, greedy_selected=reference_token is None))
                result["token_source"] = "model" if reference_token is None else "external_reference"
                if not advance or self.observations.vocab_chunk_size is not None:
                    anchor = self._distribution_reference if distribution_reference == "compare" else None
                    result["distribution"] = measure(row, token, chunk, anchor[0] if anchor else None)
                    if anchor:
                        result["distribution"]["reference_revision"] = anchor[1]
                        result["distribution"]["reference_readout_revision"] = anchor[2]
                if reference_token is not None:
                    result["reference_nll_nats"] = (result["distribution"]["selected_nll_nats"] if "distribution" in result
                                                    else float(-torch.log_softmax(row.float(), dim=0)[token]))
                if hash_logits:
                    result["full_logits_sha256"] = score_digest(row, chunk)
                    result["vocabulary_size"] = row.numel()
                if self._cache_reason is not None:
                    result["cache_reason"] = self._cache_reason
                if include_logits:
                    result["logits"] = row.tolist()
                if distribution_reference == "capture":
                    self._distribution_reference = row.to("cpu", copy=True), self.revision, self._readout_revision
                elif distribution_reference == "release":
                    self._distribution_reference = None
            except BaseException:
                # Some forward implementations mutate the caller's cache before raising.
                self.invalidate_predictions()
                raise
        if not advance:
            result["reference_storage_bytes"] = self._distribution_reference[0].nbytes if self._distribution_reference else 0
            return result
        self._prediction = None
        self._readout_pending = {}
        self._distribution_reference = None
        self._past = past
        self.tokens.append(token)
        self.reference_positions += int(reference_token is not None)
        self.finished = token == self.eos_token_id
        self._cooperative_pending = None
        return result

    def peek(self, include_logits=False, reference_token=None, hash_logits=False, distribution_reference=None):
        return self._read(include_logits, reference_token, hash_logits, advance=False,
                          distribution_reference=distribution_reference)

    def step(self, include_logits: bool, reference_token=None, hash_logits=False) -> dict:
        return self._read(include_logits, reference_token, hash_logits, advance=True)

    def handoff(self, program):
        from .loop_program import change_live
        if self.finished:
            raise ValueError("generation is finished")
        result = change_live(self, program)
        if result["handoff"]["changed"]:
            self.invalidate_predictions()
        return result

    def edit(self, specs: list[ParameterEditSpec], metric_inline_limit: int, journal_chunk_bytes=None) -> dict:
        from .cooperative_patch import next_chain

        if self.finished:
            raise ValueError("generation is finished")
        if self._is_specimen:
            import hashlib
            readings = []
            params = self.model.named_parameters_2d()
            for spec in specs:
                mat = params.get(spec.parameter)
                if mat is None:
                    raise ValueError(f"unknown specimen parameter {spec.parameter!r}")
                rows = len(mat)
                cols = len(mat[0]) if rows else 0
                delta = [[0.0] * cols for _ in range(rows)]
                start = spec.start or 0
                stop = spec.stop if spec.stop is not None else rows
                for r in range(max(0, start), min(rows, stop)):
                    for c in range(cols):
                        if spec.op == "zero":
                            delta[r][c] = -mat[r][c]
                        elif spec.op == "scale":
                            if spec.value is None:
                                raise ValueError("scale edit requires value")
                            delta[r][c] = mat[r][c] * (float(spec.value) - 1.0)
                        elif spec.op == "set":
                            if spec.value is None:
                                raise ValueError("set edit requires value")
                            delta[r][c] = float(spec.value) - mat[r][c]
                        else:
                            raise ValueError(f"unsupported specimen edit op {spec.op!r}")
                receipt = self.model.edit_weight(spec.parameter, delta)
                readings.append({
                    "parameter": spec.parameter,
                    "op": spec.op,
                    "after_sha256": hashlib.sha256(str(params[spec.parameter]).encode()).hexdigest(),
                    "delta_frobenius": receipt["delta_frobenius"],
                })
            self.weight_chain = next_chain(self.weight_chain, readings)
            self.invalidate_predictions()
            self._cooperative_pending = None
            self.revision += 1
            return self._refresh_execution({"effective_position": self.position, "edits": readings})

        parameters = dict(self.model.named_parameters())
        with apply_parameter_edit(parameters, specs, metric_inline_limit, journal_chunk_bytes) as change:
            following = next_chain(self.weight_chain, change.readings)
            change.commit()
        self.weight_chain = following
        self.invalidate_predictions()
        self._cooperative_pending = None
        self.revision += 1
        if self.hooks.has_hooks("on_edit"):
            self.hooks.emit("on_edit", target="model", state={"revision": self.revision, "edits": change.readings})
        return self._refresh_execution({"effective_position": self.position, "edits": change.readings})

    def cooperate(self, study):
        from .cooperative_edit import plan
        from .cooperative_measure import isolate_torch_rng

        if self.finished:
            raise ValueError("generation is finished")
        self._cooperative_pending = None
        with isolate_torch_rng(self.model):
            report, pending = plan(self, study)
        self._cooperative_pending = pending
        return {"cooperation": report}

    def adopt(self, proposal, save_patch=False):
        from .cooperative_edit import adopt

        if self.finished:
            raise ValueError("generation is finished")
        result = adopt(self, proposal, save_patch)
        self.invalidate_predictions()
        return self._refresh_execution(result)

    def restore(self, patch, max_bytes):
        from .cooperative_patch import restore_patch

        if self.finished:
            raise ValueError("generation is finished")
        result = restore_patch(self, patch, max_bytes)
        self.invalidate_predictions()
        return self._refresh_execution(result)
