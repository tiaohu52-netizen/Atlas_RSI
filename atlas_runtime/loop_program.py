"""Replace a verified program on one resident loop and restore its actual prior binding."""

import hashlib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from .cooperative_lineage import digest
from .loop_handoff_core import StreamHandoff, endpoints, handoff
from .loop_handoff_install import CarryStreams
from .loop_layout import FixedLoopPlans
from .model_identity import state_sha256
from .parameter_edit import ParameterEditRestoreError, _digest


@dataclass
class Slot:
    id: str
    module: torch.nn.Module
    transfers: int = 0

    def coefficients(self):
        weight = getattr(self.module, "coefficients", None)
        return weight.detach().cpu().float().tolist() if weight is not None else [1.0, 0.0, 0.0]


def current_slot(text):
    identifier = getattr(text, "_atlas_handoff_program_id", None)
    if identifier is None:
        return None
    return Slot(identifier, text.atlas_handoff, text._atlas_handoff_calls["transfers"])


def detach(text):
    if not hasattr(text, "_atlas_handoff_context"):
        return
    text._atlas_handoff_context.close()
    for name in (
        "_atlas_handoff_context",
        "_atlas_handoff_calls",
        "_atlas_handoff_program_id",
        "atlas_handoff",
    ):
        delattr(text, name)


def mount(plans, slot):
    if slot is None:
        return
    text = plans.text
    text.add_module("atlas_handoff", slot.module)
    ctx = ExitStack()
    try:
        calls = ctx.enter_context(handoff(text, plans.first, plans.last, slot.module))
        calls["transfers"] = slot.transfers
        text._atlas_handoff_context = ctx
        text._atlas_handoff_calls = calls
        text._atlas_handoff_program_id = slot.id
    except BaseException:
        ctx.close()
        delattr(text, "atlas_handoff")
        raise


def replace(plans, slot):
    previous = current_slot(plans.text)
    detach(plans.text)
    try:
        mount(plans, slot)
    except BaseException:
        try:
            mount(plans, previous)
        except BaseException as exc:
            raise ParameterEditRestoreError(
                "could not restore the previous loop execution binding"
            ) from exc
        raise
    return previous


@contextmanager
def provider_scope(plans):
    previous = current_slot(plans.text)
    if previous is None:
        yield None
        return
    detach(plans.text)
    try:
        yield previous
    finally:
        mount(plans, previous)


def stored_scale_digest(slot):
    parameter = getattr(slot.module, "coefficients", None) if slot else None
    return _digest(parameter) if parameter is not None else None


def change_live(live, program):
    plans = FixedLoopPlans(live.model)
    old = current_slot(plans.text)
    before = old.id if old else None
    if program is not None:
        if (
            not isinstance(program, dict)
            or program.get("format") != "atlas.stream_handoff/1"
            or digest({k: v for k, v in program.items() if k != "id"}) != program.get("id")
        ):
            raise ValueError("invalid measured stream-transfer program or digest")
        if program["id"] == before:
            actual = old.coefficients()
            rounded = (
                plans.text.embed_tokens.weight.new_tensor(program["coefficients"]).float().tolist()
            )
            if actual != rounded:
                raise ValueError("resident handoff coefficients differ from the frozen recipe")
            return dict(
                effective_position=live.position,
                handoff=dict(
                    before=before, after=before, changed=False, changed_weight_storage=False
                ),
            )
        provider = endpoints(plans.text, plans.first, plans.last)
        if (
            (program["first_layer"], program["last_layer"]) != (plans.first, plans.last)
            or program["provider_sha256"]
            != hashlib.sha256(Path(provider.__file__).read_bytes()).hexdigest()
            or program["core_sha256"]
            != hashlib.sha256(
                Path(__file__).with_name("loop_handoff_core.py").read_bytes()
            ).hexdigest()
        ):
            raise ValueError("program belongs to a different physical implementation")
        if program.get("parent_program_id") != before:
            raise ValueError("program is bound to a different parent handoff")
        if "portable_source_sha256" in program:
            from .loop_handoff_checkpoint import portable_core

            if (
                hashlib.sha256(portable_core().encode("utf8")).hexdigest()
                != program["portable_source_sha256"]
            ):
                raise ValueError(
                    "portable handoff implementation differs from the measured program"
                )
        if (
            live.weight_digest_kind == "torch_state_sha256"
            and live.weight_chain == live.base_model_digest
        ):
            actual = live.base_model_digest
        else:
            actual = state_sha256(live.model, live._fingerprint_chunk_bytes or 8 * 1024 * 1024)
        if actual != program["parent_digest"]:
            raise ValueError("resident parameter bits differ from this program's parent")
        values = program["coefficients"]
        if (
            not isinstance(values, list)
            or len(values) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        ):
            raise ValueError("expected three finite handoff coefficients")
        tensor = plans.text.embed_tokens.weight.new_tensor(values)
        if not torch.isfinite(tensor).all().item():
            raise ValueError("nonfinite stored handoff coefficient")
        op = (
            CarryStreams()
            if values == [1.0, 0.0, 0.0]
            else StreamHandoff(plans.text.embed_tokens.weight, values)
        )
        new = Slot(program["id"], op)
    else:
        new = None
        if old is None:
            return dict(
                effective_position=live.position,
                handoff=dict(before=None, after=None, changed=False, changed_weight_storage=False),
            )
    after = new.id if new else None
    previous_weights, new_weights = stored_scale_digest(old), stored_scale_digest(new)
    chain = (
        live.weight_chain
        if previous_weights == new_weights
        else digest(
            dict(
                parent=live.weight_chain,
                parameter="atlas_handoff.coefficients",
                before=previous_weights,
                after=new_weights,
            )
        )
    )
    replace(plans, new)
    live.weight_chain = chain
    live._past = None
    live._cooperative_pending = None
    live._cooperative_campaign = None
    live.execution_program_id = after
    live.revision += 1
    return dict(
        effective_position=live.position,
        handoff=dict(
            before=before,
            after=after,
            changed=True,
            changed_weight_storage=previous_weights != new_weights,
        ),
    )
