"""Read a full-prefix attention operator on the model in one locked live session."""

from contextlib import ExitStack, contextmanager

import torch
from torch.nn.modules import module as torch_module
from torch.utils._python_dispatch import TorchDispatchMode

from ..attention_observe import AttentionScope
from ..cooperative_measure import isolate_torch_rng
from ..nodes.generation import _signature
from ..parameter_edit import ParameterEditRestoreError
from ..research_context import canonical_model


read_only = True


class _BlockedWrite(ValueError):
    """A standard Torch state write was stopped before it ran."""


def _tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)


def _stored(model):
    entries = (*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False))
    if any(type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.layout != torch.strided
           or tensor.is_meta or tensor.is_quantized for _, tensor in entries):
        raise NotImplementedError("needs_backend: resident reads need ordinary materialized strided Torch state")
    return [(name, id(tensor), tensor.untyped_storage()._cdata,
             None if tensor.is_inference() else tensor._version) for name, tensor in entries]


class _DenyStoredWrites(TorchDispatchMode):
    def __init__(self, stored, live):
        self.storages = {record[2] for record in stored}
        for tensor in _tensors((live._past, live._prediction)):
            if tensor.layout == torch.strided and not tensor.is_meta:
                self.storages.add(tensor.untyped_storage()._cdata)

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        for index, argument in enumerate(fn._schema.arguments):
            alias = argument.alias_info
            if alias is None or not alias.is_write:
                continue
            value = args[index] if index < len(args) else kwargs.get(argument.name)
            for tensor in _tensors(value):
                if tensor.layout == torch.strided and tensor.untyped_storage()._cdata in self.storages:
                    raise _BlockedWrite(f"a resident read attempted stored state mutation through {fn}")
        return fn(*args, **kwargs)


@contextmanager
def _deny_registration(modules):
    protected = {record[0] for record in modules}

    def reject(module, name, unused):
        if id(module) in protected:
            raise _BlockedWrite(f"a resident read attempted to register or replace state {name!r}")

    with ExitStack() as cleanup:
        for register in (torch_module.register_module_parameter_registration_hook,
                         torch_module.register_module_buffer_registration_hook,
                         torch_module.register_module_module_registration_hook):
            cleanup.callback(register(reject).remove)
        yield


def _boundary(live):
    return (tuple(live.tokens), live.revision, live.position, live.weight_chain, live._readout_revision,
            id(live._past), id(live._prediction))


def run(live, study):
    known = {"method", "calls", "retain", "max_retained_bytes", "expected_model", "expected_revision", "device",
             "expected_readout_revision"}
    if study.keys() - known:
        raise ValueError("resident attention accepts observation selectors and pins on the current live boundary")
    model = canonical_model(live.spec)
    if "expected_model" in study and canonical_model(study["expected_model"]) != model:
        raise ValueError("the resident model differs from the selected model")
    device = torch.device(live.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    requested = torch.device(study.get("device", device))
    if device != requested and (requested.type != device.type or requested.index is not None):
        raise ValueError("the resident device differs from the selected device")
    if "expected_readout_revision" in study and (type(study["expected_readout_revision"]) is not int
            or study["expected_readout_revision"] != live._readout_revision):
        raise ValueError("the resident readout changed from the selected live boundary")
    if any(module.training for module in live.model.modules()):
        raise NotImplementedError("needs_backend: resident attention reads require evaluation mode")

    prefix = list(live.tokens)
    arguments = {"input_ids": {"$tensor": {"dtype": "int64", "values": [prefix]}}}
    parameters = _signature(live.model.forward) or {}
    if "use_cache" in parameters:
        arguments["use_cache"] = False
    if "logits_to_keep" in parameters:
        arguments["logits_to_keep"] = 1
    context = {"session": live.session, "boundary": live.revision, "position": live.position,
               "readout_revision": live._readout_revision, "base_model_digest": live.base_model_digest,
               "weight_chain": live.weight_chain, "execution_program_id": live.execution_program_id}
    request = {**study, "model": model, "frame": {"kwargs": arguments}}
    scope = AttentionScope(live.loaded, request, device, checkpoint=None, subject_context=context)
    stored = _stored(live.model)
    modes = [(id(module), module.training) for module in live.model.modules()]
    boundary = _boundary(live)
    try:
        with torch.inference_mode(), isolate_torch_rng(live.model), _DenyStoredWrites(stored, live), _deny_registration(modes):
            scope.invoke(live.model)
    except _BlockedWrite:
        raise
    except Exception as exc:
        if scope.started and scope.result is None:
            raise ParameterEditRestoreError("resident forward failed before its stored fingerprint could be reverified") from exc
        raise
    finally:
        try:
            stable = (_stored(live.model) == stored and modes == [(id(module), module.training) for module in live.model.modules()]
                      and _boundary(live) == boundary)
        except Exception as exc:
            raise ParameterEditRestoreError("could not reverify the state of the resident read") from exc
        if not stable:
            raise ParameterEditRestoreError("attention observation changed state outside the resident read boundary")
    report = scope.report()
    if (report["state_before"] is not None and report["state_after"] is not None
            and report["state_before"] != report["state_after"]):
        raise ParameterEditRestoreError("attention observation changed the resident stored model fingerprint")
    report["resident_replay"] = {"kind": "full_prefix", "input_ids": prefix,
                                 "resident_past_passed": False, "advanced": False, "reloaded": False}
    return {"committed": False, "observation": report}
