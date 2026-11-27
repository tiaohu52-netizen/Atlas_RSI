"""A separate sparse terminal readout, applied only after the original model returns."""
from contextlib import contextmanager, ExitStack
import math
from uuid import uuid4

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


def _row(t):
    if torch.is_tensor(t) and t.ndim in (2,3) and t.shape[0]==1 and t.numel():
        return t[0,-1] if t.ndim==3 else t[0]
    return None


def _linear(m):
    return type(m) is torch.nn.Linear and "forward" not in vars(m) and not m._forward_hooks and not m._forward_pre_hooks


class _OutputWrites(TorchDispatchMode):
    """Detect even value-preserving in-place postprocessing of the returned affine buffer."""
    def __init__(self):
        super().__init__()
        self.storage=None
        self.changed=False

    def overlaps(self,value):
        if isinstance(value,(tuple,list)):return any(self.overlaps(v) for v in value)
        if isinstance(value,dict):return any(self.overlaps(v) for v in value.values())
        return (torch.is_tensor(value) and value.layout==torch.strided and
                (value.device,value.untyped_storage().data_ptr())==self.storage)

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        for i,spec in enumerate(func._schema.arguments):
            if spec.alias_info is not None and spec.alias_info.is_write:
                if self.overlaps(args[i] if i<len(args) else kwargs.get(spec.name)):
                    self.changed=True
        return func(*args,**kwargs)


@contextmanager
def capture(live, required):
    """Observe only: hooks return None. Keep one hidden row and detect post-head in-place transformations."""
    candidates={}
    guard=torch.nn.modules.module
    glob=guard._global_forward_hooks or guard._global_forward_pre_hooks
    with ExitStack() as stack:
        module=live.model.get_submodule(required)
        if not glob and _linear(module) and live._expected_vocab in (None,module.out_features):
            writes=None
            def hook(_,args,out):
                nonlocal writes
                x=_row(args[0]) if args else None
                z=_row(out)
                if x is not None and z is not None and x.is_floating_point() and z.is_floating_point():
                    if writes is None:writes=stack.enter_context(_OutputWrites())
                    writes.changed=False
                    writes.storage=(z.device,z.untyped_storage().data_ptr())
                    candidates[required]=(x.detach().clone(),z.detach(),writes)
            stack.callback(module.register_forward_hook(hook).remove)
        yield candidates


def verified(candidates,row):
    matches={}
    for name,(hidden,original,writes) in candidates.items():
        if (not writes.changed and original.device==row.device and original.dtype==row.dtype and original.shape==row.shape
                and original.stride()==row.stride() and original.data_ptr()==row.data_ptr()):
            matches[name]=hidden
    return matches


def _probe(live,path):
    live._readout_probe=path
    try:live.peek()
    finally:live._readout_probe=None


def _recover_pending(live,path):
    """Reproduce the original execution shape. The caller's cached observation and KV are never rewritten."""
    from .live_generation import LiveGeneration
    from .loop_cache_witness import cache_snapshot
    from .cooperative_measure import isolate_torch_rng
    from .model_identity import state_sha256
    from .weight_study import _volatile_buffers
    from .parameter_edit import ParameterEditRestoreError
    row,past,mode,_ = live._prediction
    initial=live._prefill_length if mode=="decode" else len(live.tokens)
    if initial is None or not 1<=initial<=len(live.tokens):
        raise ValueError("missing the verified original prefill boundary")
    def stamp(cache):
        if cache is None:return None
        snapshot=cache_snapshot(cache,require_complete=True)
        return snapshot["sha256"],snapshot["metadata_sha256"]
    chunk=live._fingerprint_chunk_bytes or 4*1024*1024
    def model_state():
        return state_sha256(live.model,chunk),_volatile_buffers(live.model,chunk)
    initial_cache=stamp(past)
    initial_model=model_state()
    replay=LiveGeneration("readout-replay",live.spec,live.loaded,live.device,live.tokens[:initial],None,
                          mode in ("decode","prefill"),observe={"last_position_only":False,"top_k":0})
    replay._tail=dict(live._tail)
    try:
        with isolate_torch_rng(live.model):
            for token in live.tokens[initial:]:
                replay.step(False,reference_token=token)
            _probe(replay,path)
        other,other_past,other_mode,_=replay._prediction
        if other_mode!=mode or not torch.equal(row,other):
            raise ValueError("supplemental readout replay did not reproduce the previously read scores")
        if stamp(other_past)!=initial_cache:
            raise ValueError("supplemental readout replay did not reproduce the previously read cache")
        return replay._readout_pending,replay.forward_calls
    finally:
        live.forward_calls+=replay.forward_calls
        if model_state()!=initial_model:
            raise ParameterEditRestoreError("supplemental replay changed model state outside the terminal readout")
        if stamp(past)!=initial_cache:
            live.invalidate_predictions()
            raise ValueError("backend reused mutable live cache across forwards; pending prefix must be recomputed")


class Readout:
    def __init__(self, live, req):
        self.path=req["head"]
        self.head=live.model.get_submodule(self.path)
        if not _linear(self.head):
            raise ValueError("selected readout must be an unmodified affine module")
        rows=req["rows"]
        if (not isinstance(rows,list) or not rows or any(type(r) is not int or not 0<=r<self.head.out_features for r in rows)
                or len(set(rows))!=len(rows)):
            raise ValueError("supply distinct valid vocabulary rows")
        if not self.head.weight.is_floating_point():
            raise ValueError("supply a floating readout")
        self.rows=torch.tensor(rows,device=self.head.weight.device,dtype=torch.long)
        self.base=self.head.weight.detach().index_select(0,self.rows)
        self.delta=torch.tensor(req["delta"],device=self.base.device,dtype=torch.float64)
        if self.delta.shape!=self.base.shape or not bool(self.delta.isfinite().all()):
            raise ValueError("finite delta values must match the selected vocabulary rows")
        self.level=0.
        self.active=None
        self.handle=uuid4().hex
        self.chain=live.weight_chain
        self.program=live.execution_program_id

    def valid(self,live):
        if (self.chain!=live.weight_chain or self.program!=live.execution_program_id
                or self.head is not live.model.get_submodule(self.path)):
            raise ValueError("terminal readout parent changed; release and bind against the new parent")

    def values(self,level):
        if type(level) not in (int,float) or not math.isfinite(level):
            raise ValueError("amplitude must be a finite number")
        if level==0:return None
        w=(self.base.double()+level*self.delta).to(self.base.dtype)
        if not bool(w.isfinite().all()):raise ValueError("new readout overflows its stored row dtype")
        return w

    def project(self,live,raw,hidden,weights):
        self.valid(live)
        if self.path not in hidden:
            raise ValueError("needs_backend: selected affine output is not the verified returned vocabulary row")
        if weights is None:return raw
        h=hidden[self.path]
        if h.shape!=(self.head.in_features,):
            raise ValueError("invalid terminal affine input shape")
        bias=self.head.bias
        replacement=F.linear(h,weights,None if bias is None else bias.index_select(0,self.rows))
        if not bool(replacement.isfinite().all()):raise ValueError("nonfinite terminal readout")
        # An unchanged stored row must keep its original native score even if GEMV tiles round differently.
        values=torch.where((weights!=self.base).any(-1),replacement,raw.index_select(0,self.rows))
        return raw.index_copy(0,self.rows,values.to(raw.dtype))

    def storage(self,live):
        saved=live._readout_pending.get(self.path)
        return dict(rows_bytes=self.rows.nbytes,base_rows_bytes=self.base.nbytes,direction_bytes=self.delta.nbytes,
                    active_rows_bytes=self.active.nbytes if self.active is not None else 0,
                    pending_feature_bytes=saved.nbytes if saved is not None else 0)


@torch.inference_mode()
def change(live,req):
    op=req["operation"]
    binding=live._readout
    previous_calls=live.forward_calls
    feature_source=None
    supplemental=0
    state=None
    if req.get("verify_model_state"):
        from .model_identity import state_sha256
        if live._fingerprint_chunk_bytes is None:
            raise ValueError("open with fingerprint_chunk_bytes to verify live model bytes")
        state=state_sha256(live.model,live._fingerprint_chunk_bytes)
    if op=="bind":
        if binding is not None:raise ValueError("release the existing terminal readout before binding another")
        bound=Readout(live,req)
        if live._prediction is None:
            _probe(live,bound.path)
            hidden=live._readout_pending
            feature_source="current_forward"
        elif bound.path in live._readout_pending:
            hidden=live._readout_pending
            feature_source="pending_forward"
        else:
            hidden,supplemental=_recover_pending(live,bound.path)
            feature_source="verified_prefix_replay"
        bound.project(live,live._prediction[0],hidden,None)
        live._readout_pending=hidden
        live._readout=binding=bound
        changed=True
    elif op in ("set","release"):
        if binding is None or req.get("handle")!=binding.handle:raise ValueError("unknown terminal readout handle")
        if op=="set":
            binding.valid(live)
            level=req["amplitude"]
            weights=binding.values(level)
            if live._prediction is not None:
                binding.project(live,live._prediction[0],live._readout_pending,weights)
            changed=level!=binding.level
            binding.active,binding.level=weights,float(level)
        else:
            live._readout=None
            live._readout_pending={}
            changed=True
    else:raise ValueError("terminal readout operations are bind, set and release")
    if changed:
        live._readout_revision+=1
        if op=="set":binding.handle=uuid4().hex
    calls=live.forward_calls-previous_calls
    return {"research":dict(method="readout_rows",operation=op,handle=binding.handle,head=binding.path,
                            amplitude=0. if op=="release" else binding.level,
                            scope="separate terminal affine rows",committed=False,readout_changed=changed,
                            readout_revision=live._readout_revision,
                            weight_chain=live.weight_chain,root_forward_calls=calls,measured_forward_calls=calls,
                            storage=binding.storage(live) if op!="release" else {},
                            feature_source=feature_source,supplemental_replay_forwards=supplemental,
                            model_state_sha256=state,prediction_invalidated=False)}
