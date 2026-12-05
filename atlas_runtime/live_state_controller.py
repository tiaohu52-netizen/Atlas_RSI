"""Transactional variable-amplitude control at a live model's serialized token boundary."""
from copy import deepcopy
import sys
from uuid import uuid4

import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_patch import next_chain
from .full_document_likelihood import _decomposition
from .model_identity import state_sha256
from .parameter_edit import ParameterEditRestoreError
from .state_control import decide
from .state_observations import row_addresses
from .state_policy_execute import observation_options, parent_observation
from .weight_coordinates import WeightCoordinates


class Controller:
    """Own only the journaled ranges. Levels are always reconstructed from their original stored bytes."""

    def bind(self,live,request):
        edit=request["edit"]
        if (live.weight_digest_kind!="torch_state_sha256" or
            edit["expected_base_digest"]!=live.base_model_digest or edit["expected_weight_chain"]!=live.weight_chain or
            state_sha256(live.model,live._fingerprint_chunk_bytes)!=edit["expected_base_digest"]):
            raise ValueError("bind requires the frozen checkpoint at its declared strong parent chain")
        raw=request["policy"]
        self.policy=deepcopy(raw.get("policy",raw))
        self.seq,self.vocab=request["sequence_block"],request["vocab_block"]
        if any(type(v) is not int or v<1 for v in (self.seq,self.vocab)):
            raise ValueError("supply positive state observation blocks")
        control=request.get("control_sequences",[live.tokens if len(live.tokens)>1 else live.tokens*2])[0]
        self.declaration,self.body,self.head=_decomposition(live.model,request,control)
        self.rows=row_addresses(live.model,self.head,edit["axes"])
        self.point=list(edit["candidate_point"])
        self.session,self.chain,self.revision=live.session,live.weight_chain,live.revision
        self.base_hash=live.base_model_digest
        self.id=uuid4().hex
        self.policy_hash=digest(self.policy)
        self.level=0.
        self.sensor_shape=deepcopy(observation_options(live.model,request,edit))
        self.map_hash=digest(self.sensor_shape["feature_map"]) if self.sensor_shape["feature_map"] is not None else None
        self.journal=WeightCoordinates(live.model,edit["axes"],request["tile_elements"],request.get("journal","disk"))
        self.journal.__enter__()
        try:
            before=self.head.weight[self.rows].detach().clone()
            unit=self.write(1.)
            if digest(unit)!=edit["expected_candidate_sha256"]:
                raise ValueError("unit direction changed from the frozen candidate")
            self.delta=(self.head.weight[self.rows].double()-before.double()).float()
            self.current=self.write(0.)
            self.stamps={0.:digest(self.current),1.:digest(unit)}
            self.candidate_sha256=digest(unit)
        except BaseException:
            self.journal.__exit__(*sys.exc_info())
            raise
        return dict(committed=False,controller=self.id,operation="bind",policy_sha256=self.policy_hash,
                    candidate_sha256=self.candidate_sha256,journal_bytes=self.journal.bytes,
                    linear_readout=self.declaration,amplitude=self.level,feature_map_sha256=self.map_hash,
                    sensor_prefix_shape=self.sensor_shape["prefix_shape"])

    def write(self,level):
        self.journal.apply([level*x for x in self.point])
        result=self.journal.receipts()
        if level==0 and any(r["changed"] for r in result):
            raise ParameterEditRestoreError("stored parent blocks could not be restored")
        return result

    def matches(self,live):
        return self.session==live.session and self.revision==live.revision and self.chain==live.weight_chain

    def discard(self):
        # An unrelated commit or an uncertain state must never be overwritten by a stale undo log.
        self.journal.kept=True
        self.journal.__exit__(None,None,None)

    def act(self,live,release):
        if not self.matches(live):
            raise ValueError("bound state controller belongs to a stale revision or chain")
        if self.journal.receipts()!=self.current:
            raise ParameterEditRestoreError("owned weight bytes changed outside the acknowledged revision")
        old=self.level
        old_rows=self.current
        try:
            if old:
                self.write(0.)
            features=None
            level=0.
            sensor_forwards=0
            if not release:
                ids=torch.tensor([live.tokens],device=live.device,dtype=torch.long)
                features,sensor_forwards=parent_observation(self.body,self.head,self.rows,self.delta,ids,self.seq,self.vocab,
                                                          **self.sensor_shape)
                level=decide(self.policy,features)
            new_rows=self.write(level) if level else self.journal.receipts()
            stamp=digest(new_rows)
            if level in self.stamps and self.stamps[level]!=stamp:
                raise ParameterEditRestoreError("amplitude failed exact replay on the owned weight blocks")
            if release and state_sha256(live.model,live._fingerprint_chunk_bytes)!=self.base_hash:
                raise ParameterEditRestoreError("release did not recover the frozen physical parent")
            writes=[dict(row,before_digest=prior["after_digest"],changed=prior["after_digest"]!=row["after_digest"])
                    for prior,row in zip(old_rows,new_rows,strict=True)]
            changed=[row for row in writes if row["changed"]]
            chain=next_chain(live.weight_chain,changed) if changed else live.weight_chain
            result=dict(committed=bool(changed),controller=self.id,operation="release" if release else "decide",
                        previous_amplitude=old,amplitude=level,physical_receipts_sha256=stamp,
                        policy_sha256=self.policy_hash,candidate_sha256=self.candidate_sha256,
                        sensor_backbone_forwards=sensor_forwards,parent_restored=release,edits=writes,
                        feature_map_sha256=self.map_hash,sensor_prefix_shape=self.sensor_shape["prefix_shape"])
            if features is not None:result["features"]=features
        except BaseException:
            try:
                if self.write(old)!=old_rows:
                    raise ParameterEditRestoreError("previous amplitude changed when rolling back the decision")
            except BaseException as rollback:
                raise ParameterEditRestoreError("failed to recover the previous amplitude") from rollback
            raise
        self.stamps[level]=stamp
        self.current,self.level,self.chain,self.revision=new_rows,level,chain,live.revision+int(bool(changed))
        return result


def release_journal(live,*,restore=False):
    binding=getattr(live,"_state_controller",None)
    if binding is None:return
    try:
        if restore and binding.level and binding.matches(live) and binding.journal.receipts()==binding.current:
            binding.write(0.)
    finally:
        binding.discard()
        live._state_controller=None


@torch.no_grad()
def control(live,request):
    op=request["operation"]
    binding=getattr(live,"_state_controller",None)
    with isolate_torch_rng(live.model):
        if op=="bind":
            if binding is not None:
                raise ValueError("release the existing state controller before binding another")
            bound=Controller()
            result=bound.bind(live,request)
            live._state_controller=bound
            return result
        if op not in ("decide","release"):
            raise ValueError("state_controller operations are bind, decide and release")
        if binding is None or request.get("controller")!=binding.id:
            raise ValueError("unknown state controller for this session")
        if not binding.matches(live):
            release_journal(live)
            raise ValueError("another write invalidated the controller's revision or weight chain")
        result=binding.act(live,op=="release")
        if op=="release":release_journal(live)
        return result
