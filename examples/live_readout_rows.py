"""Replay a sparse terminal edit through native live HTTP and compare an independent dense head."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch
from transformers import AutoModelForCausalLM

from atlas_runtime.model_identity import state_sha256
from examples.cooperative_edit import boundary


@contextmanager
def host(binary, directory):
    with tempfile.TemporaryDirectory(dir=directory) as scratch, (directory/"host.log").open("w", encoding="utf8") as log:
        env=dict(os.environ, ATLAS_WORK=scratch, ATLAS_STORE=str(Path(scratch)/"store"))
        proc=subprocess.Popen([binary,"workspace","--headless","--port","0"],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,stderr=log,env=env,text=True,encoding="utf8")
        try:
            url=proc.stdout.readline().strip()
            if not url.startswith("http://127.0.0.1:"):
                raise RuntimeError("local workspace did not start")
            def live(action, **payload):
                request=Request(url+"/api/live",data=json.dumps(dict(action=action,**payload),allow_nan=False).encode(),
                                headers={"Content-Type":"application/json","Origin":url})
                try:
                    with urlopen(request,timeout=180) as reply:
                        return json.load(reply)
                except HTTPError as error:
                    raise RuntimeError(error.read().decode()[:2500]) from error
            yield live
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)
            proc.stdout.close()


def direction(edit, width):
    rows=[]
    vectors=[]
    head=None
    for axis,coef in zip(edit["axes"],edit["candidate_point"],strict=True):
        name=axis["parameter"].removesuffix(".weight")
        start,stop=axis["start"],axis["stop"]
        if start%width or stop-start!=width or (head is not None and name!=head):
            raise ValueError("this experiment takes full rows of one frozen output weight")
        head=name
        rows.append(start//width)
        vectors.append(torch.tensor(axis["direction"],dtype=torch.float64)*coef*axis.get("scale",1.))
    if len(set(rows))!=len(rows):
        raise ValueError("a row occurs twice")
    return head,rows,torch.stack(vectors)


@torch.inference_mode()
def run(protocol, frozen, directory, *, check_readout_revision=False):
    directory.mkdir(parents=True,exist_ok=True)
    model_path=frozen["model"]
    checked=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype="auto").eval()
    physical=checked.get_output_embeddings()
    path,rows,delta=direction(frozen["edit"],physical.in_features)
    if physical is not checked.get_submodule(path):
        raise ValueError("frozen parameter is not the reference model's output head")
    dense=deepcopy(physical).eval()
    original=physical.weight[rows].clone()
    shared=physical.weight.data_ptr()==checked.get_input_embeddings().weight.data_ptr()
    chunk=frozen["fingerprint_chunk_bytes"]
    parent=state_sha256(checked,chunk)
    if parent!=frozen["edit"]["expected_base_digest"]:
        raise ValueError("independent checkpoint differs from the frozen parent")
    prefix=list(protocol["prefix"])
    doses=protocol["amplitudes"]
    targets=protocol["reference_tokens"]
    if len(doses)!=len(targets) or len(doses)<2 or len(prefix)<2:
        raise ValueError("supply one dose per observed target boundary and a prefix with a cached step")
    eps=protocol["max_abs_logit_error"]
    events=[]
    snapshots=[]
    past=None
    level=0.

    def compare(observed, amplitude):
        # The dense comparison allocates the entire independent output matrix.
        dense.weight[rows]=(original.double()+amplitude*delta).to(dense.weight.dtype)
        expected=dense(hidden)[0,-1]
        actual=torch.tensor(observed["logits"],dtype=expected.dtype)
        if actual.shape!=expected.shape or not torch.isfinite(actual).all():
            raise ValueError("nonfinite or incomplete native vocabulary")
        outside=torch.ones_like(actual,dtype=torch.bool)
        outside[rows]=False
        if not torch.equal(actual[outside],raw[outside]):
            raise ValueError("a vocabulary row outside the edit changed")
        error=float((actual.double()-expected.double()).abs().max())
        if error>eps or int(actual.argmax())!=int(expected.argmax()):
            raise ValueError(f"native and independent dense readouts diverge: {error}")
        return dict(max_abs_logit_error=error,max_abs_hit=float((actual.double()-raw.double()).abs().max()),
                    unchanged_unselected_rows=int(outside.sum()),top_token=int(expected.argmax()),
                    score_sha256=observed["full_logits_sha256"])

    with host(os.environ["ATLAS_BIN"],directory) as live:
        state=live("open",model=model_path,input_ids=prefix[:-1],device="cpu",use_cache=True,
                   fingerprint_chunk_bytes=chunk,observe=dict(last_position_only=False,top_k=1))
        chain=state["weight_chain"]
        if state["base_model_digest"]!=parent:
            raise ValueError("live checkpoint differs from the independent reference")
        def score_boundary():
            return dict(boundary(state),expected_readout_revision=state["readout_revision"]) if check_readout_revision else boundary(state)
        def research(operation,**options):
            nonlocal state
            before=state
            state=live("research",**boundary(state),study=dict(method="readout_rows",operation=operation,**options))
            result=state["research"]
            if ((operation!="bind" and result["root_forward_calls"]!=0) or state["tokens"]!=before["tokens"]
                    or state["revision"]!=before["revision"] or state["weight_chain"]!=chain
                    or result.get("model_state_sha256") not in (None,parent)):
                raise ValueError("a terminal update changed the base, the KV schedule, or the prefix")
            return result

        # First bind follows an ordinary pre-read decode with no captured terminal feature.
        # Its replay must start from the same prefill and reproduce the incremental path.
        warm=checked(input_ids=torch.tensor([prefix[:-1]]),use_cache=True)
        past=warm.past_key_values
        state=live("step",**score_boundary(),reference_token=prefix[-1],include_logits=True)
        if state["forward"]!="prefill" or state["tokens"]!=prefix or not torch.equal(
                torch.tensor(state["logits"],dtype=warm.logits.dtype),warm.logits[0,-1]):
            raise ValueError("initial native and independent parent prefill differ")
        for i in range(len(doses)+1):
            ids=prefix[-1:]
            output=checked(input_ids=torch.tensor([ids]),past_key_values=past,use_cache=True,output_hidden_states=True)
            past=output.past_key_values
            hidden=output.hidden_states[-1]
            raw=output.logits[0,-1]
            if not torch.equal(physical(hidden)[0,-1],raw):
                raise ValueError("reference terminal hidden is not the native affine input")
            current=live("peek",**score_boundary(),include_logits=True,hash_logits=True)
            mode="decode"
            if current["forward"]!=mode or current["cache_len"]!=len(prefix):
                raise ValueError("ordinary live did not keep the reference cache trajectory")
            before=compare(current,level)
            if i==0:
                bound=research("bind",head=path,rows=rows,delta=delta.tolist(),verify_model_state=True)
                handle=bound["handle"]
                snapshots.append(dict(operation="bind",storage=bound["storage"],root_forward_calls=bound["root_forward_calls"],
                                      feature_source=bound.get("feature_source"),supplemental_replay_forwards=bound.get("supplemental_replay_forwards")))
            if i<len(doses):
                level=doses[i]
                result=research("set",handle=handle,amplitude=level,verify_model_state=True)
                handle=result["handle"]
                snapshots.append(dict(operation="set",amplitude=level,storage=result["storage"],root_forward_calls=result["root_forward_calls"]))
            else:
                result=research("release",handle=handle,verify_model_state=True)
                snapshots.append(dict(operation="release",storage=result["storage"],root_forward_calls=result["root_forward_calls"]))
                level=0.
            if check_readout_revision and i==0:
                # A stale client must not consume the pending score or append a token.
                for action in ("peek","step"):
                    try:live(action,**boundary(state),expected_readout_revision=state["readout_revision"]-1)
                    except RuntimeError:pass
                    else:raise ValueError(f"native host accepted {action} from a stale readout")
            effective=live("peek",**score_boundary(),include_logits=True,hash_logits=True)
            after=compare(effective,level)
            if not effective["prediction_reused"] or effective["cache_len"]!=len(prefix):
                raise ValueError("changing a pre-read boundary recomputed its prediction")
            event=dict(position=state["position"],cache_length=len(prefix),mode=mode,amplitude=level,before=before,
                       after=after,model_state_sha256=result["model_state_sha256"],physical_revision=state["revision"],
                       readout_revision=result["readout_revision"])
            if i<len(doses):
                target={} if targets[i] is None else {"reference_token":targets[i]}
                state=live("step",**score_boundary(),hash_logits=True,**target)
                chosen=targets[i] if target else after["top_token"]
                prefix=prefix+[chosen]
                if (state["tokens"]!=prefix or not state["prediction_reused"]
                        or state["full_logits_sha256"]!=after["score_sha256"]):
                    raise ValueError("normal step consumed a different prefix or score distribution")
                event.update(token=chosen,source=state["token_source"])
            events.append(event)
        if not live("close",**boundary(state))["closed"]:
            raise RuntimeError("native session failed to close")
    if state_sha256(checked,chunk)!=parent:
        raise RuntimeError("independent root changed during dense-head control")
    return dict(parent_sha256=parent,checkpoint_revision=Path(model_path).name,model_class=type(checked).__name__,
                dtype=str(physical.weight.dtype),vocabulary=physical.out_features,width=physical.in_features,
                edit_sha256=frozen["edit"]["expected_candidate_sha256"],tied_input_output=shared,head=path,
                edited_rows=rows,direction_sha256=hashlib.sha256(delta.numpy().tobytes()).hexdigest(),
                material=protocol.get("material"),document=protocol.get("document"),
                prefix=protocol["prefix"],retained_token_history=prefix,reference_tokens=targets,amplitudes=doses,
                absolute_tolerance=eps,checked_full_vocabulary_rows=2*len(events)+1,
                prefill_tokens=protocol["prefix"][:-1],unselected_scores_bitwise_equal=True,
                additional_state=snapshots,events=events,full_dense_reference_weight_bytes=dense.weight.nbytes,
                max_abs_logit_error=max(e[m]["max_abs_logit_error"] for e in events for m in ("before","after")),
                max_abs_effect=max(e["after"]["max_abs_hit"] for e in events),
                physical_model_hash_verified_at_every_change=True,checked_readout_revision=check_readout_revision)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("protocol",type=Path)
    cli.add_argument("frozen_direction",type=Path)
    cli.add_argument("directory",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--check-readout-revision",action="store_true")
    args=cli.parse_args()
    result=run(json.loads(args.protocol.read_bytes()),json.loads(args.frozen_direction.read_bytes()),args.directory,
               check_readout_revision=args.check_readout_revision)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({k:result[k] for k in ("edited_rows","checked_full_vocabulary_rows","max_abs_logit_error","max_abs_effect")}))
