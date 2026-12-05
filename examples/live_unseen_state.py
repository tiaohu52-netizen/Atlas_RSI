"""Compare ordinary live KV generation to fixed-block sensing and both output shapes on a second model."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

import numpy as np


def softmax_comparison(x,y):
    x,y=map(lambda a:np.asarray(a,dtype=np.float64),(x,y))
    if x.shape!=y.shape or x.ndim!=1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("paired score rows differ in shape or include nonfinite scores")
    d=x-y
    def logp(v):
        v=v-v.max()
        return v-np.log(np.exp(v).sum())
    px,py=logp(x),logp(y)
    return dict(elements=len(x),max_abs=float(abs(d).max()),rms=float(np.sqrt(np.mean(d*d))),
                kl_live_to_reference=float(np.sum(np.exp(px)*(px-py))),top_token_equal=int(x.argmax())==int(y.argmax()))


def run(request_file,directory):
    directory=directory.resolve()
    directory.mkdir(parents=True,exist_ok=True)
    req=json.loads(request_file.read_bytes())
    settings=req["controller"]
    source=req["tokens"]
    references,generated=req["reference_count"],req["greedy_count"]
    capture=set(req["capture_score_steps"])
    env=dict(os.environ)
    binary=env["ATLAS_BIN"]
    start=req.get("initial_length",1)
    records=[];native_rows={};transcript=[]
    with tempfile.TemporaryDirectory(dir=directory) as root:
        env.update(ATLAS_WORK=root,ATLAS_STORE=str(Path(root)/"store"))
        with (directory/"host.log").open("w",encoding="utf8") as err:
            p=subprocess.Popen([binary,"workspace","--headless","--port","0"],stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,stderr=err,env=env,text=True,encoding="utf8")
            try:
                url=p.stdout.readline().strip()
                if not url.startswith("http://127.0.0.1:"):raise RuntimeError("workspace did not bind loopback")
                def live(action,**kwargs):
                    q=urllib.request.Request(url+"/api/live",data=json.dumps(dict(action=action,**kwargs)).encode(),
                                             headers={"Content-Type":"application/json","Origin":url})
                    try:
                        with urllib.request.urlopen(q,timeout=180) as r:return json.load(r)
                    except urllib.error.HTTPError as exc:
                        raise RuntimeError(exc.read().decode()[:2000]) from exc
                state=live("open",model=settings["model"],input_ids=source[:start],device="cpu",use_cache=True,
                           observe={"last_position_only":False,"vocab_chunk_size":4096},
                           fingerprint_chunk_bytes=settings["fingerprint_chunk_bytes"])
                session=state["session"]
                def boundary():
                    return dict(session=session,expected_position=state["position"],expected_revision=state["revision"])
                state=live("research",study=dict(settings,method="state_controller",operation="bind"),**boundary())
                handle=state["research"]["controller"]
                for i in range(references+generated):
                    old=list(state["tokens"])
                    state=live("research",study=dict(method="state_controller",operation="decide",controller=handle),**boundary())
                    c=state["research"]
                    target={} if i>=references else {"reference_token":source[start+i]}
                    read=live("peek",hash_logits=True,include_logits=i in capture,**boundary(),**target)
                    if i in capture:native_rows[i]=read["logits"]
                    state=live("step",hash_logits=True,**boundary(),**target)
                    if not state["prediction_reused"] or state["tokens"]!=old+[state["token"]]:
                        raise ValueError("ordinary step failed to consume the selected boundary")
                    records.append(dict(prefix=old,target=state["token"]))
                    transcript.append(dict(position=i,amplitude=c["amplitude"],previous=c["previous_amplitude"],
                            changed=c["committed"],revision=state["revision"],mode=read["forward"],features=c["features"],
                            hash=state["full_logits_sha256"],token=state["token"],nin=read["distribution"]["selected_nll_nats"],
                            generated=i>=references))
                    if state["finished"]:break
                if state["finished"]:raise ValueError("cannot verify explicit release after an EOS boundary")
                final_prefix=list(state["tokens"])
                state=live("research",study=dict(method="state_controller",operation="release",controller=handle),**boundary())
                assert state["research"]["parent_restored"] and state["tokens"]==final_prefix
                z=live("peek",hash_logits=True,include_logits=True,**boundary())
                assert live("close",**boundary())["closed"]
            finally:
                p.stdin.close()
                if p.poll() is None:p.terminate()
                p.wait(timeout=30);p.stdout.close()
    def worker(q,name):
        task=directory/(name+"-request.json")
        task.write_text(json.dumps(q,separators=(",",":")),encoding="utf8")
        with (directory/(name+".log")).open("w",encoding="utf8") as err:
            data=subprocess.check_output([binary,"worker","--request-file",str(task),"--device","cpu"],stderr=err)
        return json.loads(data.splitlines()[-1])["done"]["output"]["value"]
    arms={}
    for shape in ("fixed_blocks","document"):
        q=dict(settings,op="state_policy_execute",output_prefix_shape=shape,steps=records,capture_score_steps=sorted(native_rows))
        calculated=worker(q,"compare-"+shape)
        maxima=[]; matching=0;hits=0;sample={}
        for i,(x,y) in enumerate(zip(transcript,calculated["results"],strict=True)):
            assert x["amplitude"]==y["amplitude"] and x["features"]==y["features"]
            maxima.append(abs(x["nin"]-y["reference_nll"]))
            matching+=x["hash"]==y["logit_sha256"]
            if x["generated"]:hits+=x["token"]==y["top_token"]
            if i in native_rows:sample[str(i)]=softmax_comparison(native_rows[i],y["logits"])
        arms[shape]=dict(max_abs_nll_error=max(maxima),equal_score_hashes=matching,greedy_matches=hits,samples=sample,
                         all_state_decisions_match=True)
    q=dict(settings,op="state_policy_execute",steps=[dict(prefix=final_prefix)],output_prefix_shape="document",
           policy=dict(amplitudes=[0.],tree={"action":0.}),capture_score_steps=[0])
    parent=worker(q,"confirm-parent")["results"][0]
    comparison=softmax_comparison(z["logits"],parent["logits"])
    result=dict(model=settings["model"],parent_sha256=settings["edit"]["expected_base_digest"],
        candidate_sha256=settings["edit"]["expected_candidate_sha256"],material=req["material"],
        source_document=req["document"],policy_sha256=state["research"]["policy_sha256"],
        mapping_target_shape=settings["feature_map"]["target_observation_profile"],live_cache_requested=True,
        session_loads=1,independent_reference_loads=3,steps=len(transcript),greedy_tokens=sum(t["generated"] for t in transcript),
        switched=sum(t["changed"] for t in transcript),amplitudes=[t["amplitude"] for t in transcript],
        equal_final_parent_hash=z["full_logits_sha256"]==parent["logit_sha256"],restored_parent_scores=comparison,
        parent_state_verified=True,release_kept_all_tokens=True,tokens=final_prefix,comparisons=arms,
        step_modes=[t["mode"] for t in transcript])
    (directory/"verification.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(json.dumps({k:result[k] for k in ("steps","amplitudes","switched","greedy_tokens","restored_parent_scores")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("request",type=Path)
    p.add_argument("directory",type=Path)
    a=p.parse_args();run(a.request,a.directory)
