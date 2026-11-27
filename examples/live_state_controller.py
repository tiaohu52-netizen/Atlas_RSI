"""Exercise a frozen controller via the native live endpoint, then independently replay the emitted prefixes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request


def verify(request_path,directory,references,generated,kv=False):
    req=json.loads(request_path.read_bytes())
    directory=directory.resolve()
    directory.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ)
    binary=env["ATLAS_BIN"]
    source=req["steps"]
    bind={k:req[k] for k in ("policy","edit","sequence_block","vocab_block","tile_elements","control_sequences",
                            "prefix_shape","context_limit","padding_id","projection_history","feature_map","linear_readout") if k in req}
    if references>len(source):raise ValueError("not enough registered reference inputs")
    transcript=[];checks=[];records=[]
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        env.update(ATLAS_WORK=scratch,ATLAS_STORE=str(Path(scratch)/"store"))
        with (directory/"host.log").open("w",encoding="utf8") as err:
            proc=subprocess.Popen([binary,"workspace","--headless","--port","0"],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,stderr=err,text=True,encoding="utf8",env=env)
            try:
                url=proc.stdout.readline().strip()
                if not url.startswith("http://127.0.0.1:"):raise RuntimeError("native workspace did not bind loopback")
                def live(action,**kwargs):
                    payload=dict(action=action,**kwargs)
                    request=urllib.request.Request(url+"/api/live",data=json.dumps(payload).encode(),
                               headers={"Origin":url,"Content-Type":"application/json"})
                    try:
                        with urllib.request.urlopen(request,timeout=150) as result:return json.load(result)
                    except urllib.error.HTTPError as exc:
                        raise RuntimeError(exc.read().decode()[:1500]) from exc
                state=live("open",model=req["model"],input_ids=source[0]["prefix"],device="cpu",use_cache=kv,
                           observe={"last_position_only":False,"vocab_chunk_size":4096},
                           fingerprint_chunk_bytes=req["fingerprint_chunk_bytes"])
                session=state["session"]
                def boundary():
                    return dict(session=session,expected_position=state["position"],expected_revision=state["revision"])
                def research(**opts):
                    return live("research",study=dict(method="state_controller",**opts),**boundary())
                state=research(operation="bind",**bind)
                bound=state["research"]["controller"]
                for i in range(references+generated):
                    prefix=list(state["tokens"])
                    previous=state["revision"]
                    state=research(operation="decide",controller=bound)
                    control=state["research"]
                    targetkw={}
                    if i<references:
                        if prefix!=source[i]["prefix"]:raise ValueError("reference inputs must form a single trajectory")
                        targetkw["reference_token"]=source[i]["target"]
                    at=state["position"]
                    reading=live("peek",hash_logits=True,**boundary(),**targetkw)
                    state=live("step",hash_logits=True,**boundary(),**targetkw)
                    assert state["position"]==at+1 and state["tokens"]==prefix+[state["token"]]
                    assert state["prediction_reused"] and state["full_logits_sha256"]==reading["full_logits_sha256"]
                    assert previous+int(control["committed"])==state["revision"]
                    transcript.append(dict(position=at,from_amplitude=control["previous_amplitude"],amplitude=control["amplitude"],
                                 committed=control["committed"],revision=state["revision"],token=state["token"],
                                 generated=i>=references,score_sha256=state["full_logits_sha256"],
                                 score_mode=reading["forward"],nll=reading["distribution"]["selected_nll_nats"]))
                    records.append(dict(prefix=prefix,target=state["token"]))
                    checks.append(control["features"])
                    if state["finished"]:break
                if state["finished"]:
                    raise ValueError("sequence stopped at EOS before explicit release; close still discards the session")
                prefix=list(state["tokens"])
                state=research(operation="release",controller=bound)
                assert state["research"]["parent_restored"] and state["tokens"]==prefix
                released=live("peek",hash_logits=True,**boundary())
                close=live("close",**boundary())
                assert close["closed"]
            finally:
                proc.stdin.close()
                if proc.poll() is None:proc.terminate()
                proc.wait(timeout=30)
                proc.stdout.close()
    replay=dict(req,steps=records)
    # Include a parent read at release in a separate constant-zero control using the identical final prefix.
    control=dict(req,steps=[{"prefix":prefix}],policy={"tree":{"action":0.},"amplitudes":[0.]})
    def run(q,label):
        path=directory/(label+"-request.json")
        path.write_text(json.dumps(q,ensure_ascii=False),encoding="utf8")
        with (directory/(label+".log")).open("w",encoding="utf8") as err:
            raw=subprocess.check_output([binary,"worker","--device","cpu","--request-file",str(path)],stderr=err)
        return json.loads(raw.splitlines()[-1])["done"]["output"]["value"]
    evidence=run(replay,"trajectory")
    parent=run(control,"release")
    errors=[]
    matches=0
    for t,row,x in zip(transcript,evidence["results"],checks,strict=True):
        assert t["amplitude"]==row["amplitude"] and x==row["features"]
        same=t["score_sha256"]==row["logit_sha256"]
        matches+=same
        if not kv or t["committed"]:assert same
        if t["generated"]:assert t["token"]==row["top_token"]
        errors.append(abs(t["nll"]-row["reference_nll"]))
    assert max(errors)<=req["control_max_abs_nll_error"]
    assert parent["results"][0]["logit_sha256"]==released["full_logits_sha256"]
    assert len({t["amplitude"] for t in transcript})>=3
    assert any(t["from_amplitude"]>0 and t["amplitude"]==0 for t in transcript)
    out=dict(session=session,model=req["model"],base_sha256=req["edit"]["expected_base_digest"],
             candidate_sha256=req["edit"]["expected_candidate_sha256"],policy_sha256=state["research"]["policy_sha256"],
             total_steps=len(transcript),greedy_tokens=sum(t["generated"] for t in transcript),
             direction_changes=sum(t["committed"] for t in transcript),scores_matching=matches,
             use_cache=kv,max_abs_nll_error=max(errors),nll_tolerance=req["control_max_abs_nll_error"],
             parent_restored=True,release_kept_prefix=prefix,release_score_sha256=released["full_logits_sha256"],
             session_loads=1,independent_verification_loads=2,transcript=transcript)
    (directory/"verification.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(out["total_steps"],out["greedy_tokens"],out["direction_changes"],[t["amplitude"] for t in transcript])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("request",type=Path)
    p.add_argument("directory",type=Path)
    p.add_argument("--references",type=int,default=19)
    p.add_argument("--generated",type=int,default=8)
    p.add_argument("--kv",action="store_true")
    a=p.parse_args()
    verify(a.request,a.directory,a.references,a.generated,a.kv)
