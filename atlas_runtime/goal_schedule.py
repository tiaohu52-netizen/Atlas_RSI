"""Compile a named scientific question from installed declarations and measured premises."""
from collections import defaultdict
from hashlib import sha256
import unicodedata

from .derivation_program import PLAN_SCHEMA,canonical,compile_program
from .goal_archive import locate
from .json_pointer import get,parts
from .research_context import load_context


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().strip(" \t\n?？。!.！").split())


def _matches(question,names):
    text=normalize(question)
    if text in names:
        return True
    # Allow an imperative wrapper around a whole declared question. Avoid assigning
    # meaning to arbitrary substring matches or changing scientific qualifiers.
    for prefix in ("求","计算","测量","请计算","请测量","compute ","measure "):
        if text.startswith(prefix) and text[len(prefix):].strip() in names:
            return True
    return False


def _inputs(op,ctx):
    fixed=dict(op["fixed"])
    missing=[]
    for required,fields in [(True,op.get("context",{})),(False,op.get("context_optional",{}))]:
        for name,pointer in fields.items():
            try:
                value=get(ctx,parts(pointer))
            except (KeyError,IndexError,TypeError):
                if required:
                    missing.append(pointer)
                continue
            if name in fixed and fixed[name]!=value:
                missing.append(pointer)
            else:
                fixed[name]=value
    ports={k:p["schema"] for k,p in op["ports"].items() if p.get("required",True) and k not in fixed}
    if op["required"] is None:
        missing.append("required request fields not declared")
    else:
        missing.extend(sorted(set(op["required"])-set(ports)-set(fixed)))
    if len(set(ports.values()))!=len(ports):
        missing.append("separate evidence roles for same-type inputs")
    for clause in op.get("constraints",[]):
        if clause["kind"]!="at_least_one" or not set(clause["ports"]).intersection(ports.keys()|fixed.keys()):
            missing.append("unselected alternative port set")
    return fixed,ports,missing


def _routes(ops,target,goals,ctx):
    producers=defaultdict(list)
    pointers=defaultdict(set)
    for address,op in ops.items():
        if op["automatic"]:
            producers[op["schema"]].append(address)
        if op.get("subject"):
            pointers[op["schema"]].add(op["subject"])
    usable={}
    missing={}
    leaves=set()
    todo=[target]
    seen=set()
    while todo:
        product=todo.pop()
        if product in seen:
            continue
        seen.add(product)
        methods=goals if product==target else producers[product]
        computable=False
        for address in methods:
            op=ops[address]
            fixed,ports,gaps=_inputs(op,ctx)
            if gaps:
                missing[address]=gaps
                continue
            usable[address]=(op,fixed,ports)
            computable=True
            todo.extend(ports.values())
            if op.get("source_calls") and product!=target:
                leaves.add(product)
        if not computable and product!=target and product!="application/json":
            leaves.add(product)
    return usable,leaves,pointers,missing


def _cases(found):
    """Whole-value products stay attached to their measured subject. Never zip unmatched arrays."""
    cohorts=defaultdict(lambda:defaultdict(list))
    for schema,entries in found.items():
        for entry in entries:
            ref=entry["ref"]
            if entry["subject"] is not None:
                cohort=canonical(entry["subject"])
            else:
                cohort=canonical([schema,ref["object"]])
            cohorts[cohort][schema].append(entry)
    cases=[]
    for identity,group in sorted(cohorts.items()):
        if all(len(items)==1 for items in group.values()):
            cases.append((identity,{s:v[0] for s,v in group.items()}))
        elif len(group)==1:
            schema=next(iter(group))
            cases.extend((identity+":"+v["ref"]["object"],{schema:v}) for v in group[schema])
        else:
            raise ValueError("multiple noninterchangeable operands within one subject; select a narrower research context")
    return cases


def _failure(envelope,status,information):
    plan={"status":status,"unresolved":[envelope["goal"]],"targets":{},"graph":[],"goal_resolution":information}
    return {"schema":PLAN_SCHEMA,"plan":plan,"program":{**{k:v for k,v in envelope.items() if k!="derive"},"steps":[]}}


def compile_goal(envelope,ops,work,workspace,task_root=None,host_sessions=()):
    question=envelope["goal"]
    if not isinstance(question,str) or not question.strip():
        raise ValueError("supply a research goal")
    settings=envelope.get("derive",{})
    if set(settings)-{"current","archive_limits","max_subjects","limits","max_states"}:
        raise ValueError("a goal-only request accepts research context and resource limits")
    available={a:{normalize(n) for n in op.get("goals",[])} for a,op in ops.items() if op.get("goals")}
    matched=[a for a,names in available.items() if _matches(question,names)]
    info={"question":question,"advertised_by":matched}
    if not matched:
        info["available_goals"]=sorted({n for op in ops.values() for n in op.get("goals",[])})
        return _failure(envelope,"unknown_goal",info)
    targets={ops[a]["schema"] for a in matched}
    if len(targets)!=1 or not all(ops[a]["automatic"] for a in matched):
        return _failure(envelope,"needs_method_selection",info)
    try:
        ctx,source=load_context(work,workspace,settings.get("current"))
    except (OSError,ValueError,TypeError) as exc:
        info["missing_context"]=str(exc)
        return _failure(envelope,"needs_context",info)
    info.update(context_source=source,context_identity={
        k:ctx[k] for k in ("model","revision","checkpoint","frame_id","device","session","session_root","boundary","position") if k in ctx})
    target=targets.pop()
    usable,leaves,pointers,gaps=_routes(ops,target,matched,ctx)
    if not ctx and any("/session" in reasons for reasons in gaps.values()) and callable(host_sessions):
        from subprocess import TimeoutExpired
        try:
            host_sessions=host_sessions()
        except (OSError,ValueError,TimeoutExpired) as exc:
            info["host_error"]=str(exc)
            return _failure(envelope,"current_host_unavailable",info)
    if not ctx and not callable(host_sessions) and host_sessions and any("/session" in reasons for reasons in gaps.values()):
        if len(host_sessions)!=1:
            info["active_sessions"]=list(host_sessions)
            return _failure(envelope,"needs_current_session",info)
        ctx={"session":host_sessions[0],"session_root":str(task_root)}
        info.update(context_source="live_host",context_identity=ctx.copy())
        usable,leaves,pointers,gaps=_routes(ops,target,matched,ctx)
    info["missing_conditions"]=gaps
    if ctx.get("session"):
        resident_schemas={op["schema"] for op,_,_ in usable.values() if "/session" in op.get("context",{}).values()}
        usable={a:v for a,v in usable.items() if not (v[0]["schema"] in resident_schemas
                and v[0].get("source_calls") and "/session" not in v[0].get("context",{}).values())}
    from importlib import import_module
    validators=defaultdict(set)
    providers=defaultdict(list)
    for op in ops.values():
        if op.get("subject") and op["kind"]=="worker":
            providers[op["schema"]].append((op["operation"],op["fixed"]))
        if op["schema"] in leaves and op.get("evidence_check"):
            module,attr=op["evidence_check"].split(":",1)
            validators[op["schema"]].add(getattr(import_module(module),attr))
    found,scan=locate(work,task_root,leaves,pointers,ctx,settings.get("archive_limits",{}),validators,providers) if leaves and not ctx.get("session") else ({},{})
    info["archive_search"]=scan
    if (scan.get("truncated") or scan.get("document_scan_limited")) and not ctx.get("object"):
        if not ctx.get("model"):
            return _failure(envelope,"archive_budget",info)
        info["archive_fallback"]="incomplete search; evaluate the selected current object"
        found={}
    if ctx.get("model") and not ctx.get("revision"):
        for schema,records in list(found.items()):
            revisions={r["subject"].get("revision") for r in records if r["subject"]}
            if len(revisions)>1:
                info.setdefault("conflicting_revisions",{})[schema]=sorted(str(rev) for rev in revisions)
                del found[schema]
    try:
        cases=_cases(found)
    except ValueError as exc:
        info["ambiguous_premises"]=str(exc)
        if not ctx.get("model"):
            return _failure(envelope,"ambiguous_premises",info)
        cases=[]
    limit=settings.get("max_subjects",32)
    if type(limit) is not int or limit<1:
        raise ValueError("max_subjects must be positive")
    if len(cases)>limit:
        info["subject_count"]=len(cases)
        return _failure(envelope,"subject_budget",info)
    if not cases:
        cases=[("",{})]
    study={"targets":[],"methods":{},"archives":[],"discover":False}
    if "limits" in settings:study["limits"]=settings["limits"]
    if "max_states" in settings:study["max_states"]=settings["max_states"]
    info["subjects"]=[]
    for identity,premises in cases:
        key=sha256(identity.encode()).hexdigest()[:16] if len(cases)>1 else ""
        def fact(schema):return key+"/"+schema if key else schema
        goal=fact(target)
        study["targets"].append(goal)
        origins={}
        for schema,entry in premises.items():
            ref=entry["ref"]
            study["archives"].append({**ref,"work":entry["work"],"product":fact(schema),
                                      "max_file_bytes":scan["limits"]["file_bytes"]})
            origins[schema]=ref
        for address,(op,fixed,ports) in usable.items():
            # Do not overwrite observed inputs with recomputations. If the goal
            # has other missing inputs, their producers are still planned normally.
            if op["schema"] in premises:
                continue
            config={"operation":address,"inputs":{k:fact(v) for k,v in ports.items()},"product":fact(op["schema"])}
            if fixed and op["kind"]=="worker":config["request"]=fixed
            if op.get("source_calls") and ctx.get("device"):config["options"]={"device":ctx["device"]}
            study["methods"][fact(address)]=config
        info["subjects"].append({"target":goal,"archived_premises":origins,
                                 "subject":next((v["subject"] for v in premises.values() if v["subject"]),None)})
    result=compile_program(dict(envelope,derive=study),ops)
    report=result["plan"]
    report["goal_resolution"]=info
    for step in result["program"]["steps"]:
        req=step.get("request",{})
        if req.get("op")=="archive_read" and ctx.get("checkpoint") and ctx.get("model"):
            req["checkpoint_guard"]={"model":ctx["model"],"checkpoint":ctx["checkpoint"]}
    result["program_sha256"]=sha256(canonical(result["program"]).encode()).hexdigest()
    return result
