"""Compile a named scientific question from installed declarations and measured premises."""
from collections import defaultdict
from hashlib import sha256
import re

from .derivation_program import PLAN_SCHEMA,canonical,compile_program
from .goal_relations import RELATION_SCHEMA,concepts,normalize,unknown_units
from .goal_archive import locate
from .json_pointer import get,parts
from .research_context import load_context


#: Imperative wrappers that may sit in front of a whole declared question.
_PREFIXES=("求","计算","测量","请计算","请测量","compute ","measure ")

#: Words that carry no retrieval content.
_STOPWORDS={"the","and","for","with","that","this","are","was","has","have","from","into","its","per"}

#: A refused question asks for something else; it must not select a method.
#: The markers are negated imperatives, so a negation inside a noun phrase
#: ("names not in the registry", "没有注册的名称") leaves the question asking for
#: the goal instead of refusing it.
_NEGATIONS=("don't","dont","do not","cannot","can't","never","avoid","exclude",
            "不要","不能","无法","不用","不必","别","勿")

#: Exact equality (and the imperative wrapper around it) outranks every relaxed match.
_EXACT=2.9


def _subject_key(identity):
    """Subject identity product prefix: the full sha256, bare hex."""
    return sha256(identity.encode()).hexdigest()


def _tokens(text):
    """Content units of a goal or question: Latin words plus CJK characters."""
    latin={word for word in re.findall(r"[a-z0-9_]+",text) if len(word)>2 and word not in _STOPWORDS}
    cjk={char for char in text if "一"<=char<="鿿"}
    return latin|cjk


def _negated(question,goal):
    """True when the question refuses the goal instead of asking for it."""
    lowered=question.casefold()
    name=goal.casefold()
    return any(marker in lowered and marker not in name for marker in _NEGATIONS)


#: Score bands: containment, narrowing, shared vocabulary, declared relation.
_CONTAIN=1.1
_NARROW=0.9
_SHARED=0.8
_RELATION=0.6
#: Share of a goal's concepts that a relation match requires, and the least
#: number of shared concepts: one concept alone cannot carry a paraphrase.
_RELATION_FLOOR=0.6
_RELATION_SHARED=2


def similarity(question,goal):
    """Match strength of one declared goal, with the evidence that produced it.

    kind names the level that decided the score: exact or imperative form,
    containment, narrowing, shared vocabulary, or a declared concept relation.
    score is a float; it is None when the question carries content outside the
    declared relation vocabulary and no level above supplied evidence.
    """
    text=normalize(question)
    name=normalize(goal)
    if not text or not name:
        return {"kind":"empty","score":0.0,"evidence":{}}
    if text==name:
        return {"kind":"exact","score":3.0,"evidence":{"form":"exact"}}
    for prefix in _PREFIXES:
        if text.startswith(prefix) and text[len(prefix):].strip()==name:
            return {"kind":"imperative","score":_EXACT,"evidence":{"form":"imperative"}}
    if _negated(question,name):
        return {"kind":"refused","score":0.0,"evidence":{"refusal":True}}
    goal_tokens=_tokens(name)
    question_tokens=_tokens(text)
    if not goal_tokens or not question_tokens:
        return {"kind":"none","score":0.0,"evidence":{}}
    if goal_tokens<=question_tokens:
        return {"kind":"containment","score":_CONTAIN,
                "evidence":{"goal_tokens":sorted(goal_tokens)}}
    if question_tokens<=goal_tokens:
        if len(question_tokens)<3:
            return {"kind":"none","score":0.0,"evidence":{"tokens":sorted(question_tokens)}}
        return {"kind":"narrowing","score":_NARROW+0.1*len(question_tokens)/len(goal_tokens),
                "evidence":{"tokens":sorted(question_tokens)}}
    shared=goal_tokens&question_tokens
    if len(shared)>=3 and len(shared)/len(goal_tokens)>=0.6:
        return {"kind":"shared","score":_SHARED+0.1*len(shared)/len(goal_tokens),
                "evidence":{"tokens":sorted(shared)}}
    goal_concepts=concepts(name)
    question_concepts=concepts(text)
    common=sorted(set(goal_concepts)&set(question_concepts))
    if goal_concepts and len(common)>=_RELATION_SHARED:
        ratio=len(common)/len(goal_concepts)
        if ratio>=_RELATION_FLOOR:
            return {"kind":"relation","score":_RELATION+0.1*ratio,
                    "evidence":{"concepts":common,"ratio":ratio,
                                "surfaces":{concept:goal_concepts[concept] for concept in common}}}
    goal_units=unknown_units(name)
    question_units=unknown_units(text)
    # The question is the text under interpretation. When its content units fall
    # outside the declared vocabulary, no relation is a verdict.
    unreadable=question_units["latin"] or question_units["cjk"]
    if unreadable:
        return {"kind":"undetermined","score":None,
                "evidence":{"goal_units":goal_units,"question_units":question_units}}
    return {"kind":"none","score":0.0,"evidence":{"concepts":common}}


def _matches(question,names):
    """Best computable match of a question against declared goal names.

    Returns (record, names, undetermined): the strongest record, the declared
    names that hold at that strength, and the names whose similarity falls
    outside the declared relation vocabulary. A missing record with undetermined
    names is not a verdict that nothing matched.
    """
    records=[(similarity(question,name),name) for name in names]
    undetermined=sorted(name for record,name in records if record["score"] is None)
    known=[(record,name) for record,name in records if record["score"] is not None]
    if not known:
        return None,[],undetermined
    best=max(record["score"] for record,_ in known)
    if best<=0:
        return None,[],undetermined
    best_record=next(record for record,_ in known if record["score"]==best)
    return best_record,[name for record,name in known if record["score"]==best],undetermined


def goal_ownership(ops):
    """Violations of the one-owner rule over declared goal phrases.

    Every phrase maps to the operations that declare it. A phrase with one claimant
    is the normal case and is not reported; a phrase with several claimants is
    returned sorted by phrase with the claiming addresses.
    """
    owners=defaultdict(set)
    for address,op in ops.items():
        for name in op.get("goals",[]) or []:
            owners[name].add(address)
    return [{"goal":name,"operations":sorted(addresses)}
            for name,addresses in sorted(owners.items()) if len(addresses)>1]


#: Declaration fields that decide what a selected method compiles to.
_PLAN_FIELDS=("schema","automatic","kind","fixed","required","constraints","ports",
              "context","context_optional","subject","source_calls","version")


def _declaration(op):
    return canonical({field:op.get(field) for field in _PLAN_FIELDS})


def _interchangeable(ops,addresses):
    """True when every operation at these addresses compiles the same program."""
    return len({_declaration(ops[address]) for address in addresses})==1


def _siblings(ops,address,shared):
    """Goals an operation declares besides the shared phrases."""
    return sorted(name for name in (ops[address].get("goals",[]) or []) if name not in shared)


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
    scored=[]
    outside=[]
    for address,op in ops.items():
        record,names,undetermined=_matches(question,op.get("goals",[]))
        if record is not None:
            scored.append((address,record,names))
        if undetermined:
            outside.append({"operation":address,"goals":undetermined})
    info={"question":question}
    if not scored:
        info["advertised_by"]=[]
        info["available_goals"]=sorted({n for op in ops.values() for n in op.get("goals",[])})
        if outside:
            # The question carries content the relation table does not cover: its
            # pairs stay undetermined records instead of zero scores. Resolution
            # still states the declared set, which is fully known.
            info["similarity_undetermined"]=outside
        return _failure(envelope,"unknown_goal",info)
    best=max(record["score"] for _,record,_ in scored)
    entries=[(address,record,names) for address,record,names in scored if record["score"]==best]
    # Explicit weighting: an automatic producer wins over a declaration that cannot plan.
    automatic=[entry for entry in entries if ops[entry[0]].get("automatic")]
    if automatic:
        entries=automatic
    matched=sorted({address for address,_,_ in entries})
    info["advertised_by"]=matched
    info["goal_match"]={"kind":"exact" if best>=_EXACT else "relaxed","score":best,
                        "basis":entries[0][1]["kind"],"evidence":entries[0][1]["evidence"],
                        "relation":RELATION_SCHEMA,
                        "goals":sorted({name for _,_,names in entries for name in names})}
    # One declared phrase belongs to one operation. A phrase claimed by several is a
    # constraint violation; its claimants either compile the same program, which
    # gives one owner address, or the caller has to pick a method.
    shared=sorted({name for _,_,names in entries for name in names})
    collisions=[violation for violation in goal_ownership(ops) if violation["goal"] in shared]
    if collisions and best>=_EXACT:
        holders=sorted({address for violation in collisions for address in violation["operations"]})
        planning=[address for address in holders if ops[address].get("automatic")]
        owner=None
        basis=""
        if len(planning)==1:
            owner=planning[0]
            basis="single automatic producer"
        elif planning and _interchangeable(ops,planning):
            owner=planning[0]
            basis="identical planning declarations"
        if owner is not None and owner in {address for address,_,_ in entries}:
            entries=[entry for entry in entries if entry[0]==owner]
            info["goal_collisions"]=collisions
            info["method_identity"]={"goals":shared,"operations":holders,
                                     "selected":owner,"basis":basis}
            matched=sorted({address for address,_,_ in entries})
            info["advertised_by"]=matched
        else:
            info["goal_collisions"]=collisions
            info["conflict"]={"goals":shared,"operations":holders,
                              "distinguishing":{address:_siblings(ops,address,shared)
                                                for address in holders}}
            return _failure(envelope,"needs_method_selection",info)
    targets={ops[a]["schema"] for a in matched}
    if len(targets)!=1 or not all(ops[a]["automatic"] for a in matched):
        if best<_EXACT:
            # A relaxed match that cannot pick one method is not a verdict: it stays
            # unknown instead of pretending the caller has to choose a method.
            info["near_misses"]=[{"operation":address,"goals":names,"score":record["score"],
                                  "basis":record["kind"]} for address,record,names in entries]
            return _failure(envelope,"unknown_goal",info)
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
        key=_subject_key(identity) if len(cases)>1 else ""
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
