"""Locate typed, content-verified premises for a goal without choosing an experiment by age."""
from collections import defaultdict, deque
import json
import os
from pathlib import Path

from .json_pointer import get, parts
from .research_archive import (_linked, _object_shards, _task_bindings, digest, local_path,
                               read_value, TASK_SCHEMA)


def _walk(roots, work, limits, scan):
    seen=set()
    scratch={Path(s).resolve() for k in ("ATLAS_TMPDIR","TMPDIR","TEMP","TMP")
             if (s:=os.environ.get(k))}
    queue=deque(roots)
    while queue:
        if scan["directories"]>=limits["directories"] or scan["entries"]>=limits["entries"]:
            scan["truncated"]=True
            break
        directory=queue.popleft()
        if directory in seen or _linked(directory) or directory==work/"tmp" or directory in scratch:
            continue
        seen.add(directory)
        if _object_shards(directory,set()):
            continue
        scan["directories"]+=1
        try:
            children=[]
            with os.scandir(directory) as entries:
                for item in entries:
                    scan["entries"]+=1
                    if scan["entries"]>limits["entries"]:
                        scan["truncated"]=True
                        return
                    path=Path(item.path)
                    if item.is_dir(follow_symlinks=False):
                        children.append(path)
                    elif item.name.lower().endswith(".json") and item.is_file(follow_symlinks=False):
                        yield path
            queue.extend(sorted(children))
        except OSError as exc:
            scan["issues"].append({"path":str(directory),"reason":str(exc)})


def _compatible(subject, context):
    model=context.get("model")
    if not subject:
        return not any(k in context for k in ("model","checkpoint","revision","frame_id"))
    if not isinstance(subject,dict):
        return False
    if model and subject.get("session") and not context.get("session"):
        return False
    if model and not (context.get("checkpoint") or context.get("revision")):
        return False
    for field,expected in (("checkpoint",context.get("checkpoint")),("revision",context.get("revision")),
                           ("frame",context.get("frame_id")),("device",context.get("device"))):
        if expected is not None and expected!="auto" and subject.get(field)!=expected:
            return False
    return not (model and not context.get("checkpoint") and model!=subject.get("model"))


def locate(work, task_root, schemas, pointers, context, settings, validators=None, providers=None):
    """A completed task binding is stronger evidence than a self-described JSON document."""
    work=Path(work).resolve()
    options={"directories":30000,"entries":180000,"receipt_bytes":256<<20,
             "document_bytes":128<<20,"file_bytes":64<<20,"object_bytes":512<<20}
    if set(settings)-options.keys() or any(type(v) is not int or v<0 for v in settings.values()):
        raise ValueError("unknown research archive limit or negative budget")
    options.update(settings)
    scan={"directories":0,"entries":0,"receipts":0,"receipt_bytes":0,"document_bytes":0,"object_bytes":0,
          "identity_mismatches":0,"unverified":0,"unknown_producer":0,"truncated":False,"issues":[],"limits":options}
    roots=[work]
    if context.get("collections") is not None:
        if not isinstance(context["collections"],list) or not all(isinstance(s,str) for s in context["collections"]):
            raise ValueError("collections must be an array of research directories")
        roots=[local_path(work,s) for s in context["collections"]]
    elif task_root:
        task_root=Path(task_root).resolve()
        if task_root.is_dir() and task_root not in roots:
            roots.insert(0,task_root)
    candidates=defaultdict(dict)
    docs=[]
    pinned=context.get("object")
    if pinned:
        pinned=digest(pinned)
    def address(path):
        # Native XML/JSON structures may also live in an explicitly chosen external task root.
        base=work if path.is_relative_to(work) else Path(task_root).resolve()
        return base,path.relative_to(base).as_posix()
    def record(root,ref,subject):
        if not _compatible(subject,context):
            scan["identity_mismatches"]+=1
            return
        if context.get("task") and ref.get("task")!=context["task"]:
            return
        if pinned and ref["object"]!=pinned:
            return
        candidates[ref["schema"]].setdefault(ref["object"],dict(work=str(root),ref=ref,subject=subject))
    def subject_for(value,schema):
        for check in (validators or {}).get(schema,()):
            check(value)
        paths=pointers.get(schema,set())
        if len(paths)>1:
            raise ValueError(f"conflicting subject declarations for {schema}")
        return get(value,parts(next(iter(paths)))) if paths else None
    for p in _walk(roots,work,options,scan):
        if p.name!='task.json':
            docs.append(p)
            continue
        try:
            size=p.stat().st_size
            if size>options["file_bytes"] or size+scan["receipt_bytes"]>options["receipt_bytes"]:
                scan["truncated"]=True
                continue
            scan["receipt_bytes"]+=size
            task=json.loads(p.read_bytes())
            if not isinstance(task,dict) or task.get("schema")!=TASK_SCHEMA:
                docs.append(p)
                continue
            if context.get("task") and task.get("id")!=context["task"]:
                continue
            scan["receipts"]+=1
            base,relative=address(p)
            requests={(s["id"],a["number"]):a.get("request",{}) for s in task.get("steps",[]) if isinstance(s,dict)
                      for a in s.get("attempts",[]) if isinstance(a,dict) and "number" in a and "id" in s}
            for step,attempt,b in _task_bindings(task):
                schema=b["schema"]
                if schema not in schemas or (pinned and digest(b["object"])!=pinned):
                    continue
                if pointers.get(schema) and not pinned:
                    step_request=requests[step,attempt]
                    actual=step_request.get("request") if isinstance(step_request,dict) and step_request.get("kind")=="worker" else None
                    if not isinstance(actual,dict) or not any(actual.get("op")==name and
                            all(actual.get(k)==v for k,v in fixed.items()) for name,fixed in (providers or {}).get(schema,())):
                        scan["unknown_producer"]+=1
                        continue
                ref={"kind":"task","collection":".","file":relative,"task":task["id"],"step":step,
                     "attempt":attempt,"schema":schema,"object":digest(b["object"])}
                if ref["object"] in candidates[schema]:
                    continue
                from .research_archive import _object_location,_stores
                try:
                    size=_object_location(ref["object"],_stores(task,base,p,None)).stat().st_size
                    if size>options["file_bytes"] or size+scan["object_bytes"]>options["object_bytes"]:
                        scan["truncated"]=True
                        continue
                    scan["object_bytes"]+=size
                    data=read_value(base,ref,max_bytes=options["file_bytes"])
                    record(base,ref,subject_for(data,schema))
                except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:
                    scan["unverified"]+=1
                    scan["issues"].append({"file":relative,"step":step,"reason":str(exc)})
        except (ValueError,OSError,KeyError,TypeError) as exc:
            scan["issues"].append({"file":str(p),"reason":str(exc)})
    # Only search for self-described files for types not found in verified task outputs.
    remaining=schemas-{k for k,matches in candidates.items() if matches}
    if remaining and not context.get("task"):
        needles=[s.encode() for s in remaining]
        for p in sorted(docs,key=lambda path:(len(path.parts),path.as_posix())):
            try:
                size=p.stat().st_size
                if size>options["file_bytes"] or size+scan["document_bytes"]>options["document_bytes"]:
                    scan["document_scan_limited"]=True
                    continue
                scan["document_bytes"]+=size
                raw=p.read_bytes()
                if not any(needle in raw for needle in needles):
                    continue
                value=json.loads(raw)
                schema=value.get("schema") if isinstance(value,dict) else None
                if isinstance(schema,str) and schema in remaining:
                    if pointers.get(schema) and not pinned:
                        scan["unknown_producer"]+=1
                        continue
                    import hashlib
                    base,relative=address(p)
                    ref={"kind":"document","collection":".","file":relative,"schema":schema,"object":hashlib.sha256(raw).hexdigest()}
                    record(base,ref,subject_for(value,schema))
            except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
                scan["issues"].append({"file":str(p),"reason":str(exc)})
    return {schema:list(entries.values()) for schema,entries in candidates.items() if entries},scan
