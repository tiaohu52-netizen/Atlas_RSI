"""Discover research values inside a selected local collection and reopen pinned values."""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from itertools import islice


from atlas_runtime.contract.generated import schema_id


TASK_SCHEMA = schema_id("agent_task")
CATALOG_SCHEMA = schema_id("research_archive")


def work_root(explicit=None):
    from .paths import project_root
    return Path(explicit or os.environ.get("ATLAS_WORK") or project_root()/"work").expanduser().resolve()


def local_path(root, name):
    p=Path(name)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError("research collection and file addresses must be relative to their root")
    path=root/p
    if not path.resolve().is_relative_to(root) or any(_linked(parent) for parent in (path,*path.parents) if parent.is_relative_to(root) and parent != root):
        raise ValueError("linked research paths require an explicitly chosen root")
    return path


def _linked(path):
    if path.is_symlink():
        return True
    return path.exists() and bool(getattr(path.lstat(),"st_file_attributes",0) & getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0))


def _object_shards(path,known_stores):
    if path.name!="objects" or (path.parent.name!="store" and path.parent not in known_stores):
        return False
    # Recognize the store's reserved objects/<two hex digits>/<digest> layout.
    with os.scandir(path) as children:
        return all(len(child.name)==2 and all(c in "0123456789abcdef" for c in child.name)
                   and child.is_dir(follow_symlinks=False) for child in children)


def digest(value):
    raw=value.removeprefix("sha256:") if isinstance(value,str) else ""
    if len(raw)!=64 or any(c not in "0123456789abcdef" for c in raw):
        raise ValueError("expected a lowercase SHA-256 digest")
    return raw


def _task_bindings(task):
    steps=task["steps"]
    if not isinstance(task.get("id"),str) or not isinstance(steps,list):
        raise ValueError("task.steps must be a list")
    rows=[]
    step_ids=set()
    for step in steps:
        if not isinstance(step,dict) or not isinstance(step.get("attempts"),list) or not isinstance(step.get("id"),str):
            raise ValueError("task steps must contain attempt lists")
        if step["id"] in step_ids:
            raise ValueError("duplicate task step identity")
        step_ids.add(step["id"])
        numbers=set()
        for attempt in step["attempts"]:
            if not isinstance(attempt,dict) or type(attempt.get("number")) is not int or attempt["number"] in numbers:
                raise ValueError("invalid task attempt")
            numbers.add(attempt["number"])
            binding=attempt.get("binding") or {}
            if not isinstance(binding,dict):
                raise ValueError("invalid task binding")
            if (attempt.get("status")=="ready" and binding.get("kind")=="artifact"
                    and isinstance(binding.get("schema"),str) and binding["schema"]):
                rows.append((step["id"],attempt["number"],binding))
    return rows


def _object_location(object_id, stores):
    for store in stores:
        base=Path(store).resolve()
        path=local_path(base,f"objects/{object_id[:2]}/{object_id}")
        if path.is_file():
            return path
    raise FileNotFoundError(f"the recorded object {object_id} was not found in the available stores")


def _stores(task, root, receipt, store):
    result=[]
    if store:
        result.append(Path(store))
    if task.get("store"):
        p=Path(task["store"])
        if p.is_absolute():
            result.append(p)
        else:
            base=Path(task.get("workspace") or receipt.parent)
            result.append((base if base.is_absolute() else receipt.parent/base)/p)
    # Relocated ordinary task roots keep the store next to their tasks/ directory.
    result.extend(parent/"store" for parent in receipt.parents if parent.is_relative_to(root))
    return result


def _read(path, ceiling):
    with path.open("rb") as f:
        raw=f.read(min(ceiling,path.stat().st_size)+1)
    if len(raw)>ceiling:
        raise ValueError("file exceeds the selected read budget")
    return raw


def _limit(options,name,default):
    v=options.get(name,default)
    if type(v) is not int or v<0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return v


def _members(doc):
    stack=[("",doc)]
    while stack:
        pointer,value=stack.pop()
        if isinstance(value,dict):
            if isinstance(value.get("schema"),str) and value["schema"]:
                yield pointer,value["schema"]
            fields=value.items()
        elif isinstance(value,list):
            fields=enumerate(value)
        else:
            continue
        for key,child in fields:
            if isinstance(child,(dict,list)):
                token=str(key).replace("~","~0").replace("/","~1")
                stack.append((pointer+"/"+token,child))


def catalog(options):
    root=work_root(options.get("work"))
    known_stores={Path(options["store"]).resolve()} if options.get("store") else set()
    name=options["collection"]
    collection=local_path(root,name)
    if not collection.exists():
        raise ValueError(f"research collection does not exist: {collection}")
    ceiling=_limit(options,"max_file_bytes",16<<20)
    byte_limit=_limit(options,"max_bytes",128<<20)
    entry_limit=_limit(options,"max_entries",20000)
    query={k:options[k] for k in ("file","task","step","schema","object","attempt","kind","pointer","key","unit","line") if k in options}
    if "object" in query:
        query["object"]=digest(query["object"])
    start=local_path(collection,query["file"]) if "file" in query else collection
    if "file" in query:
        query["file"]=start.relative_to(collection).as_posix()
    if not start.exists():
        raise ValueError(f"selected research file is absent: {start}")
    stack=[start]
    out=[]
    skipped=[]
    unavailable=[]
    visited=read_bytes=untyped=omitted=0
    def accept(ref):
        if all(ref.get(k)==v for k,v in query.items()):
            out.append(ref)
    def members(value, ref):
        for pointer,schema in _members(value):
            if pointer or schema!=ref["schema"]:
                accept(dict(ref,pointer=pointer,carrier_schema=ref["schema"],schema=schema))
    while stack and visited<entry_limit:
        path=stack.pop()
        visited+=1
        rel=path.relative_to(collection).as_posix()
        try:
            if _linked(path):
                skipped.append({"file":rel,"reason":"link"}); continue
            if path.is_dir():
                if _object_shards(path,known_stores):
                    continue
                room=entry_limit-visited-len(stack)
                with os.scandir(path) as children:
                    picked=list(islice(children,max(room,0)+1))
                if len(picked)>room:
                    picked.pop()
                    omitted+=1
                stack.extend(sorted((Path(entry.path) for entry in picked),reverse=True))
                continue
            frames=options.get("frames") and path.suffix.lower() in (".ndjson",".jsonl")
            if (not frames and path.suffix.lower()!=".json") or not path.is_file():
                continue
            size=path.stat().st_size
            if size>ceiling or size>byte_limit-read_bytes:
                skipped.append({"file":rel,"reason":"read budget","bytes":size}); continue
            raw=_read(path,min(ceiling,byte_limit-read_bytes))
            read_bytes+=len(raw)
            base={"collection":name,"file":rel}
            if frames:
                from . import archive_frames
                for ref in archive_frames.products(path,base,raw,query):
                    accept(ref)
                continue
            doc=json.loads(raw)
            if isinstance(doc,dict) and doc.get("schema")==TASK_SCHEMA:
                if doc.get("store") and isinstance(doc["store"],str) and Path(doc["store"]).is_absolute():
                    known_stores.add(Path(doc["store"]))
                for step,number,binding in _task_bindings(doc):
                    ref=dict(base,kind="task",task=doc["id"],step=step,attempt=number,
                             schema=binding["schema"],object=digest(binding["object"]))
                    if not all(ref.get(k)==v for k,v in query.items() if k not in ("schema","pointer")):
                        continue
                    inspect=options.get("members") or options.get("verify") and query.get("schema",ref["schema"])==ref["schema"]
                    if inspect:
                        try:
                            obj=_object_location(ref["object"],_stores(doc,root,path,options.get("store")))
                            payload=_read(obj,min(ceiling,byte_limit-read_bytes))
                            read_bytes+=len(payload)
                            if sha256(payload).hexdigest()!=ref["object"]:
                                raise ValueError("object digest mismatch")
                            value=json.loads(payload)
                        except (OSError,ValueError) as exc:
                            unavailable.append({"file":rel,"step":step,"object":ref["object"],"reason":str(exc)})
                            continue
                        if options.get("members"):
                            members(value,ref)
                    accept(ref)
            else:
                schema=doc.get("schema") if isinstance(doc,dict) else None
                if not isinstance(schema,str) or not schema:
                    schema="application/json"
                    untyped+=1
                ref=dict(base,kind="document",schema=schema,object=sha256(raw).hexdigest())
                accept(ref)
                if options.get("members"):
                    members(doc,ref)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            skipped.append({"file":rel,"reason":str(exc)})
    return {"schema":CATALOG_SCHEMA,"collection":name,"products":out,
            "entries_visited":visited,"metadata_bytes_read":read_bytes,"untyped_json_files":untyped,
            "complete":not (stack or omitted or skipped or unavailable),
            "enumeration_complete":not (stack or omitted or skipped or (options.get("members") and unavailable)),
            "verification":"hash_checked" if options.get("verify") or options.get("members") else "task_bindings_from_receipts",
            "entries_pending_lower_bound":len(stack)+omitted,"skipped":skipped,"unavailable":unavailable}


def read_value(work, ref, *, store=None, max_bytes=None):
    root=work_root(work)
    collection=local_path(root,ref["collection"])
    file=local_path(collection,ref["file"])
    expected=digest(ref["object"])
    ceiling=_limit({"bytes":max_bytes},"bytes",0) if max_bytes is not None else file.stat().st_size
    raw=_read(file,ceiling)
    if ref["kind"]=="frame":
        from . import archive_frames
        return archive_frames.read(raw,ref)
    doc=json.loads(raw)
    carrier_schema=ref.get("carrier_schema",ref["schema"])
    if ref["kind"]=="document":
        declared=doc.get("schema") if isinstance(doc,dict) else None
        if sha256(raw).hexdigest()!=expected or (declared if isinstance(declared,str) and declared else "application/json")!=carrier_schema:
            raise ValueError("archived document identity or type changed")
    else:
        if ref["kind"]!="task" or doc.get("schema")!=TASK_SCHEMA or doc.get("id")!=ref["task"]:
            raise ValueError("archived task identity changed")
        matches=[b for step,n,b in _task_bindings(doc) if
                 (step,n,b["schema"],digest(b["object"]))==(ref["step"],ref["attempt"],carrier_schema,expected)]
        if len(matches)!=1:
            raise ValueError("no unique successful attempt matches the requested artifact")
        obj=_object_location(expected,_stores(doc,root,file,store))
        raw=_read(obj,max_bytes if max_bytes is not None else obj.stat().st_size)
        if sha256(raw).hexdigest()!=expected:
            raise ValueError("archived object differs from its recorded SHA-256")
        doc=json.loads(raw)
    if "carrier_schema" in ref or "pointer" in ref:
        from .json_pointer import get,parts
        doc=get(doc,parts(ref["pointer"]))
        if not isinstance(doc,dict) or doc.get("schema")!=ref["schema"]:
            raise ValueError("archived member no longer carries the requested schema")
    return doc
