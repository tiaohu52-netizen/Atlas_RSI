"""Compile a demand query over forward views and installed typed operations to ordinary Atlas steps."""
from collections import Counter,defaultdict
from hashlib import sha256
import json

from atlas_runtime.contract.generated import schema_id
from .derivation_search import Producer,order,search

PLAN_SCHEMA = schema_id("derivation_plan")
RESULT_SCHEMA = schema_id("derived_results")


def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def _name(x):
    if not isinstance(x,str) or not x.strip():
        raise ValueError("use nonempty names for products, sources and types")
    return x


def _held(item):
    kind=item.get("kind")
    if kind=="artifact":
        object_id=_name(item["object"])
        raw=object_id.removeprefix("sha256:")
        if len(raw)!=64 or any(c not in "0123456789abcdef" for c in raw):
            raise ValueError("an artifact input needs its full lowercase SHA-256 digest")
        return {"kind":kind,"object":object_id,"schema":_name(item["schema"])}
    if kind=="extract":
        pointer=item["pointer"]
        if not isinstance(pointer,str) or pointer and not pointer.startswith("/"):
            raise ValueError("use a JSON Pointer to select the saved value")
        return {"kind":kind,"source":_held(item["source"]),"pointer":pointer,"schema":_name(item["schema"])}
    if kind not in (None,"inline"):
        raise ValueError("use a typed inline value or a content-addressed artifact/extraction")
    value=item["value"] if kind=="inline" else item
    return {"kind":"inline","value":{"schema":_name(value["schema"]),"value":value["value"]}}


def _address(binding):
    if binding["kind"]=="inline":
        return {"kind":"inline","schema":binding["value"]["schema"],"digest":sha256(canonical(binding["value"]).encode()).hexdigest()}
    if binding["kind"]=="extract":
        return {**binding,"source":_address(binding["source"])}
    return binding


def catalog_operations(native,eligible,worker_index):
    result={}
    for op in native:
        name="operation:"+op["id"]
        result[name]=dict(kind="invoke",operation=op["id"],ports={p["name"]:p for p in op["inputs"]},
            schema=op["output"]["schema"],version=op["version"],automatic=op["id"] in eligible
            and op["read_only"] and op["deterministic"] and op["availability"]=="ready",fixed={},required=[],
            constraints=op.get("constraints",[]))
    for row in worker_index:
        spec=row["extensions"]["worker"]
        name=("worker_mode:"+spec["operation"]+"/"+spec["mode"]) if "mode" in spec else "worker:"+spec["operation"]
        ports=spec.get("ports") or {}
        schema=ports.get("output")
        result[name]=dict(kind="worker",operation=spec["operation"],ports=ports.get("inputs",{}),
            schema=schema,version=None,automatic=(row["status"]=="ready" or
            row["status"]=="declared" and spec.get("installed_contract") is True) and spec.get("effect") in ("read","pure")
            and bool(schema),fixed=spec.get("request",{}),required=spec.get("required"),constraints=[],
            goals=spec.get("goals",[]),context=spec.get("context",{}),context_optional=spec.get("context_optional",{}),
            subject=spec.get("subject"),source_calls=spec.get("source_calls",0),evidence_check=spec.get("evidence_check"))
    return result


def compile_program(envelope,operations):
    study=envelope["derive"]
    targets=study["targets"]
    if not isinstance(targets,list) or not targets or len(set(targets))!=len(targets):
        raise ValueError("supply distinct wanted products")
    for t in targets:
        _name(t)
    types={}
    def declare(fact,schema):
        _name(fact);_name(schema)
        if types.setdefault(fact,schema)!=schema:
            raise ValueError(f"conflicting schemas for {fact!r}")
    held={}
    for fact,item in study.get("inputs",{}).items():
        binding=_held(item)
        schema=(binding["value"] if binding["kind"]=="inline" else binding)["schema"]
        declare(fact,schema)
        held[fact]=binding
    from .archive_derivation import archive_recipes
    recipes,archive_report=archive_recipes(study,declare)
    archived={r.product for r in recipes}
    sources=study.get("sources",{})
    prices={}
    view_sources=defaultdict(set)
    for src,run in sources.items():
        _name(src)
        if "consumers" in run["request"] or run["request"].get("op","forward_observe")!="forward_observe":
            raise ValueError("declare forward consumers as source views so unused observations can be pruned")
        for alias,view in run["views"].items():
            fact=view.get("product",view["schema"])
            if fact in archived:
                raise ValueError(f"archive and live source both supply {fact}; name their distinct research contexts")
            declare(fact,view["schema"])
            view_sources[fact].add(src)
            consumer=view["consumer"]
            if not isinstance(consumer,dict):
                raise ValueError("a forward view requires a consumer object")
            inferred=("/projection" if consumer.get("project") else
                      "/"+consumer["retain"] if consumer.get("retain") in ("values","bytes") else None)
            pointer=view.get("pointer",inferred)
            if not isinstance(consumer,dict) or not isinstance(pointer,str) or (pointer and not pointer.startswith("/")):
                raise ValueError("a view must declare its observation and value pointer")
            size=view.get("retained_bytes")
            if size is not None and (type(size) is not int or size<0):
                raise ValueError("view bytes must be nonnegative integers or unspecified")
            # Installed projectors may observe the submitted option order.
            vk=json.dumps(consumer,ensure_ascii=False,separators=(",",":"),allow_nan=False)
            if prices.setdefault((src,vk),size)!=size:
                raise ValueError("the same retained view has inconsistent byte estimates")
            recipes.append(Producer(f"view:{src}/{alias}",fact,view["schema"],kind="view",source=src,
                                    consumer=consumer,pointer=pointer,retained_bytes=size,view_key=vk))
    for fact,origins in view_sources.items():
        if len(origins)>1 and set(study.get("interchangeable_sources",{}).get(fact,[]))!=origins:
            raise ValueError(f"multiple forward contexts supply {fact}; name distinct products or declare interchangeable_sources")
    allowed=study.get("allow")
    if allowed is not None and (not isinstance(allowed,list) or set(allowed)-operations.keys()):
        raise ValueError("allow must name installed operation or worker addresses")
    exclude=set(study.get("omit",[]))
    explicit=study.get("methods",{})
    port_limit=study.get("max_port_sets",study.get("max_states",4096))
    if type(port_limit) is not int or port_limit<1:
        raise ValueError("max_port_sets must be positive")
    truncated_ports=set()
    def add_method(name,address,settings):
        if address not in operations:
            raise ValueError(f"unknown installed operation {address!r}")
        op=operations[address]
        if not op["automatic"] or address in exclude:
            if settings is not None:
                raise ValueError(f"{address} has no eligible typed automatic contract; use its explicit CLI entry")
            return
        config=settings or {}
        if any(field in op["fixed"] and value!=op["fixed"][field] for field,value in config.get("request",{}).items()):
            raise ValueError(f"configured request contradicts the declared mode of {address}")
        fixed={**op["fixed"],**config.get("request",{})}
        if op["kind"]=="invoke" and fixed:
            raise ValueError("use typed input bindings for a native component")
        if "op" in fixed and fixed["op"]!=op["operation"]:
            raise ValueError("a configured method cannot change its operation identity")
        mapping=config.get("inputs",{})
        if set(mapping)-op["ports"].keys() or set(fixed)&set(mapping):
            raise ValueError(f"invalid or duplicated input binding for {name}")
        inputs={}
        for port,info in op["ports"].items():
            if port not in fixed and (info.get("required",True) or port in mapping):
                product=mapping.get(port,info["schema"])
                declare(product,info["schema"])
                inputs[port]=product
        if op["required"] is None or set(op["required"])-set(fixed)-set(inputs):
            if settings is not None:
                raise ValueError(f"{address} lacks required configuration fields")
            return
        fact=config.get("product",op["schema"])
        declare(fact,op["schema"])
        choices={frozenset(inputs)}
        for clause in op["constraints"]:
            if clause["kind"]!="at_least_one":
                if settings is not None:
                    raise ValueError(f"unsupported port constraint on {address}")
                return
            ports=set(clause["ports"])
            next_sets=set()
            for prior in sorted(choices,key=lambda p:(len(p),sorted(p))):
                candidates=([prior] if ports.intersection(prior|fixed.keys()) else
                            (prior|{port} for port in sorted(ports)))
                for expanded in candidates:
                    if len(next_sets)>=port_limit and expanded not in next_sets:
                        truncated_ports.add(address)
                        break
                    next_sets.add(expanded)
                if address in truncated_ports and len(next_sets)>=port_limit:
                    break
            choices=next_sets
        for ports in sorted((s for s in choices if not any(t<s for t in choices)),key=lambda p:sorted(p)):
            required=dict(inputs)
            for port in sorted(ports-inputs.keys()):
                schema=op["ports"][port]["schema"]
                declare(schema,schema)
                required[port]=schema
            multiplicity=Counter(op["ports"][port]["schema"] for port in required)
            ambiguous=[port for port in required if multiplicity[op["ports"][port]["schema"]]>1 and port not in mapping]
            if ambiguous:
                if settings is not None:
                    raise ValueError(f"{address} needs explicit named bindings for same-type ports {ambiguous}")
                continue
            label=name if len(choices)==1 else name+"("+",".join(sorted(ports))+")"
            recipes.append(Producer(label,fact,op["schema"],required,op["kind"],op["operation"],
                                    fixed,config.get("options",{}),version=op["version"],source_calls=op.get("source_calls",0)))
    if study.get("discover",True):
        for address in sorted(operations):
            if allowed is None or address in allowed:
                add_method(address,address,None)
    for name,config in explicit.items():
        if allowed is not None and config["operation"] not in allowed:
            raise ValueError("configured method is outside the requested allow list")
        add_method("method:"+_name(name),config["operation"],config)
    for name,spec in study.get("assemblies",{}).items():
        fact=spec.get("product",spec["schema"])
        declare(fact,spec["schema"])
        fields={}
        imports={}
        variables={}
        for path,bound in spec["fields"].items():
            need=bound["product"]
            declare(need,bound["schema"])
            variable=variables.setdefault(need,"a"+str(len(variables)))
            imports[variable]=need
            fields[path]={"input":variable,"pointer":bound.get("pointer","")}
        req=dict(schema=spec["schema"],template=spec["template"],fields=fields)
        recipes.append(Producer("assemble:"+_name(name),fact,spec["schema"],imports,
                                operation="assemble_value",request=req))
    found,report=search(recipes,held,targets,study.get("max_states",4096),
                        study.get("minimize",["source_calls","retained_bytes","steps"]),study.get("limits",{}))
    if archive_report["scans"]:
        report["archives"]=archive_report
    if truncated_ports:
        report.update(optimal_for_declared_order=False,truncated_port_alternatives=sorted(truncated_ports))
        if report["missing_targets"]:
            report["status"]="search_budget"
    chosen=order(found or {},held)
    bindings=dict(held)
    depths={k:0 for k in held}
    steps=[]
    graph=[]
    views=defaultdict(list)
    for p in chosen:
        if p.kind=="view":
            views[p.source].append(p)
    for src,plans in sorted(views.items()):
        sid="observe-"+str(len(steps)+1)
        by_view={}
        consumers={}
        for p in plans:
            key=by_view.setdefault(p.view_key,"v"+str(len(by_view)))
            consumers[key]=p.consumer
            bindings[p.product]={"kind":"step","step":sid,"pointer":"/consumers/"+key+p.pointer,"schema":p.schema}
            depths[p.product]=1
            graph.append(dict(product=p.product,producer=p.name,step=sid,dependencies=[],depth=1))
        req=dict(sources[src]["request"],op="forward_observe",consumers=consumers)
        if not isinstance(req.get("model"),str) or not req["model"].strip():
            raise ValueError(f"forward source {src!r} needs its model spec")
        # Allocate separately to native tensor retention and projected products. A
        # compound consumer has one quoted price, so its split must be explicit.
        unique={p.view_key:p for p in plans}
        for field,setting in (("retain","max_retained_bytes"),("project","max_projection_bytes")):
            priced=[p for p in unique.values() if p.consumer.get(field)]
            if priced and all(p.retained_bytes is not None for p in priced):
                if any(p.consumer.get("retain") and p.consumer.get("project") for p in priced):
                    if "retained_bytes" in study.get("limits",{}):
                        raise ValueError("a byte-constrained source must price retention and projection as distinct views")
                    continue
                if setting not in req or "retained_bytes" in study.get("limits",{}):
                    quote=sum(p.retained_bytes for p in priced)
                    req[setting]=min(quote,req.get(setting,quote))
        from .forward_observe import _frame,_normalize_consumers
        _frame(req)
        _normalize_consumers(req)
        steps.append(dict(id=sid,kind="worker",options=sources[src].get("options",{}),request=req,
                          output_schema="application/json"))
    for p in chosen:
        if p.kind=="view":
            continue
        sid="derive-"+str(len(steps)+1)
        inputs={port:bindings[name] for port,name in p.inputs.items()}
        if p.kind=="invoke":
            step=dict(id=sid,kind="invoke",invocation=dict(operation=p.operation,inputs=inputs))
        else:
            step=dict(id=sid,kind="worker",request=dict(p.request,op=p.operation),bindings=inputs,
                      output_schema=p.schema,options=p.options)
        steps.append(step)
        depths[p.product]=1+max((depths[name] for name in p.inputs.values()),default=0)
        bindings[p.product]={"kind":"step","step":sid,"pointer":"","schema":p.schema}
        graph.append(dict(product=p.product,producer=p.name,version=p.version,step=sid,
                          dependencies=list(p.inputs.values()),depth=depths[p.product],
                          **({"archive_ref":p.request["ref"]} if p.operation=="archive_read" else {})))
    used={k:bindings[k] for k in targets if k in bindings}
    report.update(graph=graph,targets={name:_address(ref) for name,ref in used.items()},declared_producers=len(recipes),
                  unresolved=[t for t in targets if t not in used])
    # Return only requested values. The ordinary task retains each producer's original receipts and object identity.
    exports={f"answer{i}":k for i,k in enumerate(used)}
    report["required_task_steps"]=len(steps)+1
    report["can_finish_in_initial_budget"]=envelope.get("budget",len(steps)+1)>=len(steps)+1
    collect=dict(op="derive_results",plan=report,exports=exports)
    steps.append(dict(id="results",kind="worker",request=collect,bindings={f:used[k] for f,k in exports.items()},
                      output_schema=RESULT_SCHEMA))
    program={k:envelope[k] for k in ("id","goal","budget","workspace","store") if k in envelope}
    program.setdefault("budget",len(steps))
    program["steps"]=steps
    return {"schema":PLAN_SCHEMA,"plan":report,"program":program,
            "program_sha256":sha256(canonical(program).encode()).hexdigest()}
