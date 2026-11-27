"""Offer uniquely scoped, pinned archive products as zero-model-call producers."""
from collections import defaultdict
from pathlib import Path
from .derivation_search import Producer
from .research_archive import catalog, work_root


def archive_recipes(study, declare):
    candidates=defaultdict(dict)
    scans=[]
    incomplete=[]
    allowed={"work","collection","file","task","step","schema","object","attempt","kind","pointer","product",
             "members","frames","key","unit","line","store","max_bytes","max_entries","max_file_bytes"}
    for query in study.get("archives",[]):
        if not isinstance(query,dict) or "collection" not in query or set(query)-allowed:
            raise ValueError("supply a collection and supported research archive selectors")
        options=dict(query,work=str(work_root(query.get("work"))),verify=True)
        if options.get("store"):
            options["store"]=str(Path(options["store"]).expanduser().resolve())
        scan=catalog(options)
        products=scan.pop("products")
        scans.append({"query":query,"matches":len(products),**scan})
        # With an incomplete enumeration, a unique-looking hit may hide a second identity.
        # Pin an object if a deliberately bounded search should accept that specific value.
        if not scan["enumeration_complete"] and not query.get("object"):
            incomplete.append(query)
            continue
        for ref in products:
            if ref["schema"]=="application/json" and not query.get("product"):
                continue
            name=query.get("product",ref["schema"])
            key=ref["schema"],ref["object"],ref.get("line"),ref.get("pointer","")
            candidates[name].setdefault(key,{"ref":ref,"work":options["work"],
                                    "max_bytes":options.get("max_file_bytes",16<<20),
                                    **({"store":options["store"]} if options.get("store") else {})})
    recipes=[]
    ambiguous={}
    withheld=[]
    for name,items in candidates.items():
        if any(q.get("product",q.get("schema",name))==name for q in incomplete):
            withheld.append(name)
            continue
        if len(items)!=1:
            ambiguous[name]=[v["ref"] for v in items.values()]
            continue
        request=next(iter(items.values()))
        ref=request["ref"]
        declare(name,ref["schema"])
        recipes.append(Producer("archive:"+name,name,ref["schema"],operation="archive_read",request=request))
    return recipes,{"scans":scans,"ambiguous":ambiguous,"withheld_for_incomplete_scans":withheld}
