"""Freeze and replay the finite coordinate family and three pretrained attention layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from examples.state_materials import MODELS


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block(module, indices):
    return dict(module=module, indices=indices)


def bindings(key):
    if key == "source":
        name, sub = "transformer.h.0.attn.attention.", [0, 2]
        return dict(q=[block(name+"q_proj", sub)], k=block(name+"k_proj", sub),
                    v=block(name+"v_proj", sub), o=[block(name+"out_proj", sub)]), sub
    if key == "pythia":
        name, sub = "gpt_neox.layers.0.attention.", [0, 4]
        qkv = name+"query_key_value"
        return dict(q=[block(qkv, sub)], k=block(qkv, [32+i for i in sub]),
                    v=block(qkv, [64+i for i in sub]), o=[block(name+"dense", sub)]), sub
    name, sub = "model.layers.0.self_attn.", [0, 32]
    indices = [[64*h+i for i in sub] for h in range(3)]
    return dict(q=[block(name+"q_proj", group) for group in indices], k=block(name+"k_proj", sub),
                v=block(name+"v_proj", sub), o=[block(name+"o_proj", group) for group in indices]), sub


def prepare(source, destination):
    lock = json.loads((source/"controller-lock.json").read_bytes())["direction_and_input"]
    eye, turn = [[1, 0], [0, 1]], [[0, -1], [1, 0]]
    shapes = {"dot": {"identity": eye}, "rotary": {"identity": eye, "relative_quarter": turn},
              "anisotropic": {"identity": eye, "relative_quarter": turn, "unequal_scale": [[1, 0], [0, 2]]}}
    spec = dict(exact={key: dict(forms=value, entries=[-2,-1,0,1,2], observed_forms=["identity"], budget=625)
                       for key, value in shapes.items()}, checkpoints={})
    for key, (model, revision) in MODELS.items():
        bind, sub = bindings(key)
        transforms = dict(joint_quarter_turn=dict(qk=turn, ov=turn), qk_reflection=dict(qk=[[-1,0],[0,1]], ov=eye))
        if key == "smol":
            transforms["one_query_partner"] = dict(qk=turn, ov=eye, query_partners=[0])
        docs = []
        all_docs = source / "tokens" / key / "documents.jsonl"
        if checksum(all_docs) != lock[key]["input_sha256"]:
            raise ValueError("changed tokenized source panel")
        trusted = {d["document"]:d["tokens"] for d in map(json.loads, all_docs.read_bytes().splitlines())}
        for kind in ("story", "manual", "code", "poetry"):
            rows = (source/"tokens"/key/(kind+".jsonl")).read_bytes().splitlines()
            row = min(map(json.loads, rows), key=lambda r:r["document"])
            if row["tokens"] != trusted[row["document"]]:
                raise ValueError("mismatch with bound document")
            docs.append(dict(id=row["document"], material=kind, tokens=row["tokens"][:24], cache_split=20))
        req = dict(expected_parent=lock[key]["model_sha256"], bindings=bind,
                   edit=dict(role="v", coordinate=0, input_column=0, delta=.5), documents=docs, transforms=transforms,
                   cache=dict(layer=0, kv_head=0, head_axis=1, coordinate_axis=-1, key_indices=sub, value_indices=sub),
                   fingerprint_chunk_bytes=1048576)
        spec["checkpoints"][key] = dict(model=model, revision=revision, request=req,
                                        precision=["native"] if key=="source" else ["native","float32"])
    groups = [[d["id"] for d in row["request"]["documents"]] for row in spec["checkpoints"].values()]
    if not all(group == groups[0] for group in groups):
        raise ValueError("expected exactly the same source text IDs for each tokenizer")
    write(destination, spec)


def invoke(binary, directory, label, request):
    file = directory / (label+"-request.json")
    write(file, dict(op="attention_coordinates", **request))
    with (directory/(label+".stderr")).open("wb") as error:
        batch = subprocess.run([str(binary), "worker", "--device", "cpu", "--request-file", str(file)],
                               stdout=subprocess.PIPE, stderr=error)
    data = batch.stdout
    if batch.returncode:
        (directory/(label+"-failure.ndjson")).write_bytes(data)
        raise RuntimeError(data.decode("utf8", errors="replace"))
    result = json.loads(data.splitlines()[-1])["done"]["output"]["value"]
    write(directory/(label+".json"), result)
    return result


def run(protocol, models, binary, directory):
    directory.mkdir(parents=True, exist_ok=True)
    spec = json.loads(protocol.read_bytes())
    report = dict(protocol_sha256=checksum(protocol), exact={}, checkpoints={})
    for key, request in spec["exact"].items():
        report["exact"][key] = invoke(binary, directory, "exact-"+key, request)
    for key, test in spec["checkpoints"].items():
        entry = report["checkpoints"][key] = {}
        for precision in test["precision"]:
            req = dict(test["request"], model=str(models/test["model"]/test["revision"]), calculation_dtype=precision)
            label = key+"-"+precision
            result = invoke(binary, directory, label, req)
            entry[precision] = dict(parent_sha256=result["parent_sha256"], restored_parent=result["restored_parent"],
                                    forwards=result["forwards"], report_sha256=checksum(directory/(label+".json")),
                                    documents=[{k:d[k] for k in ("id","tokens_sha256","material","tokens","cache_split")}
                                               for d in result["documents"]], transforms={})
            for transform in req["transforms"]:
                arms = [d["transforms"][transform] for d in result["documents"]]
                summary = {}
                for arm in ("parent", "original_edit", "old_edit_address", "moved_edit", "unpaired"):
                    summary[arm] = max(x[arm]["max_abs_logit_delta"] for x in arms)
                for arm in ("fresh_vs_parent", "moved_vs_fresh", "stale_vs_fresh"):
                    summary["cache_"+arm] = max(x["cache"][arm]["max_abs_logit_delta"] for x in arms)
                summary["cache_representation_error"] = max(max(x["cache"]["per_cache_max_abs_error"].values()) for x in arms)
                summary["mean_parent_kl_nats"] = sum(x["parent"]["mean_kl_nats"] for x in arms)/len(arms)
                entry[precision]["transforms"][transform] = summary
            write(directory/"report.json", report)
            first = next(iter(entry[precision]["transforms"].values()))
            print(label, json.dumps(first), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("source", type=Path)
    p.add_argument("protocol", type=Path)
    p = sub.add_parser("run")
    p.add_argument("protocol", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.protocol)
    else:
        run(args.protocol, args.models.resolve(), args.binary.resolve(), args.directory.resolve())

