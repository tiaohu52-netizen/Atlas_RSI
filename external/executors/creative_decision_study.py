"""Paired Chinese editorial decisions, direct prose and prose after an actual chat.

Run with python -m external.executors.creative_decision_study --help.
The base LM and its tied input embeddings stay frozen. Both training arms start
from the same zero-output readout, see the same positive text and use the same
update schedule. The paired arm also compares replies from the sibling context.
"""
import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


PANEL = Path(__file__).resolve().parents[2] / "fixtures/specimen_lab/creative-decisions-zh.json"
SYSTEM = "你是和作者一起琢磨网文的搭档。用中文回答。"


def turns(case, side, mode, followup, advice=None):
    opening = case["scene"] + "\n" + case["sides"][side]["fact"] + "\n"
    question = case["write"] if mode == "prose" else case["ask"]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": opening + question}]
    if mode == "followup":
        if advice is None:
            raise ValueError("The follow-up requires the preceding assistant turn")
        messages.extend([{"role": "assistant", "content": advice},
                         {"role": "user", "content": followup}])
    return messages


def encoded_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True,
                                         add_generation_prompt=True, return_dict=False)


def edited_token_logp(base_edited, other_log_z, base_target, target_row, delta):
    """Exact full-vocabulary probability after editing only the selected rows."""
    log_z = torch.logaddexp((base_edited + delta).logsumexp(1), other_log_z)
    change = delta.gather(1, target_row.clamp_min(0)[:, None]).flatten()
    return base_target + change * (target_row >= 0) - log_z


class Readout(torch.nn.Module):
    def __init__(self, hidden_size, rows, rank, cap):
        super().__init__()
        self.down = torch.nn.Linear(hidden_size, rank, bias=False)
        self.up = torch.nn.Linear(rank, rows, bias=False)
        torch.nn.init.zeros_(self.up.weight)
        self.cap = cap

    def forward(self, hidden):
        raw = self.up(self.down(hidden.float()))
        return self.cap * torch.tanh(raw / self.cap)


@dataclass
class Choice:
    hidden: torch.Tensor
    base_edited: torch.Tensor
    other_log_z: torch.Tensor
    base_target: torch.Tensor
    target_row: torch.Tensor

    def score(self, readout):
        delta = (readout(self.hidden) if readout is not None
                 else torch.zeros_like(self.base_edited))
        return edited_token_logp(self.base_edited, self.other_log_z, self.base_target,
                                 self.target_row, delta).mean()


@torch.no_grad()
def observe(model, prefix, answer_ids, edited_ids, row_of):
    ids = torch.tensor([prefix + answer_ids[:-1]])
    hidden = model.model(ids, use_cache=False).last_hidden_state[0, len(prefix) - 1:]
    logits = model.get_output_embeddings()(hidden).float()
    targets = torch.tensor(answer_ids)
    selected = logits.index_select(1, edited_ids)
    target_logits = logits.gather(1, targets[:, None]).flatten()
    logits[:, edited_ids] = -torch.inf
    return Choice(hidden.float(), selected, logits.logsumexp(1), target_logits, row_of[targets])


@dataclass
class Group:
    case_id: str
    side: int
    mode: str
    choices: list

    def scores(self, readout):
        return [torch.stack([choice.score(readout) for choice in side])
                for side in self.choices]


def measurements(model, tokenizer, cases, followup, edited_ids, row_of, turn_end, train):
    groups = []
    for case in cases:
        for side in (0, 1):
            for mode in (("chat", "prose", "followup") if train else ("chat", "prose")):
                advice = case["sides"][side]["chat"][0] if mode == "followup" else None
                prefix = encoded_prompt(tokenizer, turns(case, side, mode, followup, advice))
                choices = []
                key = "chat" if mode == "chat" else "prose"
                for variant in case["sides"]:
                    choices.append([observe(model, prefix,
                                            tokenizer.encode(answer, add_special_tokens=False) + [turn_end],
                                            edited_ids, row_of) for answer in variant[key]])
                groups.append(Group(case["id"], side, mode, choices))
        print("measured", case["id"], flush=True)
    return groups


def fit(groups, batches, hidden_size, edited_ids, args, strength):
    torch.manual_seed(args.seed)
    readout = Readout(hidden_size, len(edited_ids), args.rank, args.cap)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=args.lr)
    trace = []
    for step, batch in enumerate(batches, 1):
        losses = []
        for group in groups:
            if group.case_id not in batch:
                continue
            scores = group.scores(readout)
            positive = scores[group.side].mean()
            loss = -positive
            if strength:
                loss = loss + strength * F.softplus(scores[1 - group.side].mean() - positive)
            losses.append(loss)
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == len(batches):
            trace.append({"step": step, "loss": float(loss.detach())})
    return readout.eval(), trace


def pair_passes(margins):
    return len(margins) == 2 and all(margin > 0 for margin in margins)


@torch.no_grad()
def ranking(groups, readout):
    rows = {}
    for group in groups:
        scores = group.scores(readout)
        margin = float(scores[group.side].mean() - scores[1 - group.side].mean())
        rows.setdefault(group.case_id, {}).setdefault(group.mode, []).append({
            "side": group.side, "candidate_mean_token_logp": [s.tolist() for s in scores],
            "margin": margin})
    def success(case, mode):
        return pair_passes([r["margin"] for r in case[mode]])
    summary = {mode: sum(success(case, mode) for case in rows.values())
               for mode in ("chat", "prose")}
    summary["both"] = sum(success(case, "chat") and success(case, "prose") for case in rows.values())
    return {"pairs": len(rows), "passes": summary, "cases": rows}


@torch.no_grad()
def generate(model, tokenizer, histories, ends, budget):
    ids = [encoded_prompt(tokenizer, messages) for messages in histories]
    batch = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    generated = model.generate(**batch, do_sample=False, max_new_tokens=budget, use_cache=True,
                               pad_token_id=tokenizer.pad_token_id, eos_token_id=ends)
    results = []
    for row in generated[:, batch.input_ids.shape[1]:].tolist():
        end = next((i for i, token in enumerate(row) if token in ends), len(row))
        results.append({"text": tokenizer.decode(row[:end], skip_special_tokens=False),
                        "tokens": end, "ended": end < len(row)})
    return results


def conversations(model, tokenizer, cases, followup, edited_ids, readout, ends, budget):
    def apply_edit(_module, inputs, logits):
        return logits.float().index_add(-1, edited_ids, readout(inputs[0]))

    handle = model.get_output_embeddings().register_forward_hook(apply_edit) if readout is not None else None
    try:
        items = [(case, side) for case in cases for side in (0, 1)]
        chat = generate(model, tokenizer, [turns(c, s, "chat", followup) for c, s in items], ends, budget)
        prose = generate(model, tokenizer, [turns(c, s, "prose", followup) for c, s in items], ends, budget)
        replies = [turns(c, s, "followup", followup, a["text"]) for (c, s), a in zip(items, chat)]
        follow = generate(model, tokenizer, replies, ends, budget)
        return [{"id": c["id"], "side": s, "chat": a, "direct_prose": p, "followup_prose": f}
                for (c, s), a, p, f in zip(items, chat, prose, follow)]
    finally:
        if handle is not None:
            handle.remove()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    torch.set_num_threads(args.threads)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    train = [c for c in panel["cases"] if c["split"] == "train"]
    audit = [c for c in panel["cases"] if c["split"] == "audit"]
    if not train or not audit or len({c["id"] for c in train + audit}) != len(panel["cases"]):
        raise ValueError("The panel requires uniquely identified training and audit stories")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 local_files_only=True).eval().requires_grad_(False)
    turn_end = tokenizer.get_vocab().get("<|im_end|>", tokenizer.eos_token_id)
    ends = sorted({turn_end, tokenizer.eos_token_id})
    vocab = {turn_end}
    for case in train:
        for side in case["sides"]:
            for answer in side["chat"] + side["prose"]:
                vocab.update(tokenizer.encode(answer, add_special_tokens=False))
    edited_ids = torch.tensor(sorted(vocab), dtype=torch.long)
    row_of = torch.full((model.config.vocab_size,), -1, dtype=torch.long)
    row_of[edited_ids] = torch.arange(len(edited_ids))
    training = measurements(model, tokenizer, train, panel["followup"], edited_ids, row_of, turn_end, True)
    testing = measurements(model, tokenizer, audit, panel["followup"], edited_ids, row_of, turn_end, False)
    rng = random.Random(args.seed)
    train_ids = [c["id"] for c in train]
    batches = [rng.sample(train_ids, min(2, len(train_ids))) for _ in range(args.steps)]
    args.out.mkdir(parents=True, exist_ok=True)
    profiles = {"parent": (None, [])}
    for label, strength in (("positive_only", 0.), ("paired", args.strength)):
        profiles[label] = fit(training, batches, model.config.hidden_size, edited_ids, args, strength)
    report = {
        "settings": {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()},
        "panel_sha256": file_digest(args.panel), "system_message": SYSTEM,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "model_files_sha256": {p.name: file_digest(p) for p in sorted(args.model.iterdir())
                               if p.suffix == ".safetensors" or p.name in
                               ("tokenizer_config.json", "tokenizer.json", "config.json")},
        "edited_token_rows": len(edited_ids), "train_ids": train_ids,
        "audit_ids": [c["id"] for c in audit], "runs": {},
        "scoring": "Mean full-vocabulary log probability per reply token including turn end. "
                   "Average across listed replies on each side; both sibling margins must be positive. "
                   "Free generation uses greedy decoding over the full vocabulary and the actual chat history."
    }
    for label, (readout, trace) in profiles.items():
        run_report = {"trace": trace, "ranking": ranking(testing, readout)}
        if readout is not None:
            payload = dict(readout.state_dict(), token_ids=edited_ids)
            path = args.out / (label + ".safetensors")
            tmp = path.with_suffix(".tmp")
            save_file(payload, str(tmp), metadata={"cap": str(args.cap), "rank": str(args.rank)})
            tmp.replace(path)
            run_report["adapter_sha256"] = file_digest(path)
        print(label, run_report["ranking"]["passes"], "generating", flush=True)
        run_report["conversations"] = conversations(model, tokenizer, audit, panel["followup"],
                                                    edited_ids, readout, ends, args.max_new)
        report["runs"][label] = run_report
    tmp = args.out / "study.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out / "study.json")
    print(args.out / "study.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--cap", type=float, default=2.5)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--strength", type=float, default=2.)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--max-new", type=int, default=96)
    run(parser.parse_args())
