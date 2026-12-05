"""Specimen: move a toy author's creative *decisions* into a small decoder.

The ground truth is a parametric chapter generator. `book` and `generic`
authors share the name/content/filler machinery and differ only in three
levels of authorial signature:

  L0 beat insertion -- optional beats the outline never prescribed
  L1 scene mix      -- narration/dialogue/inner/description choice per beat
  L2 sentence slots -- subject form, connective, modifier, length, particle,
                       ending, reporting-clause placement

A dense_toy decoder is pretrained on `generic` outline->text pairs (the
default "AI voice"), then each training arm adapts it on `book` data. Arms are
measured on the same fresh outlines with previously unseen names: generated
text is parsed back into sentence records and compared with the true
conditional distributions, and an exact enumeration reports the mass on the
author-acceptable sentence set versus the modal sentence (the specimen analog
of the trajectory-set collapse measured on the six-step bigram).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import random
import time

import torch
import torch.nn.functional as F

from atlas_runtime.synth import dense_toy
from .specimen_trajectory import digest


# ---------------------------------------------------------------- vocabulary

def build_vocab():
    names = ["BOS", "EOS", "O2T", "SEP2", "NAMES"]
    names += ["BEAT_meet", "BEAT_talk", "BEAT_act", "BEAT_fight", "BEAT_sense",
              "BEAT_inner", "BEAT_reveal", "BEAT_leave", "BEAT_delay", "BEAT_close"]
    names += ["SC_narr", "SC_dial", "SC_inner", "SC_desc"]
    names += ["PRO_subj", "SUBJ_name", "SUBJ_none"]
    names += ["CN_none", "CN_then", "CN_however", "CN_sudden"]
    names += ["MOD_none", "M0", "M1", "M2", "M3"]
    names += ["P_none", "P_rt", "P_q", "P_ex"]
    names += ["E_stop", "E_cont", "E_dots", "E_bang"]
    names += ["Q_open", "Q_close", "SAY"]
    names += [f"NAME_{i}" for i in range(8)]
    names += [f"C_{i:02d}" for i in range(20)]
    names += [f"F_{i}" for i in range(8)]
    names += [f"INS_{b}" for b in ("meet", "talk", "act", "fight", "sense",
                                   "inner", "reveal", "leave", "delay", "close")]
    names += ["PAD", "PAD2"]
    return {name: i for i, name in enumerate(names)}


T = build_vocab()
VOCAB = len(T)
BEATS = ["meet", "talk", "act", "fight", "sense", "inner", "reveal", "leave", "delay", "close"]
B = {beat: T[f"BEAT_{beat}"] for beat in BEATS}
SCENES = ("narr", "dial", "inner", "desc")
SC = {s: T[f"SC_{s}"] for s in SCENES}
SUBJ = [T["PRO_subj"], T["SUBJ_name"], T["SUBJ_none"]]        # pro / named / dropped
CN = [T["CN_none"], T["CN_then"], T["CN_however"], T["CN_sudden"]]
MOD = [T["MOD_none"], T["M0"], T["M1"], T["M2"], T["M3"]]
PART = [T["P_none"], T["P_rt"], T["P_q"], T["P_ex"]]
END = [T["E_stop"], T["E_cont"], T["E_dots"], T["E_bang"]]
SAY = ("before", "after", "none")
LENGTHS = (2, 3, 4, 5)
NAMES_ALL = [T[f"NAME_{i}"] for i in range(8)]
BEAT_CONTENT = {beat: [T[f"C_{2 * i:02d}"], T[f"C_{2 * i + 1:02d}"]] for i, beat in enumerate(BEATS)}
CONTENT_OF = {tok: beat for beat, toks in BEAT_CONTENT.items() for tok in toks}
INS_TOK = {beat: T[f"INS_{beat}"] for beat in BEATS}
INS_SET = set(INS_TOK.values())
INS_BEAT = {tok: beat for beat, tok in INS_TOK.items()}
FILLERS = [T[f"F_{i}"] for i in range(8)]
CONTENT_SET = set(CONTENT_OF) | set(FILLERS)
SC_SET, SUBJ_SET = set(SC.values()), set(SUBJ)
CN_SET, MOD_SET = set(CN), set(MOD)
P_SET, END_SET = set(PART), set(END)
NAME_SET = set(NAMES_ALL)


def choose(rng, weights):
    total = sum(weights)
    x = rng.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if x <= acc:
            return i
    return len(weights) - 1


# ------------------------------------------------------------- the authors

class Author:
    """A complete toy creative model: structure, scene mix, and surface voice.

    `insert_before`/`insert_after` map a prescribed anchor beat to
    (candidate optional beat, probability): the L0 creative decisions an
    outline never states. `scenes` gives each beat's domain mixture (L1) and
    `slots` the per-domain conditional choice distributions (L2). Names and
    content/filler machinery are shared across authors: they are the
    *content*, not the signature.
    """

    def __init__(self, name, insert_before, insert_after, scenes, sent_count, slots):
        self.name = name
        self.insert_before, self.insert_after = insert_before, insert_after
        self.scenes, self.sent_count, self.slots = scenes, sent_count, slots

    def sentence(self, rng, scene, beat, names):
        p = self.slots[scene]
        subj, cn, mod = choose(rng, p["subj"]), choose(rng, p["cn"]), choose(rng, p["mod"])
        k = LENGTHS[choose(rng, p["len"])]
        part, end = choose(rng, p["part"]), choose(rng, p["end"])
        say = choose(rng, p["say"]) if scene == "dial" else None
        toks, roles = [SC[scene]], ["scene"]
        if scene == "dial":
            if say == 0:
                toks.append(T["SAY"]); roles.append("say")
            toks.append(T["Q_open"]); roles.append("quote")
        toks.append(SUBJ[subj]); roles.append("subj")
        name_tok = None
        if subj == 1:
            name_tok = rng.choice(names)
            toks.append(name_tok); roles.append("name")
        toks += [CN[cn], MOD[mod]]; roles += ["cn", "mod"]
        content = [rng.choice(BEAT_CONTENT[beat])]
        toks.append(content[0]); roles.append("content_beat")
        content += [rng.choice(FILLERS) for _ in range(k - 1)]
        toks += content[1:]; roles += ["content"] * (k - 1)
        toks += [PART[part], END[end]]; roles += ["part", "end"]
        if scene == "dial":
            toks.append(T["Q_close"]); roles.append("quote")
            if say == 1:
                toks.append(T["SAY"]); roles.append("say")
        rec = {"scene": scene, "beat": beat, "subj": subj, "cn": cn, "mod": mod,
               "len": k, "part": part, "end": end, "say": say,
               "name_tok": name_tok, "content": content}
        return toks, roles, rec

    def realized_beats(self, rng, outline):
        out = []
        for beat in outline:
            for ins, prob in self.insert_before.get(beat, ()):
                if rng.random() < prob:
                    out.append(ins)
            out.append(beat)
            for ins, prob in self.insert_after.get(beat, ()):
                if rng.random() < prob:
                    out.append(ins)
        return out

    def chapter(self, rng, outline, names, prefix=True, mark_inserts=False):
        toks, roles = ([T["BOS"], T["NAMES"], *names], ["bos", "names_mark"] + ["name_decl"] * len(names))
        toks += [B[b] for b in outline]; roles += ["beat"] * len(outline)
        toks.append(T["O2T"]); roles.append("o2t")
        ctx = [None] * len(toks)
        prescribed = set(outline)
        skeleton = []
        for beat in self.realized_beats(rng, outline):
            for _ in range(1 + choose(rng, self.sent_count)):
                if mark_inserts and beat not in prescribed:
                    toks.append(INS_TOK[beat]); roles.append("insert_decision")
                    ctx.append(None)
                scene = SCENES[choose(rng, self.scenes[beat])]
                st, sr, rec = self.sentence(rng, scene, beat, names)
                toks += st; roles += sr; skeleton.append(rec)
                ctx += [{"scene": scene, "beat": beat}] * len(st)
        toks.append(T["EOS"]); roles.append("eos"); ctx.append(None)
        return (toks, roles, skeleton, ctx) if prefix else (toks, roles)

    def neutralize(self, rng, generic, skeleton):
        """Same beats/scenes/subject referents/lengths; style slots and fillers
        resampled from `generic` -- a same-content, different-voice pair."""
        toks, roles = [], []
        for rec in skeleton:
            p = generic.slots[rec["scene"]]
            cn, mod = choose(rng, p["cn"]), choose(rng, p["mod"])
            part, end = choose(rng, p["part"]), choose(rng, p["end"])
            say = choose(rng, p["say"]) if rec["scene"] == "dial" else None
            toks.append(SC[rec["scene"]]); roles.append("scene")
            if rec["scene"] == "dial":
                if say == 0:
                    toks.append(T["SAY"]); roles.append("say")
                toks.append(T["Q_open"]); roles.append("quote")
            toks.append(SUBJ[rec["subj"]]); roles.append("subj")
            if rec["subj"] == 1:
                toks.append(rec["name_tok"]); roles.append("name")
            toks += [CN[cn], MOD[mod]]; roles += ["cn", "mod"]
            # Same beat-dedicated token (same event); fillers resampled (same length).
            toks += [rec["content"][0]] + [rng.choice(FILLERS) for _ in range(len(rec["content"]) - 1)]
            roles += ["content_beat"] + ["content"] * (len(rec["content"]) - 1)
            toks += [PART[part], END[end]]; roles += ["part", "end"]
            if rec["scene"] == "dial":
                toks.append(T["Q_close"]); roles.append("quote")
                if say == 1:
                    toks.append(T["SAY"]); roles.append("say")
        return toks, roles


def _norm(weights):
    total = float(sum(weights))
    return [w / total for w in weights]


def author_book():
    return Author(
        "book",
        insert_before={"reveal": [("delay", 0.70)]},
        insert_after={"fight": [("sense", 0.70)], "talk": [("inner", 0.50)],
                      "meet": [("sense", 0.40)], "act": [("inner", 0.25)]},
        scenes={"meet":   _norm([5, 4, 1, 0]), "talk":   _norm([2, 7, 1, 0]),
                "act":    _norm([8, 0, 1, 1]), "fight":  _norm([7, 0, 2, 1]),
                "sense":  _norm([3, 0, 1, 6]), "inner":  _norm([3, 0, 7, 0]),
                "reveal": _norm([5, 2, 3, 0]), "leave":  _norm([6, 0, 2, 2]),
                "delay":  _norm([4, 0, 4, 2]), "close":  _norm([5, 0, 3, 2])},
        sent_count=_norm([2, 5, 3]),
        slots={
            "narr": {"subj": _norm([3, 2, 5]), "cn": _norm([6, 1, 0.5, 2.5]),
                     "mod": _norm([7, 1, 0.7, 0.7, 0.6]), "len": _norm([5, 3.5, 1.2, 0.3]),
                     "part": _norm([8, 1, 0, 1]), "end": _norm([7.5, 1, 1, 0.5])},
            "dial": {"subj": _norm([4, 2, 4]), "cn": _norm([7, 1, 1, 1]),
                     "mod": _norm([8, 0.8, 0.5, 0.4, 0.3]), "len": _norm([5, 3.5, 1.2, 0.3]),
                     "part": _norm([5, 0.5, 3, 1.5]), "end": _norm([4.5, 0.5, 1, 4]),
                     "say": _norm([2, 6, 2])},
            "inner": {"subj": _norm([1.5, 0.5, 8]), "cn": _norm([6, 1, 2, 1]),
                      "mod": _norm([5, 1.5, 1.4, 1.2, 0.9]), "len": _norm([3, 3.5, 2.4, 1.1]),
                      "part": _norm([6, 2, 1, 1]), "end": _norm([4, 1, 5, 0])},
            "desc": {"subj": _norm([2, 1, 7]), "cn": _norm([7, 1, 1.5, 0.5]),
                     "mod": _norm([3, 2.5, 1.8, 1.4, 1.3]), "len": _norm([2, 3, 3.4, 1.6]),
                     "part": _norm([9, 1, 0, 0]), "end": _norm([5.5, 4, 0.5, 0])}},
    )


def author_generic():
    """The default "AI voice": uniform slots, explicit subjects, front SAY,
    full stops, almost no unprescribed beat work."""
    uniform4, uniform5 = _norm([1, 1, 1, 1]), _norm([1, 1, 1, 1, 1])
    return Author(
        "generic",
        insert_before={}, insert_after={b: [("sense", 0.08), ("inner", 0.08)] for b in BEATS},
        scenes={b: _norm([6, 1 if b == "talk" else 0, 1, 3]) for b in BEATS},
        sent_count=_norm([3, 5, 2]),
        slots={s: {"subj": _norm([7, 2, 1]), "cn": _norm([5, 4, 0.5, 0.5]),
                   "mod": _norm([6, 1, 1, 1, 1]), "len": _norm([2, 3.5, 3, 1.5]),
                   "part": _norm([8, 1, 0.5, 0.5]), "end": _norm([9, 0.5, 0.3, 0.2]),
                   "say": _norm([8.5, 1, 0.5])} for s in SCENES},
    )


# ------------------------------------------------------------- corpus

def make_outline(rng, names, beats_min=4, beats_max=6):
    return rng.sample(names, 3), [rng.choice(BEATS) for _ in range(rng.randint(beats_min, beats_max))]


def build_corpus(rng, author, names, count, mark=False):
    out = []
    for _ in range(count):
        name_set, beats = make_outline(rng, names)
        toks, roles, skeleton, ctx = author.chapter(rng, beats, name_set,
                                                  mark_inserts=mark)
        out.append({"tokens": toks, "roles": roles, "skeleton": skeleton, "ctx": ctx,
                    "outline": beats, "names": name_set})
    return out


# ------------------------------------------------------------- parsing

def parse_text(tokens):
    """Parse the post-O2T text region into sentence records.

    Returns (records, errors). Malformed spans are skipped but counted; a
    BEAT_* token inside text is recorded separately as an outline echo (the
    author process never emits one there).
    """
    records, errors, echoes = [], 0, 0
    i, n = 0, len(tokens)
    pending_mark = None
    while i < n:
        t = tokens[i]
        if t == T["EOS"]:
            break
        if t in B.values():
            echoes += 1; i += 1; continue
        if t in INS_SET:
            pending_mark = INS_BEAT[t]; i += 1; continue
        if t not in SC_SET:
            errors += 1; i += 1; continue
        scene = SCENES[list(SC.values()).index(t)]
        rec = {"scene": scene, "say": None, "subj": None, "cn": None, "mod": None,
               "len": 0, "part": None, "end": None, "names": [], "beat_toks": [],
               "ins_mark": pending_mark}
        pending_mark = None
        i += 1
        ok = True
        if scene == "dial":
            if i < n and tokens[i] == T["SAY"]:
                rec["say"] = "before"; i += 1
            if i < n and tokens[i] == T["Q_open"]:
                i += 1
            else:
                ok = False
        if ok and i < n and tokens[i] in SUBJ_SET:
            rec["subj"] = SUBJ.index(tokens[i]); i += 1
            if tokens[i - 1] == T["SUBJ_name"]:
                if i < n and tokens[i] in NAME_SET:
                    rec["names"].append(tokens[i]); i += 1
                else:
                    ok = False
        else:
            ok = False
        if ok and i < n and tokens[i] in CN_SET:
            rec["cn"] = CN.index(tokens[i]); i += 1
        else:
            ok = False
        if ok and i < n and tokens[i] in MOD_SET:
            rec["mod"] = MOD.index(tokens[i]); i += 1
        else:
            ok = False
        if ok:
            while i < n and tokens[i] in CONTENT_SET:
                if tokens[i] in CONTENT_OF:
                    rec["beat_toks"].append(tokens[i])
                rec["len"] += 1; i += 1
            if rec["len"] < 1:
                ok = False
        if ok and i < n and tokens[i] in P_SET:
            rec["part"] = PART.index(tokens[i]); i += 1
        else:
            ok = False
        if ok and i < n and tokens[i] in END_SET:
            rec["end"] = END.index(tokens[i]); i += 1
        else:
            ok = False
        if ok and scene == "dial":
            if i < n and tokens[i] == T["Q_close"]:
                i += 1
                if i < n and tokens[i] == T["SAY"] and rec["say"] is None:
                    rec["say"] = "after"; i += 1
            else:
                ok = False
        if ok:
            if rec["say"] is None and scene == "dial":
                rec["say"] = "none"
            records.append(rec)
        else:
            errors += 1
            while i < n and tokens[i] not in SC_SET and tokens[i] != T["EOS"]:
                i += 1
    return records, errors, echoes


# ------------------------------------------------------------- metrics

def l1(emp, truth):
    keys = set(emp) | set(truth)
    return 0.5 * sum(abs(emp.get(k, 0.0) - truth.get(k, 0.0)) for k in keys)


def empirical(records, key):
    counts = {}
    for r in records:
        if r.get(key) is None:
            continue
        v = r[key]
        counts[v] = counts.get(v, 0) + 1
    total = sum(counts.values())
    return {k: c / total for k, c in counts.items()} if total else {}


def truth_scene_mix(author, outlines):
    """Expected scene-domain share for these outlines under `author`."""
    exp = {}
    for beats in outlines:
        for beat in beats:
            for s, w in zip(SCENES, author.scenes[beat]):
                exp[s] = exp.get(s, 0.0) + w
            for ins, p in list(author.insert_after.get(beat, ())) + list(author.insert_before.get(beat, ())):
                for s, w in zip(SCENES, author.scenes[ins]):
                    exp[s] = exp.get(s, 0.0) + p * w
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


def truth_insert_mix(author, outlines):
    """Expected distribution of *unprescribed* beats under `author`."""
    exp = {}
    for beats in outlines:
        for beat in beats:
            for ins, p in list(author.insert_after.get(beat, ())) + list(author.insert_before.get(beat, ())):
                exp[ins] = exp.get(ins, 0.0) + p
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()} if total else {}


def slot_metrics(records, author):
    """Per-scene L1 distance on each L2 slot, then a shared average."""
    by_scene = {s: [r for r in records if r["scene"] == s] for s in SCENES}
    detail, vals = {}, []
    for s, recs in by_scene.items():
        if len(recs) < 8:
            continue
        truth = author.slots[s]
        entry = {}
        for key, options in (("subj", 3), ("cn", 4), ("mod", 5), ("part", 4), ("end", 4)):
            ref = {i: truth[key][i] for i in range(options)}
            entry[key] = l1(empirical(recs, key), ref); vals.append(entry[key])
        ref_len = {LENGTHS[i]: truth["len"][i] for i in range(4)}
        entry["len"] = l1(empirical(recs, "len"), ref_len); vals.append(entry["len"])
        if s == "dial" and truth.get("say"):
            say_map = {"before": 0, "after": 1, "none": 2}
            emp = empirical([{"say": say_map[r["say"]]} for r in recs], "say")
            entry["say"] = l1(emp, {i: truth["say"][i] for i in range(3)}); vals.append(entry["say"])
        detail[s] = {"n": len(recs), **entry}
    return (sum(vals) / len(vals) if vals else None), detail


def ngrams(text, n=8):
    return {tuple(text[i:i + n]) for i in range(len(text) - n + 1)}


def evaluate_texts(texts, outlines, author, train_names, book_ngrams=None):
    """Metrics over parsed generated texts. `texts` are post-O2T token lists."""
    all_recs, errors, echoes, name_toks, leak = [], 0, 0, 0, 0
    beat_hits, beat_total, format_ok = 0, 0, 0
    insert_counts = {}
    overlap_hits, overlap_total = 0, 0
    for text, outline in zip(texts, outlines):
        recs, err, echo = parse_text(text)
        errors += err; echoes += echo
        all_recs += recs
        format_ok += 1 if err == 0 and recs else 0
        if book_ngrams:
            grams = ngrams(text)
            overlap_total += len(grams)
            overlap_hits += sum(1 for g in grams if g in book_ngrams)
        for r in recs:
            for nm in r["names"]:
                name_toks += 1
                leak += 1 if nm in train_names else 0
        hits, last = 0, -1
        for beat in outline:
            dedicated = set(BEAT_CONTENT[beat])
            idxs = [pos for pos, tok in enumerate(text) if tok in dedicated]
            if idxs:
                hits += 1 if (last < 0 or idxs[0] >= last) else 0
                last = max(last, idxs[0])
            beat_total += 1
        beat_hits += hits
        prescribed = set(outline)
        for r in recs:
            cands = set()
            if r.get("ins_mark") and r["ins_mark"] not in prescribed:
                cands.add(r["ins_mark"])
            for tok in r["beat_toks"]:
                b = CONTENT_OF[tok]
                if b not in prescribed:
                    cands.add(b)
            for b in cands:
                insert_counts[b] = insert_counts.get(b, 0) + 1
    style_l2, slot_detail = slot_metrics(all_recs, author)
    emp_scene = empirical(all_recs, "scene")
    scene_l1 = l1({SCENES.index(k): v for k, v in emp_scene.items()},
                  {SCENES.index(k): v for k, v in truth_scene_mix(author, outlines).items()})
    emp_ins_total = sum(insert_counts.values())
    emp_ins = {k: v / emp_ins_total for k, v in insert_counts.items()} if emp_ins_total else {}
    insert_l1 = l1(emp_ins, truth_insert_mix(author, outlines))
    return {"sentences": len(all_recs), "parse_errors": errors, "beat_echo": echoes,
            "format_ok": format_ok / max(1, len(texts)),
            "style_l2": style_l2, "slot_detail": slot_detail, "scene_l1": scene_l1,
            "insert_l1": insert_l1,
            "name_leak": (leak / name_toks) if name_toks else 0.0, "name_tokens": name_toks,
            "overlap8": (overlap_hits / overlap_total) if overlap_total else 0.0,
            "beat_follow": beat_hits / max(1, beat_total)}


# ------------------------------------------------------------- model + loss

TRAIN_ROLES = {"scene", "subj", "name", "cn", "mod", "content_beat", "content",
               "part", "end", "say", "quote", "eos", "insert_decision"}
STYLE_ROLES = {"subj", "cn", "mod", "part", "end", "say", "quote", "scene"}
ROLE_WEIGHTS = {"name": 0.0, "content_beat": 0.2, "content": 0.2,
                "subj": 2.0, "cn": 2.0, "mod": 2.0, "part": 2.0, "end": 2.0,
                "say": 2.0, "scene": 2.0, "quote": 2.0, "eos": 1.0}
SLOT_DIM = {"subj": "subj", "cn": "cn", "mod": "mod", "part": "part", "end": "end"}
SLOT_OPTIONS = {"subj": SUBJ, "cn": CN, "mod": MOD, "part": PART, "end": END,
                "scene": [SC[s] for s in SCENES]}


def credible_set(probs, cover=0.8):
    """Smallest choice set covering `cover` of a slot's true mass."""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    out, acc = set(), 0.0
    for i in order:
        out.add(i); acc += probs[i]
        if acc >= cover:
            break
    return out


def js_div(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0 and y > 0)
    return (kl(p, m) + kl(q, m)) / 2


def build_wvec(ex, book, generic):
    """JS-discriminativeness weights per loss position (predicting token j+1).

    Slot positions where the two authors agree get near-zero weight (nothing
    to learn); positions where they disagree get up-weighted; names abstain;
    content carries a small constant.
    """
    w = []
    for j in range(len(ex["tokens"]) - 1):
        role, ctx = ex["roles"][j + 1], ex["ctx"][j + 1]
        if role not in TRAIN_ROLES:
            w.append(0.0); continue
        if role == "name":
            w.append(0.0)
        elif role in ("content_beat", "content"):
            w.append(0.2)
        elif role in SLOT_DIM and ctx:
            d = SLOT_DIM[role]
            w.append(0.3 + 6.0 * js_div(book.slots[ctx["scene"]][d],
                                        generic.slots[ctx["scene"]][d]))
        elif role == "scene" and ctx:
            w.append(0.3 + 6.0 * js_div(book.scenes[ctx["beat"]],
                                        generic.scenes[ctx["beat"]]))
        elif role in ("say", "quote"):
            w.append(0.5)
        else:
            w.append(1.0)
    return w


def batchify(batch, pad=T["PAD"]):
    width = max(len(x["tokens"]) for x in batch)
    ids = torch.full((len(batch), width), pad, dtype=torch.long)
    weights = torch.zeros((len(batch), width - 1), dtype=torch.float64)
    for i, ex in enumerate(batch):
        ids[i, :len(ex["tokens"])] = torch.tensor(ex["tokens"], dtype=torch.long)
        for j in range(len(ex["tokens"]) - 1):
            if "wvec" in ex:
                weights[i, j] = ex["wvec"][j]
                continue
            role = ex["roles"][j + 1]
            if role in TRAIN_ROLES:
                weights[i, j] = ex.get("wmap", ROLE_WEIGHTS).get(role, 1.0) if ex.get("weighted") else 1.0
    return ids, weights


def batchify_dist(batch, author, floor=0.0):
    """Hard CE everywhere except style-slot positions, which carry a soft
    per-option target = the author's conditional choice distribution.
    Per-example "dist_author" overrides the default (e.g. replay chapters aim
    at the generic author's conditionals)."""
    width = max(len(x["tokens"]) for x in batch)
    ids = torch.full((len(batch), width), T["PAD"], dtype=torch.long)
    weights = torch.zeros((len(batch), width - 1), dtype=torch.float64)
    soft = []
    for i, ex in enumerate(batch):
        a = ex.get("dist_author", author)
        slots_off = bool(ex.get("slots_off"))
        ids[i, :len(ex["tokens"])] = torch.tensor(ex["tokens"], dtype=torch.long)
        for j in range(len(ex["tokens"]) - 1):
            role, ctx = ex["roles"][j + 1], ex["ctx"][j + 1]
            if role not in TRAIN_ROLES:
                continue
            if slots_off and (role in SLOT_DIM or role == "scene"):
                continue
            if role in SLOT_DIM and ctx:
                probs = a.slots[ctx["scene"]][SLOT_DIM[role]]
                soft.append((i, j, SLOT_OPTIONS[role], probs))
                weights[i, j] = floor
            elif role == "scene" and ctx:
                soft.append((i, j, SLOT_OPTIONS["scene"], a.scenes[ctx["beat"]]))
                weights[i, j] = floor
            else:
                weights[i, j] = 1.0
    return ids, weights, soft


def dist_loss(model, ids, weights, soft):
    logits = model(ids).logits[:, :-1, :].float()
    targets = ids[:, 1:]
    hard = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           targets.reshape(-1), reduction="none").reshape_as(targets)
    soft_total, count = logits.new_zeros(()), 0
    for i, j, opts, probs in soft:
        lp = F.log_softmax(logits[i, j, torch.tensor(opts, device=logits.device)], dim=-1)
        soft_total = soft_total - (torch.tensor(probs, device=lp.device) * lp).sum()
        count += 1
    return ((hard.double() * weights).sum() + soft_total.double()) / (weights.sum() + count).clamp(min=1.0)


def weighted_nll(model, ids, weights):
    logits = model(ids).logits[:, :-1, :]
    targets = ids[:, 1:]
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             targets.reshape(-1), reduction="none").reshape_as(targets)
    mass = weights.sum()
    return (losses.double() * weights).sum() / mass.clamp(min=1.0)


def seq_logprob(model, tokens, roles):
    ids = torch.tensor([tokens], dtype=torch.long)
    logits = model(ids).logits[0, :-1, :].float()
    targets = ids[0, 1:]
    lp = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    mask = torch.tensor([1.0 if r in TRAIN_ROLES else 0.0 for r in roles[1:]])
    return (lp.double() * mask).sum()


def train(model, examples, steps, bs, lr, rng, weighted=False, replay=None,
          trainable=None, log_every=50):
    if trainable is not None:
        for name, p in model.named_parameters():
            p.requires_grad_(any(k in name for k in trainable))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    trace = []
    pool = list(examples)
    for step in range(steps):
        batch = []
        for ex in rng.sample(pool, min(bs, len(pool))):
            batch.append({**ex, "weighted": weighted})
        if replay:
            for ex in rng.sample(replay, min(len(replay), bs // 3)):
                batch.append({**ex, "weighted": False})
        ids, weights = batchify(batch)
        loss = weighted_nll(model, ids, weights)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0 or step == steps - 1:
            trace.append({"step": step, "nll": round(float(loss.detach()), 5)})
    return trace


def remap_names(ex, pool, rng):
    """Entity substitution at the data level: each chapter's declared names are
    remapped to a fresh random subset of the pool, consistently across the
    prompt decl and every SUBJ_name use. Memorizing any specific name becomes
    useless -> the model can only learn copy-from-prompt."""
    subs = rng.sample(pool, len(ex["names"]))
    remap = dict(zip(ex["names"], subs))
    toks = [remap.get(t, t) for t in ex["tokens"]]
    skeleton = [{**r, "name_tok": remap.get(r["name_tok"], r["name_tok"])}
                for r in ex["skeleton"]]
    return {**ex, "tokens": toks, "names": subs, "skeleton": skeleton}


def train_dist(model, examples, author, steps, bs, lr, rng, replay=None,
               floor=0.0, log_every=50):
    """The operator arm: style-slot positions optimize toward the author's
    conditional choice distribution (soft CE), everything else hard CE.
    `floor` adds a small hard-CE share on slot positions to hold fluency."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    pool = list(examples)
    for step in range(steps):
        batch = rng.sample(pool, min(bs, len(pool)))
        if replay:
            batch += rng.sample(replay, min(len(replay), bs // 3))
        ids, weights, soft = batchify_dist(batch, author, floor=floor)
        loss = dist_loss(model, ids, weights, soft)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0 or step == steps - 1:
            trace.append({"step": step, "loss": round(float(loss.detach()), 5)})
    return trace


def train_dpo(model, ref, pairs, steps, bs, lr, rng, beta=2.0, anchor=0.1, log_every=20):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    for step in range(steps):
        batch = rng.sample(pairs, min(bs, len(pairs)))
        losses = []
        for ex in batch:
            with torch.no_grad():
                lp_ref_ch = seq_logprob(ref, ex["tokens"], ex["roles"])
                lp_ref_rj = seq_logprob(ref, ex["rej_tokens"], ex["rej_roles"])
            lp_ch = seq_logprob(model, ex["tokens"], ex["roles"])
            lp_rj = seq_logprob(model, ex["rej_tokens"], ex["rej_roles"])
            margin = beta * ((lp_ch - lp_ref_ch) - (lp_rj - lp_ref_rj))
            ids = torch.tensor([ex["tokens"]], dtype=torch.long)
            logits = model(ids).logits[0, :-1, :].float()
            targets = ids[0, 1:]
            nll = F.cross_entropy(logits, targets, reduction="none").double()
            mask = torch.tensor([1.0 if r in TRAIN_ROLES else 0.0 for r in ex["roles"][1:]])
            losses.append(-F.logsigmoid(margin) + anchor * (nll * mask).sum() / mask.sum())
        loss = torch.stack(losses).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0 or step == steps - 1:
            trace.append({"step": step, "dpo": round(float(loss), 5)})
    return trace


# ------------------------------------------------------------- generation

@torch.no_grad()
def generate(model, prompt, max_new, rng, temperature=None):
    ids = list(prompt)
    for _ in range(max_new):
        logits = model(torch.tensor([ids], dtype=torch.long)).logits[0, -1, :].float()
        if temperature is None:
            nxt = int(logits.argmax())
        else:
            probs = (logits / temperature).softmax(dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=rng))
        ids.append(nxt)
        if nxt == T["EOS"] or len(ids) > 400:
            break
    return ids[len(prompt):]


def prompt_of(names, outline):
    return [T["BOS"], T["NAMES"], *names, *[B[b] for b in outline], T["O2T"]]


@torch.no_grad()
def generate_batch(model, prompts, max_new, tgen, temperature=1.0):
    """Sampled continuations for a batch of prompts sharing one decode loop."""
    nb = len(prompts)
    width = max(len(p) for p in prompts) + max_new
    ids = torch.full((nb, width), T["PAD"], dtype=torch.long)
    cur = [len(p) for p in prompts]
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p, dtype=torch.long)
    live = [True] * nb
    for _ in range(max_new):
        if not any(live):
            break
        logits = model(ids).logits.float()
        z = torch.stack([logits[i, cur[i] - 1] for i in range(nb)])
        nxt = torch.multinomial((z / temperature).softmax(dim=-1), 1, generator=tgen).squeeze(1)
        for i in range(nb):
            if live[i]:
                ids[i, cur[i]] = nxt[i]
                cur[i] += 1
                if int(nxt[i]) == T["EOS"]:
                    live[i] = False
    return [ids[i, len(p):cur[i]].tolist() for i, p in enumerate(prompts)]


def seq_logprob_from(model, tokens, start):
    """Sum logprob of tokens[start:] under the model (teacher-forced)."""
    ids = torch.tensor([tokens], dtype=torch.long)
    logits = model(ids).logits[0, :-1].float()
    lp = F.log_softmax(logits, dim=-1).gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1)
    return lp[start - 1:].double().sum()


def traj_kl(model, ref, tokens, start):
    """Mean full-vocab KL(pi_theta || pi_ref) over positions predicting
    tokens[start:] — the policy-anchor term for the rollout phase."""
    ids = torch.tensor([tokens], dtype=torch.long)
    z = model(ids).logits[0, :-1].float()
    with torch.no_grad():
        zr = ref(ids).logits[0, :-1].float()
    lp = F.log_softmax(z[start - 1:], dim=-1)
    lpr = F.log_softmax(zr[start - 1:], dim=-1)
    kl = (lp.exp() * (lp - lpr)).sum(dim=-1)
    return kl.double().mean()


def expected_inserts(author, outline):
    exp = {}
    for beat in outline:
        for ins, p in list(author.insert_after.get(beat, ())) + list(author.insert_before.get(beat, ())):
            exp[ins] = exp.get(ins, 0.0) + p
    return {k: v for k, v in exp.items() if v >= 0.3}


def reward_of(text, outline, prompt_names, author, book_ngrams):
    """The vector-as-evaluator: credible-set style rate + insertion fidelity +
    beat coverage - copying - leaks - malformed spans."""
    recs, errors, echoes = parse_text(text)
    if not recs:
        return -4.0
    slot_hits, slot_total = 0, 0
    for r in recs:
        p = author.slots[r["scene"]]
        for dim in ("subj", "cn", "mod", "part", "end"):
            slot_total += 1
            slot_hits += 1 if r[dim] in credible_set(p[dim]) else 0
        if r["beat_toks"]:
            slot_total += 1
            beat = CONTENT_OF.get(r["beat_toks"][0])
            if beat and SCENES.index(r["scene"]) in credible_set(author.scenes[beat]):
                slot_hits += 1
    style_rate = slot_hits / max(1, slot_total)
    prescribed = set(outline)
    found = {CONTENT_OF[t] for t in text if t in CONTENT_OF and CONTENT_OF[t] not in prescribed}
    found |= {INS_BEAT[t] for t in text if t in INS_SET and INS_BEAT[t] not in prescribed}
    wrong_marks = sum(1 for t in text if t in INS_SET and INS_BEAT[t] in prescribed)
    exp = expected_inserts(author, outline)
    ins = (2.0 * len(found & set(exp)) / len(exp) - 0.8 * len(found - set(exp))) if exp else 0.0
    hits, last = 0, -1
    for beat in outline:
        idxs = [i for i, tok in enumerate(text) if tok in set(BEAT_CONTENT[beat])]
        if idxs and (last < 0 or idxs[0] >= last):
            hits += 1; last = idxs[0]
    cover = hits / len(outline)
    grams = ngrams(text)
    overlap = sum(1 for g in grams if g in book_ngrams) / max(1, len(grams))
    names_emitted = [tok for tok in text if tok in NAME_SET]
    leak = sum(1 for t in names_emitted if t not in prompt_names) / max(1, len(names_emitted))
    return (3.0 * (style_rate - 0.5) + ins + 1.0 * cover - 4.0 * overlap
            - 0.3 * errors - 0.3 * echoes - 0.3 * wrong_marks - 2.0 * leak)


def train_rollout(model, corpus, author, book_ngrams, steps, k,
                  per_step, lr, rng, tgen, anchor=0.1, max_new=110,
                  anchor_fn=None, ref=None, beta=1.0, log_every=10):
    """On-policy preference update: sample K chapters per outline, score with
    reward_of, update on advantage-weighted sequence logprob + a small anchor
    loss to keep the format alive. `anchor_fn(batch)->loss` lets the caller
    keep the same operator (e.g. dist_loss) for the anchor term."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pool = [(ex["names"], ex["outline"]) for ex in corpus]
    trace = []
    for step in range(steps):
        picked = rng.sample(pool, per_step)
        prompts = [prompt_of(names, beats) for names, beats in picked]
        gens = generate_batch(model, [p for p in prompts for _ in range(k)],
                              max_new, tgen)
        rewards = [reward_of(g, picked[i // k][1], set(picked[i // k][0]),
                             author, book_ngrams)
                   for i, g in enumerate(gens)]
        mean_r = sum(rewards) / len(rewards)
        losses, kl_terms = [], []
        for i, (prompt, gen) in enumerate(zip([p for p in prompts for _ in range(k)], gens)):
            if len(gen) < 4:
                continue
            lp = seq_logprob_from(model, prompt + gen, len(prompt)) / len(gen)
            losses.append(-(rewards[i] - mean_r) * lp)
            if ref is not None:
                kl_terms.append(traj_kl(model, ref, prompt + gen, len(prompt)))
        if ref is not None and kl_terms:
            losses.append(beta * torch.stack(kl_terms).mean())
        anchor_batch = rng.sample(corpus, min(per_step, len(corpus)))
        if anchor_fn is not None:
            losses.append(anchor * anchor_fn(anchor_batch))
        else:
            ids, weights = batchify(anchor_batch)
            losses.append(anchor * weighted_nll(model, ids, weights))
        loss = torch.stack([l for l in losses]).mean() if losses else None
        if loss is None:
            continue
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0 or step == steps - 1:
            trace.append({"step": step, "reward": round(mean_r, 4),
                          "min": round(min(rewards), 3), "max": round(max(rewards), 3)})
    return trace


# ------------------------------------------------------------- exact probe

@torch.no_grad()
def probe_acceptable(model, author, generic, scene="narr"):
    """Exact mass on the author-acceptable and generic-acceptable sentence sets.

    Context: `BOS NAMES NAME_3 NAME_4 BEAT_fight O2T SC_<scene>` + candidates
    enumerating every (subj, cn, mod, part, end) on fixed content. Acceptable
    means every choice lies in the per-slot 80% credible set under that author.
    """
    prefix = prompt_of([T["NAME_3"], T["NAME_4"]], ["fight"]) + [SC[scene]]
    p = author.slots[scene], generic.slots[scene]
    cand = []
    for subj in (0, 2):                      # pro or dropped; named excluded
        for cn in range(4):
            for mod in range(5):
                for part in range(4):
                    for end in range(4):
                        sent = [SUBJ[subj], CN[cn], MOD[mod],
                                BEAT_CONTENT["fight"][0], FILLERS[0],
                                PART[part], END[end], T["EOS"]]
                        cand.append((subj, cn, mod, part, end, sent))
    rows = torch.tensor([prefix + sent for *_x, sent in cand], dtype=torch.long)
    lps = []
    for start in range(0, len(rows), 64):
        logits = model(rows[start:start + 64]).logits[:, :-1, :].float()
        tgt = rows[start:start + 64, 1:]
        lp = F.log_softmax(logits, dim=-1).gather(2, tgt.unsqueeze(2)).squeeze(2)
        lps.append(lp.double().sum(dim=1))
    lps = torch.cat(lps)
    masses = lps.softmax(dim=0)              # relative masses within candidate set

    def credible(params, key, cover=0.8):
        """Smallest choice set covering `cover` of this slot's true mass."""
        order = sorted(range(len(params[key])), key=lambda i: -params[key][i])
        out, acc = set(), 0.0
        for i in order:
            out.add(i); acc += params[key][i]
            if acc >= cover:
                break
        return out

    def acc(params, choice):
        s, c, m, pt, e = choice
        return (s in credible(params, "subj") and c in credible(params, "cn") and
                m in credible(params, "mod") and pt in credible(params, "part") and
                e in credible(params, "end"))
    book_set = [i for i, c in enumerate(cand) if acc(p[0], c[:5])]
    gen_set = [i for i, c in enumerate(cand) if acc(p[1], c[:5])]
    def book_prob(c):
        s, c2, m, pt, e = c[:5]
        return (p[0]["subj"][s] * p[0]["cn"][c2] * p[0]["mod"][m] *
                p[0]["part"][pt] * p[0]["end"][e])
    modal = max(range(len(cand)), key=lambda i: book_prob(cand[i]))
    return {"candidates": len(cand), "book_accept": len(book_set), "gen_accept": len(gen_set),
            "mass_book_set": round(float(masses[book_set].sum()), 6),
            "mass_generic_set": round(float(masses[gen_set].sum()), 6),
            "mass_modal": round(float(masses[modal]), 6),
            "support_entropy": round(float(-(masses * masses.clamp(min=1e-30).log()).sum()), 4)}


# ------------------------------------------------------------- evaluation

def eval_model(model, eval_sets, train_names, author, generic, rng, book_ngrams=None,
               n_sample=3, max_new=140, strip_sep2=False):
    out = {}
    for label, entries in eval_sets.items():
        texts, outlines, sep_missing = [], [], 0
        for names, beats in entries:
            prompt = prompt_of(names, beats)
            for gen in [generate(model, prompt, max_new, rng)] + \
                    [generate(model, prompt, max_new, rng, temperature=1.0)
                     for _ in range(n_sample)]:
                if strip_sep2:
                    # Two-phase protocol: the model drafts until it emits SEP2 or
                    # hits the draft cap; if it never closes the draft, the system
                    # force-inserts SEP2 (counted as protocol miss) and the styled
                    # pass continues from there.
                    if T["SEP2"] in gen:
                        gen = gen[gen.index(T["SEP2"]) + 1:]
                    else:
                        sep_missing += 1
                        draft = gen[:max_new // 2]
                        gen = generate(model, prompt + draft + [T["SEP2"]],
                                       max_new, rng)
                texts.append(gen); outlines.append(beats)
        out[label] = evaluate_texts(texts, outlines, author, train_names, book_ngrams)
        if strip_sep2:
            out[label]["sep2_missing"] = sep_missing / max(1, len(texts))
    return out


def nll_on(model, corpus):
    total, mass = 0.0, 0
    with torch.no_grad():
        for ex in corpus:
            ids = torch.tensor([ex["tokens"]], dtype=torch.long)
            logits = model(ids).logits[0, :-1, :].float()
            tgt = ids[0, 1:]
            nll = F.cross_entropy(logits, tgt, reduction="none").double()
            w = torch.tensor([1.0 if r in TRAIN_ROLES else 0.0 for r in ex["roles"][1:]])
            total += float((nll * w).sum()); mass += int(w.sum())
    return total / max(1, mass)


# ------------------------------------------------------------- driver

def build_model(seed=0):
    return dense_toy(vocab_size=VOCAB, hidden_size=48, num_hidden_layers=2,
                     num_attention_heads=2, num_key_value_heads=2,
                     seed=seed).double()


def run(out_dir, arm_filter=None):
    t0 = time.perf_counter()
    torch.manual_seed(7)
    rng = random.Random(7)
    trng = torch.Generator().manual_seed(11)
    book, generic = author_book(), author_generic()
    train_names = set(NAMES_ALL[:3])
    new_names = NAMES_ALL[3:6]

    # The pretrained "generic" base knows every name slot (many books' worth of
    # names) so that emitting NAME_3.. on new outlines is a *choice*, not an
    # untrained embedding: name_leak then actually discriminates memorization.
    generic_train = build_corpus(rng, generic, NAMES_ALL, 220)
    generic_holdout = build_corpus(rng, generic, NAMES_ALL, 12)
    book_corpus = build_corpus(rng, book, NAMES_ALL[:3], 180)

    # Paired neutral renders for DPO / two-pass arms (same skeleton, generic voice).
    pairs = []
    for ex in book_corpus:
        cut = ex["tokens"].index(T["O2T"]) + 1
        prefix, proles = ex["tokens"][:cut], ex["roles"][:cut]
        nt, nr = book.neutralize(rng, generic, ex["skeleton"])
        pairs.append({"tokens": ex["tokens"], "roles": ex["roles"],
                      "rej_tokens": prefix + nt + [T["EOS"]],
                      "rej_roles": proles + nr + ["eos"],
                      # two-pass: draft (neutral) -> SEP2 -> styled text -> EOS
                      "twopass_tokens": prefix + nt + [T["SEP2"]] + ex["tokens"][cut:],
                      "twopass_roles": proles + nr + ["sep2"] + ex["roles"][cut:]})

    # Evaluation outlines.
    seen_eval = [make_outline(rng, NAMES_ALL[:3]) for _ in range(8)]
    new_eval = [make_outline(rng, new_names) for _ in range(24)]
    eval_sets = {"seen": seen_eval, "new": new_eval}

    recipe = {"model": "dense_toy(vocab=%d,h=48,layers=2,heads=2,kv=2)" % VOCAB,
              "pretrain_steps": 600, "arm_steps": 240, "dpo_steps": 160,
              "rollout_steps": 50, "rollout_k": 4, "rollout_per": 4,
              "rollout_lr": 2e-3, "combo_rollout_steps": 30,
              "rollout_beta": 1.0,
              "lr": 5e-3, "bs": 24, "n_sample": 3, "max_new": 140}

    parent = build_model(0)
    pre_trace = train(parent, generic_train, recipe["pretrain_steps"], recipe["bs"],
                      recipe["lr"], rng)
    parent_ref = deepcopy(parent).requires_grad_(False)

    arms = {}
    arms["sft_uniform"] = lambda m: train(m, book_corpus, recipe["arm_steps"], recipe["bs"],
                                          recipe["lr"], rng)
    arms["sft_replay"] = lambda m: train(m, book_corpus, recipe["arm_steps"], recipe["bs"],
                                         recipe["lr"], rng, replay=generic_train)
    arms["sft_weighted"] = lambda m: train(m, book_corpus, recipe["arm_steps"], recipe["bs"],
                                           recipe["lr"], rng, weighted=True)
    style_only = [{**ex, "wmap": {r: (1.0 if r in STYLE_ROLES or r == "eos" else 0.0)
                                  for r in ex["roles"]}}
                  for ex in book_corpus]
    arms["style_only"] = lambda m: train(m, style_only, recipe["arm_steps"], recipe["bs"],
                                         recipe["lr"], rng, weighted=True)
    arms["head_only"] = lambda m: train(m, book_corpus, recipe["arm_steps"], recipe["bs"],
                                        recipe["lr"], rng, weighted=True,
                                        trainable=("lm_head", "model.norm"))
    twopass = [{"tokens": p["twopass_tokens"], "roles": p["twopass_roles"]} for p in pairs]
    arms["twopass"] = lambda m: train(m, twopass, recipe["arm_steps"], recipe["bs"],
                                      recipe["lr"], rng)
    arms["dpo"] = lambda m: train_dpo(m, parent_ref, pairs, recipe["dpo_steps"],
                                      recipe["bs"], recipe["lr"], rng)
    # Round-3 arms: the vector enters the pipeline at three different points.
    vec_examples = [{**ex, "wvec": build_wvec(ex, book, generic)} for ex in book_corpus]
    arms["vector_guided"] = lambda m: train(m, vec_examples, recipe["arm_steps"],
                                            recipe["bs"], recipe["lr"], rng)
    arms["dist_target"] = lambda m: train_dist(m, book_corpus, book, recipe["arm_steps"],
                                               recipe["bs"], recipe["lr"], rng)
    arms["rollout_reward"] = lambda m: train_rollout(
        m, book_corpus, book, book_ngrams,
        recipe["rollout_steps"], recipe["rollout_k"], recipe["rollout_per"],
        recipe["rollout_lr"], rng, trng)

    # Round-4 combo: entity substitution at data level + distribution operator
    # on slots (book chapters -> book conditionals, replay -> generic
    # conditionals) + rollout finetune for L0/guardrails anchored by the same
    # operator.
    combo_corpus = [remap_names(ex, NAMES_ALL, rng) for ex in book_corpus]
    generic_replay = [{**ex, "dist_author": generic} for ex in generic_train]
    arms["combo_dist"] = lambda m: train_dist(
        m, combo_corpus, book, recipe["arm_steps"], recipe["bs"], recipe["lr"],
        rng, replay=generic_replay)

    def combo_fn(m):
        t1 = train_dist(m, combo_corpus, book, recipe["arm_steps"], recipe["bs"],
                        recipe["lr"], rng, replay=generic_replay)
        anchor_fn = lambda b: dist_loss(m, *batchify_dist(b, book))
        t2 = train_rollout(m, combo_corpus, book, book_ngrams,
                           recipe["combo_rollout_steps"], recipe["rollout_k"],
                           recipe["rollout_per"], recipe["rollout_lr"], rng,
                           trng, anchor=0.2, anchor_fn=anchor_fn)
        return {"dist": t1, "rollout": t2}
    arms["combo"] = combo_fn

    # Round-5: protect the operator's conditional learning through the rollout
    # hand-off (KL-to-phase1 policy anchor), and optionally a small hard-CE
    # floor inside the operator itself.
    def combo_kl_fn(m, floor=0.0, corpus=None, replay=None):
        corpus = combo_corpus if corpus is None else corpus
        replay = generic_replay if replay is None else replay
        t1 = train_dist(m, corpus, book, recipe["arm_steps"], recipe["bs"],
                        recipe["lr"], rng, replay=replay, floor=floor)
        ref = deepcopy(m).requires_grad_(False)
        anchor_fn = lambda b: dist_loss(m, *batchify_dist(b, book, floor=floor))
        t2 = train_rollout(m, corpus, book, book_ngrams,
                           recipe["combo_rollout_steps"], recipe["rollout_k"],
                           recipe["rollout_per"], recipe["rollout_lr"], rng,
                           trng, anchor=0.2, anchor_fn=anchor_fn,
                           ref=ref, beta=recipe["rollout_beta"])
        return {"dist": t1, "rollout": t2}
    arms["combo_kl"] = lambda m: combo_kl_fn(m, floor=0.0)
    arms["combo_floor"] = lambda m: combo_kl_fn(m, floor=0.3)

    # Round-6, two targeted fixes:
    #   combo_cf   - structural replay: generic replay carries no slot signal at
    #                all (protects carrier/syntax, never pulls choices toward
    #                generic) -> the inner-scene coexistence hole.
    cf_replay = [{**ex, "dist_author": generic, "slots_off": True}
                 for ex in generic_train]
    arms["combo_cf"] = lambda m: combo_kl_fn(m, floor=0.3, replay=cf_replay)
    #   combo_mark - explicit INS_<beat> decision tokens ahead of unprescribed
    #                sentences in BOTH authors' data -> representation-level
    #                carrier for the L0 insertion decision.
    marked_book = build_corpus(rng, book, NAMES_ALL[:3], 180, mark=True)
    marked_generic = build_corpus(rng, generic, NAMES_ALL, 220, mark=True)
    mark_corpus = [remap_names(ex, NAMES_ALL, rng) for ex in marked_book]
    mark_replay = [{**ex, "dist_author": generic} for ex in marked_generic]
    arms["combo_mark"] = lambda m: combo_kl_fn(
        m, floor=0.3, corpus=mark_corpus, replay=mark_replay)
    # combo_full stacks both r6 fixes: marked corpus + structural replay.
    cf_mark_replay = [{**ex, "dist_author": generic, "slots_off": True}
                      for ex in marked_generic]
    arms["combo_full"] = lambda m: combo_kl_fn(
        m, floor=0.3, corpus=mark_corpus, replay=cf_mark_replay)

    report = {"recipe": recipe, "authors": {"book": "author_book()", "generic": "author_generic()"},
              "train_names": sorted(train_names), "pretrain_trace": pre_trace,
              "corpus": {"generic_train": len(generic_train), "book": len(book_corpus),
                         "generic_holdout": len(generic_holdout)},
              "eval": {"seen": len(seen_eval), "new": len(new_eval)}, "arms": {}}

    book_ngrams = set()
    for ex in book_corpus:
        book_ngrams |= ngrams(ex["tokens"])

    def probe_all(m):
        return {s: probe_acceptable(m, book, generic, scene=s) for s in ("narr", "inner")}

    def arm_eval(m, sep2):
        return eval_model(m, eval_sets, train_names, book, generic, trng,
                          book_ngrams=book_ngrams, n_sample=recipe["n_sample"],
                          max_new=recipe["max_new"] * (2 if sep2 else 1),
                          strip_sep2=sep2)

    results = {}
    results["parent"] = {"eval": arm_eval(parent, False),
                         "generic_nll": nll_on(parent, generic_holdout),
                         "probe": probe_all(parent)}
    skipped = [n for n in arms if arm_filter and n not in arm_filter]
    for name, fn in arms.items():
        if arm_filter and name not in arm_filter:
            continue
        model = deepcopy(parent)
        trace = fn(model)
        results[name] = {"trace": trace,
                         "eval": arm_eval(model, name == "twopass"),
                         "generic_nll": nll_on(model, generic_holdout),
                         "probe": probe_all(model)}
        print(f"[{name}] done {time.perf_counter() - t0:.1f}s", flush=True)

    report["results"] = results
    report["digests"] = {"vocab": digest(sorted(T.items())), "recipe": digest(recipe)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")

    keys = ("style_l2", "scene_l1", "insert_l1", "name_leak", "beat_follow",
            "format_ok", "overlap8", "beat_echo", "sep2_missing")
    print("\n=== new outlines (lower better except beat_follow/format_ok) ===")
    header = f"{'arm':<14}" + "".join(f"{k:>13}" for k in keys)
    print(header)
    for name, res in results.items():
        ev = res["eval"]["new"]
        row = f"{name:<14}" + "".join(
            f"{ev[k]:>13.3f}" if isinstance(ev.get(k), float)
            else f"{str(ev.get(k)):>13}" for k in keys)
        print(row)
    print("\n=== probe: mass on acceptable sentence sets (640 candidates) ===")
    print(f"{'arm':<14}{'scene':>6}{'book_set':>10}{'gen_set':>10}{'modal':>10}{'entropy':>10}{'gen_nll':>10}")
    for name, res in results.items():
        n = res["generic_nll"]
        for s, p in res["probe"].items():
            print(f"{name:<14}{s:>6}{p['mass_book_set']:>10.4f}{p['mass_generic_set']:>10.4f}"
                  f"{p['mass_modal']:>10.4f}{p['support_entropy']:>10.3f}{n:>10.4f}")
    print("\n=== seen outlines (same names, fresh beats) ===")
    print(f"{'arm':<14}{'style_l2':>10}{'overlap8':>10}{'beat_follow':>13}{'format_ok':>11}")
    for name, res in results.items():
        ev = res["eval"]["seen"]
        def f(k):
            return f"{ev[k]:.3f}" if isinstance(ev.get(k), float) else str(ev.get(k))
        print(f"{name:<14}{f('style_l2'):>10}{f('overlap8'):>10}"
              f"{f('beat_follow'):>13}{f('format_ok'):>11}")
    print(f"\nstudy written to {out_dir / 'study.json'} in {time.perf_counter() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=lambda s: __import__("pathlib").Path(s), required=True)
    parser.add_argument("--arms", type=str, default="",
                        help="comma-separated arm subset; default runs all arms")
    args = parser.parse_args()
    filt = {a.strip() for a in args.arms.split(",") if a.strip()} or None
    run(args.out, filt)


if __name__ == "__main__":
    main()
