"""Declared concept relations over the goal vocabulary of installed operations.

The table maps one concept id to the surface forms that name it in the languages the
catalog publishes goals in: Latin tokens match as whole words, CJK surfaces match as
substrings of two characters or more. concepts() reports which concepts a text names
and through which surface, unknown_units() reports the content units no entry covers.
A similarity verdict that rests on this table is computable when the question is
inside the declared vocabulary; a question outside it is undetermined, never a zero
score. The table is a declared evidence field: it is registered in the Rust contract
registry as `atlas.goal_relations/1`, and this module checks it against the generated
schema when it is imported.
"""
import json
import os
import re
import unicodedata

from .contract.generated import schema_id

#: Kind the Rust registry files this table under.
RELATION_KIND = "goal_relations"

#: Contract id of the relation table, reported with every similarity verdict.
#: The single source is the Rust registry (`atlas schema --list` -> generated table):
#: this used to be a hand-written literal that no registry knew about, which is exactly
#: the second contract source PY-7 forbids.
RELATION_SCHEMA = schema_id(RELATION_KIND)

#: Concept id -> surface forms. Latin forms are whole words; CJK forms are substrings.
RELATIONS = {
    "measure": ("measure", "measures", "measured", "compute", "computes", "calculate",
                "evaluate", "quantify", "determine", "测量", "计算", "量化", "评估", "测定"),
    "difference": ("difference", "differences", "gap", "gaps", "distance", "distances",
                   "delta", "divergence", "差值", "差异", "距离", "间距"),
    "name": ("name", "names", "named", "label", "labels", "identifier", "identifiers",
             "名称", "名字", "标签", "命名"),
    "unregistered": ("unregistered", "unknown", "unlisted", "unmapped",
                     "未注册", "未登记", "未知", "未入册"),
    "attention": ("attention", "attentions", "注意力"),
    "cache": ("cache", "caches", "cached", "kv", "kvcache", "缓存"),
    "bound": ("bound", "bounds", "bounded", "上界", "边界", "上下界"),
    "error": ("error", "errors", "误差", "错误"),
    "observe": ("observe", "observes", "observed", "observation", "observations", "capture",
                "captures", "record", "records", "观测", "观察", "取证", "采集", "记录"),
    "edit": ("edit", "edits", "edited", "patch", "patches", "patched", "modify", "modifies",
             "rewrite", "rewrites", "编辑", "修改", "改写", "补丁"),
    "quantize": ("quantize", "quantizes", "quantized", "quantization", "量化", "定点"),
    "layer": ("layer", "layers", "层级"),
    "head": ("head", "heads", "注意力头"),
    "token": ("token", "tokens", "词元", "记号"),
    "weight": ("weight", "weights", "权重"),
    "forward": ("forward", "forwards", "前向"),
    "session": ("session", "sessions", "会话"),
    "checkpoint": ("checkpoint", "checkpoints", "检查点"),
    "prune": ("prune", "prunes", "pruned", "pruning", "剪枝"),
    "sparsity": ("sparsity", "sparse", "稀疏"),
    "expert": ("expert", "experts", "mixture", "mixtures", "moe", "专家", "混合"),
    "route": ("route", "routes", "routing", "路由"),
    "mask": ("mask", "masks", "masked", "masking", "掩码", "遮蔽"),
    "margin": ("margin", "margins", "裕度", "间隔"),
    "rank": ("rank", "ranks", "秩次"),
    "matrix": ("matrix", "matrices", "矩阵"),
    "spectrum": ("spectrum", "spectra", "spectral", "频谱", "谱系"),
    "readout": ("readout", "readouts", "读出"),
    "calibrate": ("calibrate", "calibrated", "calibration", "校准", "标定"),
    "robust": ("robust", "robustness", "稳健", "鲁棒"),
    "recipe": ("recipe", "recipes", "配方"),
    "loss": ("loss", "losses", "损失"),
    "cost": ("cost", "costs", "成本", "开销"),
    "fixture": ("fixture", "fixtures", "夹具"),
    "operator": ("operator", "operators", "算子"),
    "result": ("result", "results", "结果"),
    "study": ("study", "studies", "研究", "调研"),
    "plan": ("plan", "plans", "planning", "计划", "规划"),
    "train": ("train", "trains", "training", "trained", "训练"),
    "distill": ("distill", "distillation", "蒸馏"),
    "bitwidth": ("bitwidth", "bits", "bit", "位宽", "比特"),
}

#: Latin words that carry no retrieval content.
STOPWORDS = {"the", "and", "for", "with", "that", "this", "are", "was", "has", "have",
             "from", "into", "its", "per", "between", "among", "over", "under", "about",
             "than", "then", "them", "they", "there", "here", "which", "what", "when",
             "where", "how", "why", "who", "all", "any", "each", "one", "two", "not",
             "but", "also", "can", "may", "will", "would", "should", "could", "does",
             "did", "done", "use", "using", "used", "give", "gives", "show", "shows"}

#: CJK function characters that carry no retrieval content.
PARTICLES = set("的了与和之以在于对把被从向为而就也都并或及其此该这那是要有")

_LATIN = re.compile(r"[a-z0-9_]+")


def normalize(text):
    """Case-folded, whitespace-collapsed form shared by every similarity level."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().strip(" \t\n?？。!.！").split())


def _latin(text):
    return {word for word in _LATIN.findall(text) if len(word) > 2 and word not in STOPWORDS}


def _cjk(text):
    return {char for char in text if "\u4e00" <= char <= "\u9fff"}


def _surfaces():
    latin, cjk = {}, {}
    for concept, forms in RELATIONS.items():
        for form in forms:
            if form.isascii():
                latin.setdefault(form, concept)
            else:
                cjk.setdefault(form, concept)
    return latin, cjk


_LATIN_SURFACE, _CJK_SURFACE = _surfaces()


def concepts(text):
    """Concept id -> the surface that names it in this text."""
    normal = normalize(text)
    words = _latin(normal)
    found = {}
    for word in sorted(words):
        concept = _LATIN_SURFACE.get(word)
        if concept is not None:
            found.setdefault(concept, word)
    for concept, forms in RELATIONS.items():
        if concept in found:
            continue
        for form in forms:
            if not form.isascii() and form in normal:
                found[concept] = form
                break
    return found


def unknown_units(text):
    """Content units of a text that no declared surface covers."""
    normal = normalize(text)
    latin = sorted({word for word in _latin(normal) if word not in _LATIN_SURFACE})
    covered = {char for form in _CJK_SURFACE for char in form}
    cjk = sorted({char for char in _cjk(normal) if char not in covered and char not in PARTICLES})
    return {"latin": latin, "cjk": cjk}


def surface_count():
    """Number of declared surfaces, reported as table provenance."""
    return {"concepts": len(RELATIONS), "surfaces": len(_LATIN_SURFACE) + len(_CJK_SURFACE)}

# -------------------------------------------------------------------------- shape
#: The generated schema of this kind. Why not `from .schema import load_schema`: that
#: layer pulls `jsonschema` for field-level validation (measured at ~1.9 s cold and warm
#: on this host), while this table is checked once, at import time. Reading the single
#: generated file keeps the rule where it is declared: the Rust type.
_SHAPE_FILE = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "schemas",
    "atlas.%s.schema.json" % RELATION_KIND))


def relations_document(table=None):
    """The declared table in the registered artifact shape (one row per concept)."""
    rows = [{"concept": concept, "surfaces": list(forms)}
            for concept, forms in (RELATIONS if table is None else table).items()]
    return {"schema": RELATION_SCHEMA, "relations": rows}


def _shape_constraints():
    """Surface constraints read from the Rust-generated schema (no copy of the rule here)."""
    try:
        with open(_SHAPE_FILE, encoding="utf-8") as handle:
            shape = json.load(handle)
        row = shape["definitions"]["GoalRelation"]
        surfaces = row["properties"]["surfaces"]
        items = surfaces["items"]
        return {
            "rows": shape["properties"]["relations"]["minItems"],
            "surfaces": surfaces["minItems"],
            "length": items["minLength"],
            "pattern": re.compile(items["pattern"]),
            "root_keys": set(shape["required"]),
            "row_keys": set(row["required"]),
        }
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            "cannot read the registered surface constraints from %s (%s); run "
            "`atlas schema --all --out schemas`" % (_SHAPE_FILE, error))


def validate_relations(table=None):
    """Problems of a relation table against the registered shape (empty = passes).

    Reports, in this order: artifact keys or contract id that differ from the registered
    ones, a table below the registered row minimum, rows that are not a concept id plus a
    surface list, an empty surface list, a non-string surface, a duplicate concept id, a
    surface that is neither a whole Latin token nor a CJK substring of two characters or
    more. Thresholds and the surface pattern come from
    `schemas/atlas.goal_relations.schema.json` (generated from the Rust type), so Python
    keeps no second copy of the rule.

    A surface form named by two concepts is *not* a shape violation: the reader keeps the
    first declaration by design (see surface_conflicts).
    """
    if table is not None and not hasattr(table, "items"):
        return ["relation table is a %s, not a concept -> surfaces mapping"
                % type(table).__name__]
    limits = _shape_constraints()
    document = relations_document(table)
    problems = []
    if set(document) != limits["root_keys"]:
        problems.append("artifact keys %r != registered required %r"
                        % (sorted(document), sorted(limits["root_keys"])))
    if document["schema"] != RELATION_SCHEMA:
        problems.append("artifact schema %r != registered id %r"
                        % (document["schema"], RELATION_SCHEMA))
    rows = document["relations"]
    if len(rows) < limits["rows"]:
        problems.append("table has %d rows, registered minimum is %d"
                        % (len(rows), limits["rows"]))
    seen = set()
    for index, row in enumerate(rows):
        concept, forms = row["concept"], row["surfaces"]
        if set(row) != limits["row_keys"]:
            problems.append("row %d keys %r != registered required %r"
                            % (index, sorted(row), sorted(limits["row_keys"])))
        if not isinstance(concept, str) or not concept:
            problems.append("row %d concept %r is not a non-empty string" % (index, concept))
            continue
        if concept in seen:
            problems.append("concept %r is declared twice (row %d)" % (concept, index))
        seen.add(concept)
        if not forms:
            problems.append("concept %r has an empty surface list" % concept)
            continue
        if len(forms) < limits["surfaces"]:
            problems.append("concept %r has %d surfaces, registered minimum is %d"
                            % (concept, len(forms), limits["surfaces"]))
        for form in forms:
            if not isinstance(form, str):
                problems.append("concept %r has a non-string surface %r" % (concept, form))
                continue
            if len(form) < limits["length"] or not limits["pattern"].fullmatch(form):
                problems.append(
                    "concept %r has surface %r, which is neither a whole Latin token nor "
                    "a CJK substring of %d characters or more"
                    % (concept, form, limits["length"]))
    return problems


def surface_conflicts(table=None):
    """Surfaces declared by more than one concept (the reader keeps the first one).

    Not a shape violation: `_surfaces()` assigns by first declaration, so a later claim
    never wins. Reported so a collision is visible instead of silent.
    """
    owners = {}
    for concept, forms in (RELATIONS if table is None else table).items():
        for form in forms:
            owners.setdefault(form, []).append(concept)
    return {form: who for form, who in owners.items() if len(who) > 1}


#: The table is a declared evidence field reported with every verdict: an invalid one
#: must not reach a reader, so it is checked when this module is imported.
_RELATION_PROBLEMS = validate_relations()

if _RELATION_PROBLEMS:
    raise RuntimeError("the goal relation table does not match %s:\n- %s"
                       % (RELATION_SCHEMA, "\n- ".join(_RELATION_PROBLEMS)))
