"""Freeze a measured multi-block scale for replay before any independent panel was opened."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def select(request, report, next_id):
    from atlas_runtime.cooperative_catalog import components
    from atlas_runtime.cooperative_lineage import digest
    from atlas_runtime.loop_weight_edit import choose_programs

    study = request["internal"]
    src = study["campaign"]["recalibrate"]
    rounds = report["rounds"]
    if (
        report["status"] != "no_candidate"
        or report["audit"] is not None
        or len(rounds) != 1
        or "gate" in rounds[0]
        or rounds[0]["selected"] is not None
    ):
        raise ValueError(
            "reuse of these panels requires one completed calibration with unopened audit and gate"
        )
    if (
        report["campaign"]["study_digest"] != digest(study)
        or report["base_digest"] != report["final_model_digest"]
        or rounds[0]["source_model"] != src["model_digest"]
        or rounds[0]["source_patch"] != src["patch"]["id"]
    ):
        raise ValueError("request, model identity and calibration report do not match")
    seed = report["campaign"]["starting_guard"]
    trials = rounds[0]["trials"]
    arms = [
        (t["id"], t["regions"], t["scale"], t["validation"])
        for t in trials
        if (
            t["known_guard"]["max_final_drift"] <= study["max_final_drift"]
            and t["known_guard"]["first_gap"] <= seed["first_gap"]
        )
    ]
    samples = [
        SimpleNamespace(id=c["id"]) for c in report["contexts"] if c["split"] == "validation"
    ]
    with components() as invoke:
        decision = choose_programs(
            invoke, "validation", samples, report["initial_validation"], arms, study
        )
    if decision["selected"] is None:
        raise ValueError("no measured scale passed both calibration and known protection")
    chosen = next(t for t in trials if t["id"] == decision["selected"])
    scale = dict(fraction=chosen["scale"], state_digest=chosen["state"])
    campaign = dict(study["campaign"], recalibrate=dict(src, measured_scale=scale))
    result = dict(request, id=next_id, internal=dict(study, campaign=campaign))
    receipt = dict(
        feasible=[a[0] for a in arms],
        selection=decision,
        candidate_state=chosen["state"],
        fraction=chosen["scale"],
        unopened_round_and_terminal=True,
    )
    return result, receipt


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "report", "id", "out", "receipt"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    report_bytes = Path(args.report).read_bytes()
    result, receipt = select(
        json.loads(Path(args.request).read_bytes()), json.loads(report_bytes), args.id
    )
    receipt["source_report_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    written = []
    try:
        for path, value in ((Path(args.out), result), (Path(args.receipt), receipt)):
            with path.open("x", encoding="utf8") as f:
                written.append(path)
                json.dump(value, f, ensure_ascii=False, indent=2)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
