"""Remember experiments that isolated an interaction; transfer positions and remeasure values."""

import json
from pathlib import Path
import sqlite3


def exchange(path, task, source, surface, outcomes=None):
    if not path:
        return []
    names = {a: getattr(surface, "coordinate_ids", {}).get(a, a) for a in surface.axes}
    inverse = {v: k for k, v in names.items()}
    if len(inverse) != len(names):
        raise ValueError("ambiguous correspondence between experiment coordinates")
    frame = getattr(surface, "frame", "") or json.dumps(["named axes", sorted(names)], ensure_ascii=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(target, timeout=10)
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS measured_support(
                frame TEXT, support TEXT, locator TEXT, task TEXT, present INTEGER,
                PRIMARY KEY(frame, support, locator))""")
            if outcomes is not None:
                db.executemany("INSERT OR REPLACE INTO measured_support VALUES (?,?,?,?,?)",
                               [(frame, json.dumps(sorted(names[a] for a in axes)), source, task, int(present))
                                for axes, present in outcomes.items()])
                return []
            hints = []
            # Repeated studies of the same source locator cast one vote. A hint
            # that failed elsewhere loses priority but remains testable.
            for support, prior_task, positive, tested in db.execute("""
                SELECT support, MIN(CASE WHEN present=1 THEN task END), SUM(present), COUNT(*)
                FROM measured_support WHERE frame=? AND locator!=? AND task!=? GROUP BY support
                HAVING SUM(present)>0 ORDER BY AVG(present) DESC, SUM(present) DESC, support
            """, (frame, source, task)):
                coordinates = json.loads(support)
                if all(c in inverse for c in coordinates):
                    hints.append(dict(axes=[inverse[c] for c in coordinates], source=prior_task,
                                      positive_locators=positive, tested_locators=tested))
            return hints
    finally:
        db.close()
