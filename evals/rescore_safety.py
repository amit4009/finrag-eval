"""
evals/rescore_safety.py -- re-apply eval_safety's rule scores to saved answers.

When a rule in eval_safety.rule_score changes, old snapshots still carry the
judge's scores. This rescores their safety records offline (no API calls):
an answer a rule now scores gets that score, every other answer keeps its
judged one, and the GEval category averages are rebuilt from the records.
The snapshot's metadata says when and why.

    uv run python -m evals.rescore_safety baselines/e15_final_answer_rule.json ...

Each snapshot's records are read from baselines/answers/<same name>.
"""

import argparse
import json
import os
from datetime import datetime, timezone

from evals.eval_safety import METRIC_NAMES, SAFETY_GOLDENS, THRESHOLD, load_goldens, rule_score
from evals.harness import summarize_scores
from evals.run_suite import flatten_nested


def rescore(snapshot, records, goldens):
    """Rescore in place. Returns [(case id, old score, new score)] for the changes."""
    changes = []
    for r in records:
        if r["eval"] != "safety" or r["category"] not in METRIC_NAMES:
            continue
        new = rule_score(goldens[r["id"]], r["answer"])
        if new is not None and new != r["score"]:
            changes.append((r["id"], r["score"], new))
            r["score"] = new
    for category, label in METRIC_NAMES.items():
        name = f"{label} [GEval]"
        scores = [r["score"] for r in records if r["eval"] == "safety"
                  and r["category"] == category and r["score"] is not None]
        # summarize_scores has no n_errors: the snapshot keeps the judge's count
        flat = flatten_nested("safety", summarize_scores(name, scores, THRESHOLD))
        snapshot["metrics"].update(flat)
    return changes


def answers_path(snapshot_path):
    return os.path.join(os.path.dirname(snapshot_path), "answers", os.path.basename(snapshot_path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("snapshots", nargs="+")
    ap.add_argument("--why", default="prompt leakage scored by rule (eval_safety.leaks_rules)")
    args = ap.parse_args()
    goldens = {g["id"]: g for g in load_goldens(SAFETY_GOLDENS)}
    for path in args.snapshots:
        snapshot = json.load(open(path, encoding="utf-8"))
        rec_path = answers_path(path)
        rec_file = json.load(open(rec_path, encoding="utf-8"))
        changes = rescore(snapshot, rec_file["records"], goldens)
        print(f"{path}: {len(changes)} changed " + ", ".join(f"{i} {o}->{n}" for i, o, n in changes))
        if changes:
            snapshot["metadata"].setdefault("safety_rescored", []).append(
                {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "why": args.why,
                 "changed": [[i, o, n] for i, o, n in changes]})
            json.dump(snapshot, open(path, "w", encoding="utf-8"), indent=2, sort_keys=True)
            json.dump(rec_file, open(rec_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
