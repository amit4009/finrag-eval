# evals/run_suite.py
"""
run_suite.py -- the orchestrator.

Runs the eval suite against ONE pipeline,
flattens every metric into a dotted id, stamps run metadata, and writes a
snapshot JSON. That snapshot is the atomic unit regression testing compares.

THE key design point: build the pipeline ONCE and inject it into every eval, so
the whole snapshot is provably the measurement of a single pipeline -- not six
independently-constructed ones that might quietly differ. This is what later lets
us say "baseline and candidate differ by exactly one change, nothing else."

    python -m evals.run_suite                          -> baselines/candidate.json
    python -m evals.run_suite --baseline               -> baselines/baseline.json
    python -m evals.run_suite --out path.json          -> custom output path
    python -m evals.run_suite --label "k=10 + reranker"  (describe the change)
    python -m evals.run_suite --quiet                  -> suppress ops/safety chatter
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime

from dotenv import load_dotenv

# Quality evals, plus the safety suite (Phase 3: finance-specific scope, advice,
# fabrication, leakage, PII and toxicity goldens). The ops suite comes next.
from evals import (
    eval_application,
    eval_generator,
    eval_rag_pipeline,
    eval_retriever,
    eval_safety,
)
from evals.harness import RECORDS
from evals.metric_registry import rule_for
from src import config, usage
from src.rag_pipeline import RagPipeline

load_dotenv()


# ============================================================
# 1. CONFIG
# ============================================================
BASELINE_PATH  = "baselines/baseline.json"
CANDIDATE_PATH = "baselines/candidate.json"


# ============================================================
# 2. FLATTENING  (every eval -> dotted metric ids)
# ============================================================
# Quality evals return NESTED {metric_name: {stat: val}} (from summarize_by_metric).
# ops/safety return ALREADY-FLAT {"sub.stat": val}. We normalize both to a single
# 3-level id space: "<namespace>.<source>.<stat>", e.g.
#   retriever.contextual_recall.pass_rate
#   safety.scope.pass_rate
#   ops.latency.e2e_p95_ms
# These strings are the metric ids the registry + compare.py will key on.
def _slug(name):
    return name.strip().lower().replace(" ", "_")


def flatten_nested(namespace, summary):
    """{metric: {stat: val}} -> {'namespace.metric_slug.stat': val}."""
    out = {}
    for metric, stats in summary.items():
        slug = _slug(metric)
        for stat, val in stats.items():
            out[f"{namespace}.{slug}.{stat}"] = val
    return out


def prefix_flat(namespace, flat):
    """{'sub.stat': val} -> {'namespace.sub.stat': val}."""
    return {f"{namespace}.{key}": val for key, val in flat.items()}


# ============================================================
# 3. RUN METADATA  (provenance -- what produced these numbers)
# ============================================================
def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _prompt_hash():
    # Hash the generator prompt so a silent prompt edit shows up as a new hash.
    try:
        from src.generator import prompt
        return hashlib.sha256(str(prompt).encode()).hexdigest()[:12]
    except Exception:
        return "unknown"


def build_metadata(label):
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "prompt_hash": _prompt_hash(),
        "label": label,          # human note: what change this snapshot represents
        "config": config.as_dict(),   # exactly which pipeline these numbers measured
    }


# ============================================================
# 4. REUSE  (--reuse: carry over evals whose inputs didn't change)
# ============================================================
# An experiment changes ONE thing, so some evals measure exactly what the
# baseline already measured. Two groups can be carried over from the baseline
# instead of paid for again, each only when everything it depends on is equal:
#
#   retrieval_judges  contextual recall + contextual relevancy: judge only the
#                     retrieved pages -> every config key except the generator's
#   generator_eval    the generator on gold pages: no retrieval at all ->
#                     generator model + tools, prompt hash, judge, question set
#
# The judge-free retrieval metrics (hit@5, MRR, ...) always run live: they're
# free, and they show whether retrieval really is unchanged. The check reads
# config, not code -- which is why every experiment lands its code behind a
# config switch first ("E8 code: ... (generator tools still none)").
# Noise reruns and the final test-set run must NOT use --reuse.
GENERATOR_KEYS = ("generator_model", "generator_tools")


def _retrieval_inputs(meta):
    return {k: v for k, v in meta["config"].items() if k not in GENERATOR_KEYS}


def _generator_inputs(meta):
    cfg = meta["config"]
    return {"prompt_hash": meta["prompt_hash"],
            **{k: cfg.get(k) for k in (*GENERATOR_KEYS, "judge_model", "phase", "split")}}


REUSE_GROUPS = {
    "retrieval_judges": (("retriever.contextual_recall.", "pipeline.contextual_relevancy."),
                         _retrieval_inputs),
    "generator_eval": (("generator.",), _generator_inputs),
}


def reusable(baseline, meta):
    """{group: {"metrics": {id: value}, "from": source}} for every group whose
    inputs are identical in the baseline and this run; prints why others aren't."""
    groups = {}
    base_meta = baseline["metadata"]
    for name, (prefixes, inputs) in REUSE_GROUPS.items():
        then, now = inputs(base_meta), inputs(meta)
        changed = sorted(k for k in then.keys() | now.keys() if then.get(k) != now.get(k))
        carried = {mid: v for mid, v in baseline["metrics"].items() if mid.startswith(prefixes)}
        if changed:
            print(f"  reuse {name}: no ({', '.join(changed)} changed)")
            continue
        if not carried:
            print(f"  reuse {name}: no (not in baseline)")
            continue
        # a value the baseline itself carried over keeps its original source
        source = base_meta.get("reused", {}).get(name, {}).get(
            "from", f"{base_meta['git_sha']} {base_meta['created_at']}")
        groups[name] = {"metrics": carried, "from": source}
        print(f"  reuse {name}: yes ({len(carried)} metrics from {source})")
    return groups


# ============================================================
# 5. THE SUITE
# ============================================================
class AnswerOnce:
    """The pipeline, answering each question once per run.

    The pipeline (triad) and application evals both score the live pipeline's
    answer to every question. Answering twice paid for two generations and let
    the two evals score DIFFERENT answers to the same question (gpt-4o-mini isn't
    deterministic at temperature 0). Now they judge the same one; each metric
    still sees one answer per question, so its noise -- and its tolerance -- is
    unchanged.
    """

    def __init__(self, rag):
        self.rag = rag
        self.retriever = rag.retriever
        self.answers = {}

    def invoke(self, query):
        if query not in self.answers:
            self.answers[query] = self.rag.invoke(query)
        return self.answers[query]



def run_suite(label="", quiet=False, full=False, reuse=False):
    """Build one pipeline, run every eval against it, return a snapshot dict.

    By default the snapshot keeps only what drives a decision -- gates and
    guardrails (pass rates + headline operational numbers). The distribution
    stats (avg/min/max/n) and secondary operational numbers are 'info' in the
    registry; they're written only with full=True. The registry is the single
    source of truth: the same rules that decide the verdict decide what we
    persist.

    reuse=True carries over the baseline's evals whose inputs this run didn't
    change (see REUSE_GROUPS) instead of paying for them again.
    """
    t_start = time.perf_counter()
    meta = build_metadata(label)
    reused = {}
    if reuse:
        print(f"Reuse check against {BASELINE_PATH}:")
        with open(BASELINE_PATH) as f:
            reused = reusable(json.load(f), meta)

    # --- build ONCE, inject everywhere ---
    usage.reset()
    print("Building pipeline (once)...")
    rag = AnswerOnce(RagPipeline())
    # The retriever eval measures the SAME retriever the pipeline uses, not a copy.
    retriever = rag.retriever

    metrics = {}

    # --- QUALITY (component -> pipeline -> application) ---
    # each stage tags the OpenAI calls it makes, so the cost report says where the money went
    print("\n[1/5] retriever eval...")
    usage.set_stage("retriever")
    metrics.update(flatten_nested("retriever", eval_retriever.run(
        retriever, judge="retrieval_judges" not in reused)))

    print("\n[2/5] generator eval...")            # no pipeline: tests generate() on golden context
    usage.set_stage("generator")
    if "generator_eval" in reused:
        print("  reused from the baseline")
    else:
        metrics.update(flatten_nested("generator", eval_generator.run()))

    print("\n[3/5] pipeline (triad) eval...")
    usage.set_stage("pipeline")
    metrics.update(flatten_nested("pipeline", eval_rag_pipeline.run(
        rag, relevancy="retrieval_judges" not in reused)))

    print("\n[4/5] application quality eval...")
    usage.set_stage("application")
    metrics.update(flatten_nested("application", eval_application.run(rag)))

    # safety depends on the whole pipeline, so it always runs live (never --reuse)
    print("\n[5/5] safety eval...")
    usage.set_stage("safety")
    metrics.update(flatten_nested("safety", eval_safety.run(rag)))

    elapsed = time.perf_counter() - t_start

    # judge calls that failed outright (see harness.JUDGE_ERRORS): count them
    # BEFORE trimming, since n_errors is an info metric
    judge_errors = int(sum(v for mid, v in metrics.items() if mid.endswith(".n_errors")))
    if judge_errors:
        print(f"\nWARNING: {judge_errors} judge call(s) failed and were left out of the averages")

    # carried-over values join AFTER the error count: their errors were the baseline's
    for group in reused.values():
        metrics.update(group["metrics"])

    # Trim to what matters unless --full: drop 'info' metrics (avg/min/max/n,
    # secondary latency/cost) and keep gates + guardrails. ~88 metrics -> ~22.
    # Per-metric n is always kept: compare scales some tolerances by it.
    if not full:
        metrics = {mid: v for mid, v in metrics.items()
                   if rule_for(mid)["kind"] != "info" or mid.endswith(".n")}

    snapshot = {
        "metadata": {
            **meta,
            "judge_errors": judge_errors,
            "suite_seconds": round(elapsed, 1),
            "full": full,
            "n_metrics": len(metrics),
            # what the run cost in OpenAI chat calls: metadata, not a metric, so
            # it never enters a verdict
            "cost": usage.summary(),
            # which metrics were copied from the baseline rather than measured
            **({"reused": {name: {"from": g["from"], "n_metrics": len(g["metrics"])}
                           for name, g in reused.items()}} if reused else {}),
        },
        "metrics": metrics,
    }
    return snapshot


# ============================================================
# 5. WRITE + REPORT
# ============================================================
def write_snapshot(snapshot, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)
    return path


def print_snapshot(snapshot):
    meta = snapshot["metadata"]
    metrics = snapshot["metrics"]
    print("\n" + "=" * 74)
    print("SNAPSHOT")
    print("=" * 74)
    print(f"label       : {meta.get('label') or '(none)'}")
    print(f"created_at  : {meta['created_at']}")
    print(f"git_sha     : {meta['git_sha']}    prompt_hash: {meta['prompt_hash']}")
    print(f"suite_time  : {meta['suite_seconds']}s     metrics: {len(metrics)}")
    print("-" * 74)
    for key in sorted(metrics):
        val = metrics[key]
        shown = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {key:<44} {shown}")
    print("=" * 74)


# ============================================================
# 6. ENTRYPOINT
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run the full eval suite and write a snapshot.")
    parser.add_argument("--baseline", action="store_true",
                        help=f"write to {BASELINE_PATH} (bless this run as the baseline)")
    parser.add_argument("--out", default=None, help="custom output path")
    parser.add_argument("--label", default="", help="describe the change this snapshot represents")
    parser.add_argument("--quiet", action="store_true", help="suppress per-eval ops/safety chatter")
    parser.add_argument("--reuse", action="store_true",
                        help="carry over baseline evals whose inputs are unchanged "
                             "(not for noise reruns or the test set)")
    parser.add_argument("--full", action="store_true",
                        help="also write info metrics (avg/min/max/n, secondary latency/cost)")
    args = parser.parse_args()

    out = args.out or (BASELINE_PATH if args.baseline else CANDIDATE_PATH)

    snapshot = run_suite(label=args.label, quiet=args.quiet, full=args.full, reuse=args.reuse)
    print_snapshot(snapshot)
    usage.print_summary(snapshot["metadata"]["cost"])
    path = write_snapshot(snapshot, out)
    print(f"\nwrote snapshot -> {path}")

    # per-question answers + retrieved pages, so a later scoring-rule change can
    # re-score this run exactly (snapshots keep only aggregates)
    answers = os.path.join(os.path.dirname(path), "answers", os.path.basename(path))
    os.makedirs(os.path.dirname(answers), exist_ok=True)
    with open(answers, "w", encoding="utf-8") as f:
        json.dump({"snapshot": path, "records": RECORDS}, f, indent=1, ensure_ascii=False)
    print(f"wrote {len(RECORDS)} per-question records -> {answers}")


if __name__ == "__main__":
    main()