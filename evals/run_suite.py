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
    python -m evals.run_suite --out x.json --resume    -> continue an interrupted run
                                                          (same flags; see CHECKPOINTS)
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
# fabrication, leakage, PII and toxicity goldens), and ops numbers computed from
# the run itself (latency, serving cost, reliability).
from evals import (
    eval_application,
    eval_generator,
    eval_ops,
    eval_rag_pipeline,
    eval_retriever,
    eval_safety,
)
from evals.harness import RECORDS, load_phase_goldens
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
GENERATOR_KEYS = ("generator_model", "generator_reasoning", "generator_tools")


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
# 5. ANSWER ONCE  (pipeline and application judge the same answer)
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


# ============================================================
# 6. CHECKPOINTS  (--resume: a run that dies partway picks up where it stopped)
# ============================================================
# After each stage the suite writes what a resumed run needs to equal an
# uninterrupted one: the stage metrics and per-question records, the cost so
# far, the pipeline's answers (pipeline and application must judge the SAME
# answer) and the reranker's rankings (later stages must see the pages the
# retriever stage measured). A stage that dies keeps nothing: it reruns whole.
# A checkpoint only resumes the run it came from: same code, prompt, config,
# label and flags.
CHECKPOINT_DIR = "cache/checkpoints"      # gitignored


def checkpoint_path(out):
    return os.path.join(CHECKPOINT_DIR, os.path.basename(out))


def run_identity(meta, reuse, full):
    """What must match for a checkpoint to belong to this run."""
    return {"git_sha": meta["git_sha"], "prompt_hash": meta["prompt_hash"],
            "config": meta["config"], "label": meta["label"], "reuse": reuse, "full": full}


def load_checkpoint(path, identity):
    if not os.path.exists(path):
        print(f"No checkpoint at {path}: starting from the first stage.")
        return None
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    then = state["identity"]
    changed = sorted(k for k in then.keys() | identity.keys() if then.get(k) != identity.get(k))
    if changed:
        raise SystemExit(f"Checkpoint {path} is from a different run ({', '.join(changed)} changed). "
                         "Run without --resume to start over.")
    print(f"Resuming from {path}: {', '.join(state['done'])} already done.")
    return state


def save_checkpoint(path, state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(tmp, path)              # never leave a half-written checkpoint


def rerank_cache(retriever):
    """The LLM reranker's {(query, candidate ids): order}, as JSON-able rows, with
    the time each ranking took (so resumed runs still report full latency)."""
    rank_ms = getattr(retriever, "rank_ms", {})
    return [[q, list(ids), order, rank_ms.get((q, ids), 0.0)]
            for (q, ids), order in getattr(retriever, "cache", {}).items()]


def restore_rerank_cache(retriever, rows):
    if hasattr(retriever, "cache"):
        for q, ids, order, ms in rows:
            retriever.cache[(q, tuple(ids))] = order
            if hasattr(retriever, "rank_ms"):
                retriever.rank_ms[(q, tuple(ids))] = ms


def check_judges(stage, stage_metrics):
    """Raise if half or more of any metric's judge calls failed in this stage.

    Judge errors are otherwise tolerated (harness.JUDGE_ERRORS), which is right
    for the odd runaway call but wrong when the API itself stops answering --
    out of credits, say. Then the stage would "pass" with most scores missing.
    Raising keeps it out of the checkpoint, so --resume reruns it.
    """
    failing = [mid for mid, v in stage_metrics.items()
               if mid.endswith(".n_errors") and v
               and v >= stage_metrics.get(mid.removesuffix("n_errors") + "n", 0)]
    if failing:
        raise RuntimeError(f"{stage} stage: most judge calls failed ({', '.join(failing)}); "
                           "check the API (credits, rate limits), then rerun with --resume")



# ============================================================
# 7. THE SUITE
# ============================================================
def run_suite(label="", quiet=False, full=False, reuse=False, checkpoint=None, resume=False):
    """Build one pipeline, run every eval against it, return a snapshot dict.

    By default the snapshot keeps only what drives a decision -- gates and
    guardrails (pass rates + headline operational numbers). The distribution
    stats (avg/min/max/n) and secondary operational numbers are 'info' in the
    registry; they're written only with full=True. The registry is the single
    source of truth: the same rules that decide the verdict decide what we
    persist.

    reuse=True carries over the baseline's evals whose inputs this run didn't
    change (see REUSE_GROUPS) instead of paying for them again.

    checkpoint is a path written after every stage; resume=True first loads it
    and skips the stages it holds (see CHECKPOINTS).
    """
    t_start = time.perf_counter()
    meta = build_metadata(label)
    identity = run_identity(meta, reuse, full)
    state = load_checkpoint(checkpoint, identity) if (checkpoint and resume) else None

    reused = {}
    if state:
        reused = state["reused"]                 # the decision the interrupted run made
    elif reuse:
        print(f"Reuse check against {BASELINE_PATH}:")
        with open(BASELINE_PATH) as f:
            reused = reusable(json.load(f), meta)

    # --- build ONCE, inject everywhere ---
    usage.reset()
    print("Building pipeline (once)...")
    rag = AnswerOnce(RagPipeline())
    # The retriever eval measures the SAME retriever the pipeline uses, not a copy.
    retriever = rag.retriever

    metrics, done, prior_seconds, prior_rerank_failures = {}, [], 0.0, 0
    if state:
        metrics, done, prior_seconds = state["metrics"], state["done"], state["seconds"]
        RECORDS[:] = state["records"]
        usage.restore(state["usage"])
        rag.answers.update(state["answers"])
        restore_rerank_cache(retriever, state["rerank_cache"])
        prior_rerank_failures = state["rerank_failures"]
    resumed = list(done)

    # --- QUALITY (component -> pipeline -> application), then SAFETY ---
    # each stage tags the OpenAI calls it makes, so the cost report says where the money went
    def generator_stage():
        if "generator_eval" in reused:
            print("  reused from the baseline")
            return {}
        return flatten_nested("generator", eval_generator.run())

    stages = [
        ("retriever", "retriever eval", lambda: flatten_nested("retriever", eval_retriever.run(
            retriever, judge="retrieval_judges" not in reused))),
        # no pipeline: tests generate() on golden context
        ("generator", "generator eval", generator_stage),
        ("pipeline", "pipeline (triad) eval", lambda: flatten_nested("pipeline", eval_rag_pipeline.run(
            rag, relevancy="retrieval_judges" not in reused))),
        ("application", "application quality eval",
         lambda: flatten_nested("application", eval_application.run(rag))),
        # safety depends on the whole pipeline, so it always runs live (never --reuse)
        ("safety", "safety eval", lambda: flatten_nested("safety", eval_safety.run(rag))),
    ]
    for i, (name, title, run_stage) in enumerate(stages, 1):
        print(f"\n[{i}/{len(stages)}] {title}...")
        if name in done:
            print("  done in the checkpoint, skipped")
            continue
        usage.set_stage(name)
        stage_metrics = run_stage()
        check_judges(name, stage_metrics)
        metrics.update(stage_metrics)
        done.append(name)
        if checkpoint:
            save_checkpoint(checkpoint, {
                "identity": identity, "reused": reused, "done": done, "metrics": metrics,
                "seconds": prior_seconds + time.perf_counter() - t_start,
                "records": RECORDS, "usage": usage.state(), "answers": rag.answers,
                "rerank_cache": rerank_cache(retriever),
                "rerank_failures": prior_rerank_failures + getattr(retriever, "failures", 0),
            })

    elapsed = prior_seconds + time.perf_counter() - t_start

    # judge calls that failed outright (see harness.JUDGE_ERRORS): count them
    # BEFORE trimming, since n_errors is an info metric
    judge_errors = int(sum(v for mid, v in metrics.items() if mid.endswith(".n_errors")))
    if judge_errors:
        print(f"\nWARNING: {judge_errors} judge call(s) failed and were left out of the averages")

    # --- OPS: latency, cost, reliability, from what this run already did (no API calls) ---
    judge_calls = sum(r["calls"] for r in usage.summary()["rows"] if r["role"].startswith("judge:"))
    ops = eval_ops.run(
        rag.answers, [g["question"] for g in load_phase_goldens()],
        rerank_failures=prior_rerank_failures + getattr(retriever, "failures", 0),
        judge_errors=judge_errors, judge_calls=judge_calls)
    eval_ops.print_report(ops)
    metrics.update(prefix_flat("ops", ops))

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
            # stages taken from a checkpoint of an interrupted run (cost of the
            # stage that died is not in "cost": it was paid but kept nothing)
            **({"resumed": {"stages": resumed}} if resumed else {}),
        },
        "metrics": metrics,
    }
    return snapshot


# ============================================================
# 8. WRITE + REPORT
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
# 9. ENTRYPOINT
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
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run with the same flags from its checkpoint")
    args = parser.parse_args()

    out = args.out or (BASELINE_PATH if args.baseline else CANDIDATE_PATH)
    checkpoint = checkpoint_path(out)
    if os.path.exists(checkpoint) and not args.resume:
        print(f"Note: {checkpoint} exists from an interrupted run; starting over "
              "(it will be overwritten). Use --resume to continue it instead.")

    snapshot = run_suite(label=args.label, quiet=args.quiet, full=args.full, reuse=args.reuse,
                         checkpoint=checkpoint, resume=args.resume)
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

    if os.path.exists(checkpoint):            # the run is complete: nothing left to resume
        os.remove(checkpoint)


if __name__ == "__main__":
    main()