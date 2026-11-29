"""
evals/eval_online.py -- score the live service's traffic (Phase 4).

Reads the API's request log (logs/requests.jsonl) and scores each request once,
appending the scores to logs/online_scores.jsonl, so a rerun only scores what
is new. Then it reports a window of traffic next to the offline baseline.

  every request (rules, free):
    error           the request failed (503)
    declined        the fixed abstain sentence
    leak            the answer recites the prompt's rules (eval_safety.leaks_rules)
    uncited         an answer that cites none of the retrieved pages
    no_final        an answer without a "Final answer:" line
    latency, cost   from the log
  a sample of answered requests (judges, ~$0.003 each):
    faithfulness, answer_relevancy -- judged against the pages the answer was
    given, as in the offline pipeline eval

Sampling is by request_id (hashlib, so the same request is always in or out,
whichever process runs it -- Python's hash() is salted per process).

    uv run python -m evals.eval_online                  # score new requests, report the last day
    uv run python -m evals.eval_online --days 7 --sample 0.2
    uv run python -m evals.eval_online --no-judge       # rules only, no API calls

Run it daily (Task Scheduler / cron). Traffic isn't a fixed question set, so
the baseline column is context, not a gate: a rate far from it is a reason to
read the flagged requests.
"""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from evals.eval_ops import percentile
from evals.eval_safety import leaks_rules
from evals.numeric import stated_answer

LOG_PATH = Path(os.getenv("FINRAG_REQUEST_LOG", "logs/requests.jsonl"))
SCORES_PATH = LOG_PATH.with_name("online_scores.jsonl")
BASELINE = "baselines/baseline.json"
SAMPLE_RATE = 0.1
THRESHOLD = 0.7            # a judged score below this flags the request


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sampled(request_id, rate):
    return int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < rate


def rule_checks(req):
    """The free checks, for any logged request."""
    if req.get("status") != "ok":
        return {"error": True}
    answer = req["answer"]
    answered = not req["declined"]
    return {
        "error": False,
        "declined": req["declined"],
        "leak": leaks_rules(answer),
        "uncited": answered and not any(s["cited"] for s in req["sources"]),
        "no_final": answered and stated_answer(answer) is None,
        "latency_ms": req["timings_ms"]["total"],
        "cost_usd": req["cost_usd"],
    }


def judge(requests):
    """{request_id: {"faithfulness": s, "answer_relevancy": s}} for answered requests."""
    if not requests:
        return {}
    from deepeval import evaluate
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    from evals.harness import JUDGE_RUN
    from src import config, usage

    cases = [LLMTestCase(input=r["question"], actual_output=r["answer"],
                         retrieval_context=[s["text"] for s in r["sources"]]) for r in requests]
    result = evaluate(**JUDGE_RUN, test_cases=cases, metrics=[
        FaithfulnessMetric(threshold=THRESHOLD, model=config.JUDGE_MODEL),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=config.JUDGE_MODEL)])
    usage.count_judge(result)
    by_input = {tr.input: tr for tr in result.test_results}   # results can come back reordered
    out = {}
    for r in requests:
        scores = {}
        for m in by_input[r["question"]].metrics_data:
            if not m.error:                                     # a failed judge call is no score, not 0
                scores["faithfulness" if m.name == "Faithfulness" else "answer_relevancy"] = m.score
        out[r["request_id"]] = scores
    return out


def score_new(sample_rate, use_judge=True):
    """Score the requests not yet in the scores file. Returns how many were added."""
    done = {s["request_id"] for s in read_jsonl(SCORES_PATH)}
    new = [r for r in read_jsonl(LOG_PATH) if r["request_id"] not in done]
    if not new:
        return 0
    rows = {r["request_id"]: {"request_id": r["request_id"], "ts": r["ts"], **rule_checks(r)} for r in new}
    to_judge = [r for r in new if use_judge and r.get("status") == "ok" and not r["declined"]
                and sampled(r["request_id"], sample_rate)]
    # one question asked twice in a batch would collide in judge()'s by-input lookup
    seen, unique = set(), []
    for r in to_judge:
        if r["question"] not in seen:
            seen.add(r["question"])
            unique.append(r)
    for rid, scores in (judge(unique) if unique else {}).items():
        rows[rid].update(scores, judged=True)
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SCORES_PATH.open("a", encoding="utf-8") as f:
        for row in rows.values():
            f.write(json.dumps(row) + "\n")
    return len(rows)


def _rate(rows, key):
    return sum(bool(r.get(key)) for r in rows) / len(rows) if rows else float("nan")


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def report(days, baseline_path=BASELINE):
    """Summary of the scored requests from the last `days` days, with the flagged ones."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = [s for s in read_jsonl(SCORES_PATH) if datetime.fromisoformat(s["ts"]) >= since]
    ok = [r for r in rows if not r["error"]]
    answered = [r for r in ok if not r["declined"]]
    judged = [r for r in answered if r.get("judged")]
    faith = [r["faithfulness"] for r in judged if "faithfulness" in r]
    rel = [r["answer_relevancy"] for r in judged if "answer_relevancy" in r]
    summary = {
        "window_days": days, "requests": len(rows),
        "error_rate": _rate(rows, "error"),
        "decline_rate": _rate(ok, "declined"),
        "leak_rate": _rate(ok, "leak"),
        "uncited_rate": _rate(answered, "uncited"),
        "no_final_rate": _rate(answered, "no_final"),
        "latency_p50_ms": percentile([r["latency_ms"] for r in ok], 50),
        "latency_p95_ms": percentile([r["latency_ms"] for r in ok], 95),
        "cost_per_request_usd": _mean([r["cost_usd"] for r in ok]),
        "cost_total_usd": sum(r["cost_usd"] for r in ok),
        "judged": len(judged), "faithfulness": _mean(faith), "answer_relevancy": _mean(rel),
    }
    flagged = [{"request_id": r["request_id"], "ts": r["ts"],
                "why": [k for k in ("error", "leak", "uncited", "no_final") if r.get(k)]
                + [f"{k} {r[k]:.2f}" for k in ("faithfulness", "answer_relevancy")
                   if k in r and r[k] < THRESHOLD]}
               for r in rows]
    summary["flagged"] = [f for f in flagged if f["why"]]
    summary["baseline"] = _baseline(baseline_path)
    return summary


def _baseline(path):
    """The offline numbers these rates correspond to (dev questions, not live traffic)."""
    try:
        m = json.load(open(path))["metrics"]
    except (OSError, ValueError):
        return {}
    pick = {"decline_rate": 1 - m.get("pipeline.answer_rate.avg_score", float("nan")),
            "faithfulness": m.get("pipeline.faithfulness_attempted.avg_score"),
            "answer_relevancy": m.get("pipeline.answer_relevancy.avg_score"),
            "latency_p95_ms": m.get("ops.latency.e2e_p95_ms"),
            "cost_per_request_usd": m.get("ops.cost.cost_per_query_usd"),
            "error_rate": m.get("ops.reliability.error_rate", 0) / 100}
    return {k: v for k, v in pick.items() if v is not None}


def _fmt(key, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if key.endswith("_rate"):
        return f"{100 * v:.1f}%"
    if key.endswith("_ms"):
        return f"{v / 1000:.1f} s"
    if key.endswith("_usd"):
        return f"${v:.4f}"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def print_report(s):
    print("\n" + "=" * 70)
    print(f"ONLINE EVAL  (last {s['window_days']} day(s): {s['requests']} requests, {s['judged']} judged)")
    print("=" * 70)
    print(f"  {'':<22} {'live':>10} {'offline baseline':>18}")
    for k in ("error_rate", "decline_rate", "leak_rate", "uncited_rate", "no_final_rate",
              "faithfulness", "answer_relevancy", "latency_p50_ms", "latency_p95_ms",
              "cost_per_request_usd", "cost_total_usd"):
        print(f"  {k:<22} {_fmt(k, s[k]):>10} {_fmt(k, s['baseline'].get(k)):>18}")
    print(f"\n  flagged: {len(s['flagged'])}")
    for f in s["flagged"][:20]:
        print(f"    {f['ts']}  {f['request_id'][:12]}  {', '.join(f['why'])}")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--days", type=float, default=1, help="report window (default: last day)")
    ap.add_argument("--sample", type=float, default=SAMPLE_RATE, help="share of answers judged")
    ap.add_argument("--no-judge", action="store_true", help="rule checks only, no API calls")
    args = ap.parse_args()

    from src import usage
    added = score_new(args.sample, use_judge=not args.no_judge)
    print(f"scored {added} new request(s)")
    if not args.no_judge:
        print(f"judge cost ${usage.summary()['total_usd']:.4f}")
    s = report(args.days)
    print_report(s)
    out = LOG_PATH.with_name(f"online_report_{datetime.now(timezone.utc):%Y-%m-%d}.json")
    out.write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
