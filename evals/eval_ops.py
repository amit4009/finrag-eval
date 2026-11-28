"""
evals/eval_ops.py -- can the pipeline run quickly, cheaply and without failing?

The tutorial measured these with separate benchmark calls. Here they come for
free from the run itself: run_suite times every live pipeline answer and logs
every OpenAI call, so this eval makes no API calls at all.

  LATENCY      percentiles over the dev questions' live answers (the pipeline
               stage): end-to-end, plus retrieval (filters + vector search +
               LLM rerank) and generation. Single-user and sequential, as the
               suite runs -- not a load test. The tail (p95), not the mean,
               is what a user waits for.
  COST         serving cost per query: the reranker and generator calls that
               answering needs, over every live query. Judge calls and the
               gold-page generator eval are evaluation cost, not serving cost.
               Query embeddings are left out (well under a cent per run).
  RELIABILITY  error_rate: % of live queries whose reranker call failed and
               fell back to vector order -- the answer still comes back, but
               worse. judge_error_rate (info): judge calls that failed.

In the registry, e2e p95 latency, cost per query and error rate are
guardrails; the rest is info.
"""

import math

from src import usage

# what a month of traffic costs at this volume (info)
QUERIES_PER_DAY = 1000


def percentile(values, p):
    """Linear interpolation, the same as numpy.percentile."""
    s = sorted(v for v in values if not math.isnan(v))
    if not s:
        return float("nan")
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)


def latency(timings):
    """{latency stat: ms} over a list of RagPipeline timings_ms dicts."""
    out = {"n": len(timings)}
    for part in ("total", "retrieval", "generation"):
        values = [t[part] for t in timings]
        name = "e2e" if part == "total" else part
        for p in (50, 95, 99):
            out[f"{name}_p{p}_ms"] = percentile(values, p)
    return out


def serving_cost(totals, n_queries):
    """Reranker + generator dollars per live query, from usage.TOTALS (unrounded:
    summary() rounds each row to 4 decimals). The "generator" stage is the
    gold-page eval: evaluation, not serving."""
    usd = sum(t["usd"] for (stage, role, _), t in totals.items()
              if role == "reranker" or (role == "generator" and stage != "generator"))
    per_query = usd / n_queries if n_queries else float("nan")
    return {"cost_per_query_usd": per_query,
            "monthly_usd_at_1000_per_day": per_query * QUERIES_PER_DAY * 30,
            "serving_usd": usd, "n_queries": n_queries}


def run(answers, dev_questions, rerank_failures, judge_errors, judge_calls):
    """Flat {"latency.*", "cost.*", "reliability.*"} metrics.

    answers          AnswerOnce.answers: {query: RagPipeline result}, every live query
    dev_questions    the questions whose latency counts (the pipeline stage's)
    rerank_failures  LLM rerank calls that fell back to vector order
    judge_errors     judge calls that failed, judge_calls all judge calls
    """
    timings = [answers[q]["timings_ms"] for q in dev_questions
               if q in answers and "timings_ms" in answers[q]]
    n_live = len(answers)
    metrics = {f"latency.{k}": v for k, v in latency(timings).items()}
    metrics.update({f"cost.{k}": v
                    for k, v in serving_cost(usage.TOTALS, n_live).items()})
    metrics["reliability.error_rate"] = 100 * rerank_failures / n_live if n_live else 0.0
    metrics["reliability.rerank_failures"] = rerank_failures
    metrics["reliability.judge_error_rate"] = (100 * judge_errors / judge_calls
                                               if judge_calls else 0.0)
    return metrics


def print_report(m):
    print("\n" + "=" * 70)
    print("OPS")
    print("=" * 70)
    print(f"  latency (n={m['latency.n']})   e2e p50 {m['latency.e2e_p50_ms']:,.0f} ms   "
          f"p95 {m['latency.e2e_p95_ms']:,.0f} ms   p99 {m['latency.e2e_p99_ms']:,.0f} ms")
    print(f"     p95 split    retrieval {m['latency.retrieval_p95_ms']:,.0f} ms   "
          f"generation {m['latency.generation_p95_ms']:,.0f} ms")
    print(f"  cost/query      ${m['cost.cost_per_query_usd']:.4f}   "
          f"(${m['cost.monthly_usd_at_1000_per_day']:,.0f}/month at {QUERIES_PER_DAY:,}/day)")
    print(f"  errors          {m['reliability.error_rate']:.1f}% of queries fell back "
          f"({m['reliability.rerank_failures']} rerank failures); "
          f"judge errors {m['reliability.judge_error_rate']:.2f}%")
    print("=" * 70)
