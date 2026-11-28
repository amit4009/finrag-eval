"""
src/usage.py -- token and dollar accounting for one run.

Every OpenAI chat call the suite makes is counted here, keyed by (stage, role):

  stage  -- which part of the suite made the call ("retriever", "generator",
            "pipeline", "application"); run_suite sets it before each eval
  role   -- what made it: "generator", "reranker", or "judge:<metric name>"

Generator and reranker calls go through LangChain, so a callback on their
ChatOpenAI objects reads each response's usage_metadata (streamed turns
included: ChatOpenAI asks the API for usage on streams). Judge calls go through
DeepEval's own client, which already counts tokens per metric; the evals hand
each EvaluationResult to count_judge() after evaluate().

Query embeddings (one short question per retrieval) aren't counted: at
text-embedding-3-large prices they're well under a cent per run.

    usage.set_stage("pipeline")
    ChatOpenAI(..., callbacks=[usage.counter("generator")])
    usage.count_judge(result)
    usage.summary()        -> {"total_usd": ..., "by_stage": ..., "rows": [...]}
"""

from langchain_core.callbacks import BaseCallbackHandler

# USD per 1M tokens: (input, cached input, output), OpenAI's standard tier
# (2026-11). _base_model matches the longest prefix.
PRICES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.5": (5.00, 0.50, 30.00),
}

STAGE = "other"
TOTALS = {}       # (stage, role, model) -> {"calls", "input_tokens", "cached_tokens", "output_tokens", "usd"}


def set_stage(name):
    global STAGE
    STAGE = name


def reset():
    TOTALS.clear()
    set_stage("other")


def state():
    """TOTALS as JSON-able rows, for a run_suite checkpoint."""
    return [[stage, role, model, dict(t)] for (stage, role, model), t in TOTALS.items()]


def restore(rows):
    """Put checkpointed TOTALS back (replaces what's there)."""
    TOTALS.clear()
    for stage, role, model, t in rows:
        TOTALS[(stage, role, model)] = dict(t)


def price(model, input_tokens, output_tokens, cached_tokens=0):
    """Dollar cost of one call, or None for a model missing from PRICES."""
    rates = PRICES.get(model)
    if rates is None:
        return None
    full, cached, out = rates
    return ((input_tokens - cached_tokens) * full + cached_tokens * cached + output_tokens * out) / 1e6


def add(role, model, input_tokens, output_tokens, cached_tokens=0, usd=None, calls=1):
    row = TOTALS.setdefault((STAGE, role, model), {
        "calls": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "usd": 0.0})
    row["calls"] += calls
    row["input_tokens"] += input_tokens
    row["cached_tokens"] += cached_tokens
    row["output_tokens"] += output_tokens
    cost = price(model, input_tokens, output_tokens, cached_tokens)
    row["usd"] += cost if cost is not None else (usd or 0.0)


class UsageCounter(BaseCallbackHandler):
    """LangChain callback: counts every chat completion its model makes."""

    def __init__(self, role):
        self.role = role

    def on_llm_end(self, response, **kwargs):
        model = (response.llm_output or {}).get("model_name", "")
        for generations in response.generations:
            for g in generations:
                meta = getattr(getattr(g, "message", None), "usage_metadata", None)
                if not meta:
                    continue
                model = model or g.message.response_metadata.get("model_name", "")
                cached = (meta.get("input_token_details") or {}).get("cache_read", 0) or 0
                add(self.role, _base_model(model), meta["input_tokens"], meta["output_tokens"], cached)


def counter(role):
    return UsageCounter(role)


def count_judge(result):
    """Add the judge tokens of one DeepEval EvaluationResult, per metric."""
    for tr in getattr(result, "test_results", None) or []:
        for m in getattr(tr, "metrics_data", None) or []:
            add(f"judge:{m.name}", _base_model(m.evaluation_model or ""),
                m.input_tokens or 0, m.output_tokens or 0, usd=m.evaluation_cost)


def _base_model(name):
    """'gpt-4o-mini-2024-07-18' -> 'gpt-4o-mini' (dated snapshots share a price)."""
    for model in sorted(PRICES, key=len, reverse=True):   # gpt-4.1-mini before gpt-4.1
        if name.startswith(model):
            return model
    return name


def summary():
    rows = [{"stage": s, "role": r, "model": m, **{k: (round(v, 4) if k == "usd" else v)
                                                   for k, v in t.items()}}
            for (s, r, m), t in sorted(TOTALS.items())]
    by_stage = {}
    for row in rows:
        by_stage[row["stage"]] = round(by_stage.get(row["stage"], 0.0) + row["usd"], 4)
    by_role = {}
    for row in rows:
        role = "judge" if row["role"].startswith("judge:") else row["role"]
        by_role[role] = round(by_role.get(role, 0.0) + row["usd"], 4)
    return {"total_usd": round(sum(r["usd"] for r in rows), 4),
            "by_stage": by_stage, "by_role": by_role, "rows": rows}


def print_summary(s=None):
    s = s or summary()
    print("\n" + "=" * 92)
    print("COST (OpenAI chat calls)")
    print("=" * 92)
    print(f"  {'stage':<12} {'role':<34} {'calls':>6} {'input':>11} {'cached':>9} {'output':>9} {'USD':>8}")
    for r in s["rows"]:
        print(f"  {r['stage']:<12} {r['role']:<34} {r['calls']:>6} {r['input_tokens']:>11,} "
              f"{r['cached_tokens']:>9,} {r['output_tokens']:>9,} {r['usd']:>8.4f}")
    print("-" * 92)
    print("  by role : " + "   ".join(f"{k} ${v:.4f}" for k, v in s["by_role"].items()))
    print("  by stage: " + "   ".join(f"{k} ${v:.4f}" for k, v in s["by_stage"].items()))
    print(f"  TOTAL   : ${s['total_usd']:.4f}")
    print("=" * 92)
