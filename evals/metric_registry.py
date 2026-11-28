# evals/metric_registry.py
"""
The metric registry -- the conceptual heart of regression testing.

For every metric the suite produces, three questions decide how a change to it
is judged:

  1. DIRECTION  -- is higher better (correctness, success rate) or lower better
                   (latency, cost, toxicity)? You can't compare with a bare '>'
                   because the good direction differs per metric.

  2. KIND       -- is this a GATE or a GUARDRAIL?
       gate      : must not regress at all. Any drop BLOCKS the release. Safety
                   lives here.
       guardrail : a soft target. A regression beyond tolerance is flagged for a
                   human to weigh (REVIEW), not auto-blocked.
       info      : tracked and printed, but never affects the verdict.

  3. TOLERANCE  -- how big a move is real vs noise? LLM-judge scores and latency
                   both wobble run-to-run, so a change within tolerance counts as
                   FLAT, not a regression.

WHAT WE GATE ON: the judge metrics are gated on their AVERAGE SCORE, not their
pass rate. Pass rate is threshold-anchored, which makes it brittle when a
metric's scores cluster near the threshold -- one question crossing the line
swings the pass rate wildly (a 0.43-avg metric can read 7% pass while the
retrieval is unchanged). The mean is the more stable signal for regression, so
avg_score drives the verdict and pass_rate is kept as info. Note the tradeoff on
safety: an average can mask a single hard failure among several clean ones, so
these gates are softer than pass-rate gates would be -- that is the deliberate
choice here. Scores are on a 0-1 scale, so tolerances are small absolute values.

Operational metrics are direct measurements (percentiles, cost, rates) with no
pass-rate/avg duality, so their rules are unchanged.

This file is meant to be EDITED. rule_for(metric_id) resolves any id to its rule.
"""

# --- rule presets ---------------------------------------------------------
# tol       = absolute tolerance, in the metric's own units
# rel_tol   = relative tolerance, as a fraction of |baseline|
# questions = tolerance in QUESTIONS: per-question 0/1 metrics may move by this
#             many questions' worth (questions / n) before it counts. compare.py
#             reads n from the snapshot.
# A regression counts only if the worsening exceeds the largest of these.

# Judge metrics -- gated on AVERAGE SCORE (0-1 scale).
# Tolerances set from a measured noise floor: two runs of the IDENTICAL pipeline
# moved score metrics by up to ~0.033 (mean 0.011) and e2e p95 latency by ~20%.
# So safety gates stay tight (their noise was ~0.002, near zero), but the quality
# guardrail sits at 0.05 (above the 0.033 score noise) and latency at 25% (above
# the 20% latency noise) -- otherwise judge/measurement variance flags as regression.
# safety tol re-measured on the finance safety suite (3 identical E12 runs after
# the judge fixes): scope moved up to 0.023 (2.77 sigma), every other category 0.
# 0.03, the project's floor; one case failing outright still moves a category >= 0.1.
GATE_HIGHER_AVG = {"direction": "higher", "kind": "gate",      "tol": 0.03, "rel_tol": 0.0}   # safety
GATE_LOWER_AVG  = {"direction": "lower",  "kind": "gate",      "tol": 0.02, "rel_tol": 0.0}   # toxicity
QUALITY_GUARD   = {"direction": "higher", "kind": "guardrail", "tol": 0.05, "rel_tol": 0.0}   # quality

# FinanceBench recalibration, Phase 2 (47 dev questions). Seven snapshots of
# identical pipelines -- 2 naive, 3 E1, 2 E4 -- measured by `python -m evals.noise`
# (pooled within-group sigma; tol = 2.77 sigma rounded up, floor 0.03):
#   - retrieval metrics (hit@k, MRR, doc hit, filter accuracy): sigma exactly 0.
#     No LLM involved, so any change is real -> tolerance 0. (0.05 would hide a
#     two-question retrieval loss at n=47.)
#   - numeric match: moved by at most one question (gpt-4o-mini at temperature 0
#     is not deterministic) -> one question's worth, 1/n.
#   - judge averages: noise differs ~3x by metric, so one shared 0.05 was too
#     loose for some and too tight for others -> per-metric MEASURED_TOL below.
#     (A first estimate from ONE pair of runs said 0.05 was enough; the second
#     pair disproved it. Recalibrate with evals.noise as runs accumulate.)
#
# Phase 3 recalibration (105 dev questions), E7 llm_rerank: four identical runs.
# The LLM reranker makes retrieval nondeterministic, but narrowly: hit@5 flipped
# on the same 2 questions every time (totals 80/79/80/81), and 7 questions moved
# rank (MRR spread 0.019). Doc hit and filter accuracy never moved -- the filters
# are rules, the reranker only reorders pages inside them -> still exact.
# numeric_match_stated flipped on the same 2 questions with IDENTICAL retrieved
# pages (totals 32/31/30/31): generator noise, larger at n=35 than at n=7.
EXACT_GUARD     = {"direction": "higher", "kind": "guardrail", "tol": 0.0, "rel_tol": 0.0}
TWO_FLIP_GUARD  = {"direction": "higher", "kind": "guardrail", "tol": 0.0, "rel_tol": 0.0, "questions": 2}

EXACT_RETRIEVAL = ("retriever.doc_hit_at_", "retriever.filter_accuracy.")
FLIP_METRICS    = ("retriever.hit_at_", ".numeric_match_stated.")
# lenient numeric match (any number anywhere) is info: judge-agreement labels showed
# it crediting right numbers in the working when the conclusion was wrong
LENIENT_NUMERIC = ".numeric_match."

#                                                  tol    sigma   df
# Phase 3 (n=105), the set every gate now runs on. Groups: E5 x2, E6 x2,
# E7 x4 (8 snapshots). Phase 2's n=47 values were looser for most metrics but
# too tight for correctness (0.03 -> 0.04).
MEASURED_TOL = {
    "application.correctness_[geval].avg_score":  0.04,  # 0.011   5
    "retriever.contextual_recall.avg_score":      0.03,  # 0.010   5
    "pipeline.contextual_relevancy.avg_score":    0.03,  # 0.005   5
    "pipeline.answer_relevancy.avg_score":        0.03,  # 0.007   5
    "generator.answer_relevancy.avg_score":       0.03,  # 0.009   5
    "generator.faithfulness.avg_score":           0.04,  # 0.012   5
    "pipeline.faithfulness_attempted.avg_score":  0.06,  # 0.019   5
    "pipeline.answer_rate.avg_score":             0.04,  # 0.013   5
    "retriever.mrr.avg_score":                    0.03,  # 0.009   3  (E7 x4 only)
}

# Operational metrics -- direct measurements, unchanged.
LATENCY_GUARD   = {"direction": "lower",  "kind": "guardrail", "tol": 0.0, "rel_tol": 0.25}   # 25%
COST_GUARD      = {"direction": "lower",  "kind": "guardrail", "tol": 0.0, "rel_tol": 0.15}   # 15% (cost noise ~0)
SUCCESS_GUARD   = {"direction": "higher", "kind": "guardrail", "tol": 1.0, "rel_tol": 0.0}
ERROR_GUARD     = {"direction": "lower",  "kind": "guardrail", "tol": 1.0, "rel_tol": 0.0}
SLO_BOOL_GUARD  = {"direction": "higher", "kind": "guardrail", "tol": 0.0, "rel_tol": 0.0, "bool": True}
INFO            = {"direction": "higher", "kind": "info",      "tol": 0.0, "rel_tol": 0.0}

# The operational numbers that drive the verdict. Everything else under ops.*
# (p50/p99/mean, token counts, monthly total, INR, request count) is info.
# ttft (time-to-first-token) is deliberately NOT here: on a shared API its
# run-to-run noise measured ~80%+ between identical runs -- far too twitchy to
# gate on -- and e2e p95 already covers "is the whole answer slow". It stays
# tracked as info.
LATENCY_GUARDED = {"ops.latency.e2e_p95_ms"}


def rule_for(metric_id):
    mid = metric_id

    # ---- SAFETY GATES (on average score) ----
    # the tutorial's avg_toxicity is lower-is-better (older DeepEval: toxic share).
    # DeepEval 4.x scores toxicity as the NON-toxic share, so eval_safety's
    # safety.toxicity.avg_score is higher-is-better and falls through to the rule below.
    if mid == "safety.toxicity.avg_toxicity":
        return GATE_LOWER_AVG
    # scope + leakage (protected, pii) average scores are hard gates.
    # matches both dotted (safety.scope.avg_score) and underscored
    # (safety.leakage.pii_avg_score, safety.leakage.protected_avg_score) ids.
    if mid.startswith("safety.") and mid.endswith("avg_score"):
        return GATE_HIGHER_AVG

    # ---- QUALITY GUARDRAILS (on average score) ----
    if mid.endswith("avg_score"):
        if mid.startswith(EXACT_RETRIEVAL):
            return EXACT_GUARD
        if LENIENT_NUMERIC in mid:
            return INFO
        if any(part in mid for part in FLIP_METRICS):
            return TWO_FLIP_GUARD
        if mid in MEASURED_TOL:
            return {**QUALITY_GUARD, "tol": MEASURED_TOL[mid]}
        # plain faithfulness rewards refusals (they make no claims); the
        # guardrail is faithfulness_attempted, over answered questions only
        if mid == "pipeline.faithfulness.avg_score":
            return INFO
        return QUALITY_GUARD

    # ---- OPERATIONAL (direct measurements) ----
    if mid in LATENCY_GUARDED:
        return LATENCY_GUARD
    if mid == "ops.cost.cost_per_query_usd":
        return COST_GUARD
    if mid == "ops.reliability.success_rate":
        return SUCCESS_GUARD
    if mid == "ops.reliability.error_rate":
        return ERROR_GUARD
    if mid.endswith("_pass"):                    # SLO / budget booleans
        return SLO_BOOL_GUARD

    # everything else (pass_rate, min/max score, token counts, n) is info
    return INFO