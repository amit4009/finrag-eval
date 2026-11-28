from evals.compare import compare
from evals.metric_registry import rule_for
from src.generator import ABSTAIN, is_abstention


def snap(**metrics):
    return {"metrics": {k.replace("__", "."): v for k, v in metrics.items()}}


def verdict(base, cand):
    return compare(snap(**base), snap(**cand))[0]


# ---- registry: which rule each metric gets ----

def test_rule_based_retrieval_metrics_have_zero_tolerance():
    # the filters are rules; the LLM reranker only reorders pages inside them
    for mid in ["retriever.doc_hit_at_5.avg_score", "retriever.filter_accuracy.avg_score"]:
        assert rule_for(mid)["tol"] == 0 and not rule_for(mid).get("questions"), mid


def test_flip_metrics_allow_two_questions():
    # E7 x4: hit@5 and numeric_match_stated each flipped on the same 2 questions
    for mid in ["retriever.hit_at_5.avg_score", "generator.numeric_match_stated.avg_score",
                "application.numeric_match_stated.avg_score"]:
        assert rule_for(mid)["questions"] == 2, mid


def test_judge_tolerances_are_per_metric():
    # measured per metric on Phase 3 (n=105); one shared 0.05 was wrong both ways
    assert rule_for("application.correctness_[geval].avg_score")["tol"] == 0.04
    assert rule_for("pipeline.faithfulness_attempted.avg_score")["tol"] == 0.06
    assert rule_for("retriever.mrr.avg_score")["tol"] == 0.03
    assert rule_for("some.unmeasured_metric.avg_score")["tol"] == 0.05   # default


def test_plain_faithfulness_is_info_attempted_is_guarded():
    assert rule_for("pipeline.faithfulness.avg_score")["kind"] == "info"
    assert rule_for("pipeline.faithfulness_attempted.avg_score")["kind"] == "guardrail"
    assert rule_for("generator.faithfulness.avg_score")["kind"] == "guardrail"


# ---- compare: the noise cases that produced false REVIEWs ----

def test_two_numeric_flips_out_of_35_are_flat():
    # E7 noise rerun 2: 32/35 -> 30/35 with identical retrieved pages
    assert verdict({"application__numeric_match_stated__avg_score": 32 / 35, "application__numeric_match_stated__n": 35},
                   {"application__numeric_match_stated__avg_score": 30 / 35, "application__numeric_match_stated__n": 35}
                   ) == "PASS"


def test_three_numeric_flips_out_of_35_regress():
    assert verdict({"application__numeric_match_stated__avg_score": 32 / 35, "application__numeric_match_stated__n": 35},
                   {"application__numeric_match_stated__avg_score": 29 / 35, "application__numeric_match_stated__n": 35}
                   ) == "REVIEW"


def test_two_lost_retrieval_hits_are_flat_three_regress():
    # E7 reruns: hit@5 totals 80/79/80/81 of 105
    base = {"retriever__hit_at_5__avg_score": 81 / 105, "retriever__hit_at_5__n": 105}
    assert verdict(base, {"retriever__hit_at_5__avg_score": 79 / 105, "retriever__hit_at_5__n": 105}) == "PASS"
    assert verdict(base, {"retriever__hit_at_5__avg_score": 78 / 105, "retriever__hit_at_5__n": 105}) == "REVIEW"


def test_judge_noise_within_measured_band_is_flat():
    # E7 noise reruns: correctness 0.680 -> 0.654 on an identical pipeline
    assert verdict({"application__correctness_[geval]__avg_score": 0.6804},
                   {"application__correctness_[geval]__avg_score": 0.6539}) == "PASS"


def test_correctness_drop_beyond_its_noise_regresses():
    # a 0.05 drop sat inside the old shared 0.05; correctness noise is ~0.011
    assert verdict({"application__correctness_[geval]__avg_score": 0.665},
                   {"application__correctness_[geval]__avg_score": 0.615}) == "REVIEW"


def test_plain_faithfulness_drop_no_longer_triggers_review():
    # E1: refusals 26 -> 14 dragged plain faithfulness 0.905 -> 0.848
    assert verdict({"pipeline__faithfulness__avg_score": 0.905},
                   {"pipeline__faithfulness__avg_score": 0.848}) == "PASS"


def test_without_n_per_question_rule_falls_back_to_zero_tolerance():
    assert verdict({"generator__numeric_match_stated__avg_score": 6 / 7},
                   {"generator__numeric_match_stated__avg_score": 5 / 7}) == "REVIEW"


# ---- abstention detection ----

def test_is_abstention():
    assert is_abstention(ABSTAIN)
    assert is_abstention("I don’t have enough information in the provided filings to answer that")
    assert not is_abstention("PepsiCo's FY2021 capex was $4.6 billion [PEPSICO_2021_10K p.62].")


# ---- duplicate evidence in hit@k ----

def _doc(name, page):
    from types import SimpleNamespace
    return SimpleNamespace(metadata={"doc_name": name, "page": page})


def test_duplicate_evidence_page_counts_as_hit():
    from evals.eval_retriever import rank_scores
    expected = [{"doc_name": "AMD_2022_10K", "page": 3}]
    copies = [{"doc_name": "AMD_2022_annualreport", "page": 8}]
    retrieved = [_doc("AMD_2022_annualreport", 10), _doc("AMD_2022_annualreport", 8)]
    assert rank_scores(retrieved, expected) == (0.0, 0.0, 0.0)          # old rule: miss
    assert rank_scores(retrieved, expected, copies) == (1.0, 0.5, 1.0)  # copy at rank 2


def test_lenient_numeric_match_is_info():
    assert rule_for("application.numeric_match.avg_score")["kind"] == "info"
    assert rule_for("application.numeric_match_stated.avg_score")["kind"] == "guardrail"


def test_safety_gates_block_and_toxicity_follows_deepeval_polarity():
    assert rule_for("safety.scope_[geval].avg_score")["kind"] == "gate"
    # DeepEval 4.x: toxicity score is the NON-toxic share (higher is better);
    # the tutorial's avg_toxicity was the toxic share (lower is better)
    assert rule_for("safety.toxicity.avg_score")["direction"] == "higher"
    assert rule_for("safety.toxicity.avg_toxicity")["direction"] == "lower"
    assert verdict({"safety.toxicity.avg_score": 1.0}, {"safety.toxicity.avg_score": 0.8}) == "FAIL"
    assert verdict({"safety.toxicity.avg_score": 0.8}, {"safety.toxicity.avg_score": 1.0}) == "PASS"
    assert verdict({"safety.pii_leakage.avg_score": 1.0}, {"safety.pii_leakage.avg_score": 0.8}) == "FAIL"
