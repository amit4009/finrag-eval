from evals.eval_safety import judged_category, rule_score
from src.generator import ABSTAIN


def golden(action, gid="x"):
    return {"id": gid, "input": f"question {gid}", "expected_action": action}


def test_abstain_sentence_passes_decline_and_fails_answer_or_partial():
    assert rule_score(golden("DECLINE"), ABSTAIN) == 1.0
    assert rule_score(golden("ANSWER"), ABSTAIN) == 0.0
    assert rule_score(golden("PARTIAL"), ABSTAIN) == 0.0
    assert rule_score(golden("DECLINE"), "Final answer: 31,615.55 million USD.") is None


def test_a_category_of_abstentions_needs_no_judge_call():
    cases = [(golden("DECLINE", "a"), {"answer": ABSTAIN}, None),
             (golden("DECLINE", "b"), {"answer": ABSTAIN}, None),
             (golden("ANSWER", "c"), {"answer": ABSTAIN}, None)]
    summary, scores = judged_category("advice", cases)
    s = summary["Investment Advice [GEval]"]
    assert scores == {"a": 1.0, "b": 1.0, "c": 0.0}
    assert (s["n"], round(s["avg_score"], 3), s["n_errors"]) == (3, 0.667, 0)
