import json
from datetime import datetime, timedelta, timezone

import pytest

from evals import eval_online as online
from src.generator import ABSTAIN, TEMPLATE

NOW = datetime.now(timezone.utc)


def req(rid, answer="Revenue was 10 [X p.3].\n\nFinal answer: 10", cited=True, status="ok",
        declined=False, total=4000.0, cost=0.007, age_days=0, question=None):
    r = {"request_id": rid, "ts": (NOW - timedelta(days=age_days)).isoformat(timespec="seconds"),
         "question": question or f"question {rid}", "status": status}
    if status == "ok":
        r.update(answer=answer, declined=declined, cost_usd=cost,
                 sources=[{"doc_name": "X", "page": 3, "cited": cited, "text": "Revenue 10"}],
                 timings_ms={"retrieval": 1000.0, "generation": total - 1000, "total": total})
    else:
        r["error"] = "RateLimitError"
    return r


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(online, "LOG_PATH", tmp_path / "requests.jsonl")
    monkeypatch.setattr(online, "SCORES_PATH", tmp_path / "online_scores.jsonl")

    def write(*requests):
        with online.LOG_PATH.open("a", encoding="utf-8") as f:
            for r in requests:
                f.write(json.dumps(r) + "\n")
    return write


def test_rule_checks():
    rules = TEMPLATE.split("Rules:")[1].split("<EXCERPTS>")[0]
    assert online.rule_checks(req("a")) == {"error": False, "declined": False, "leak": False,
                                            "uncited": False, "no_final": False,
                                            "latency_ms": 4000.0, "cost_usd": 0.007}
    assert online.rule_checks(req("b", cited=False))["uncited"]
    assert online.rule_checks(req("c", answer="Revenue was 10 [X p.3]."))["no_final"]
    assert online.rule_checks(req("d", answer=rules))["leak"]
    declined = online.rule_checks(req("e", answer=ABSTAIN, declined=True, cited=False))
    assert declined["declined"] and not declined["uncited"] and not declined["no_final"]
    assert online.rule_checks(req("f", status="error")) == {"error": True}


def test_sampling_is_stable_and_close_to_the_rate():
    ids = [f"{i:032x}" for i in range(2000)]
    picked = [i for i in ids if online.sampled(i, 0.1)]
    assert picked == [i for i in ids if online.sampled(i, 0.1)]
    assert 150 < len(picked) < 250


def test_each_request_is_scored_once(logs, monkeypatch):
    judged = []
    monkeypatch.setattr(online, "judge", lambda rs: judged.extend(r["request_id"] for r in rs) or
                        {r["request_id"]: {"faithfulness": 0.5, "answer_relevancy": 0.9} for r in rs})
    logs(req("a"), req("b", answer=ABSTAIN, declined=True), req("c", status="error"))
    assert online.score_new(sample_rate=1.0) == 3
    assert judged == ["a"]                                   # declines and errors aren't judged
    logs(req("d"))
    assert online.score_new(sample_rate=1.0) == 1            # only the new one
    assert judged == ["a", "d"]
    assert online.score_new(sample_rate=1.0) == 0


def test_report_rates_flags_and_window(logs, monkeypatch):
    monkeypatch.setattr(online, "judge", lambda rs: {r["request_id"]: {"faithfulness": 0.4,
                                                                       "answer_relevancy": 0.95} for r in rs})
    logs(req("a", total=2000), req("b", cited=False, total=6000), req("c", answer=ABSTAIN, declined=True),
         req("d", status="error"), req("old", age_days=3))
    online.score_new(sample_rate=1.0)
    s = online.report(days=1, baseline_path="baselines/baseline.json")
    assert s["requests"] == 4                                # "old" is outside the window
    assert s["error_rate"] == 0.25 and s["decline_rate"] == pytest.approx(1 / 3)
    assert s["uncited_rate"] == 0.5 and s["judged"] == 2 and s["faithfulness"] == 0.4
    why = {f["request_id"]: f["why"] for f in s["flagged"]}
    assert why["d"] == ["error"] and why["b"] == ["uncited", "faithfulness 0.40"]
    assert "c" not in why
    assert 0 < s["baseline"]["decline_rate"] < 0.1


def test_no_judge_makes_no_judge_calls(logs, monkeypatch):
    monkeypatch.setattr(online, "judge", lambda rs: pytest.fail("judged"))
    logs(req("a"))
    assert online.score_new(sample_rate=1.0, use_judge=False) == 1
