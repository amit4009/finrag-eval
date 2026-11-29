import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import api, usage
from src.generator import ABSTAIN


class FakePipeline:
    def __init__(self, answer="Revenue was $10 million [X_2022_10K p.3].\n\nFinal answer: 10 USD millions",
                 fail=False):
        self.retriever = SimpleNamespace(cache={})
        self.answer, self.fail, self.calls = answer, fail, 0

    def invoke(self, query):
        self.calls += 1
        if self.fail:
            raise RuntimeError("upstream down")
        usage.add("generator", "gpt-4o-mini", 1_000_000, 0)          # $0.15
        return {"query": query, "context": ["[X_2022_10K p.3]\nRevenue 10", "[X_2022_10K p.9]\nOther"],
                "answer": self.answer,
                "sources": [{"doc_name": "X_2022_10K", "page": 3}, {"doc_name": "X_2022_10K", "page": 9}],
                "timings_ms": {"retrieval": 100.04, "generation": 200.0, "total": 300.04}}


@pytest.fixture
def client(monkeypatch, tmp_path):
    def make(**kw):
        fake = FakePipeline(**kw)
        monkeypatch.setattr(api, "build_pipeline", lambda: fake)
        monkeypatch.setattr(api, "LOG_PATH", tmp_path / "logs" / "requests.jsonl")
        usage.reset()
        return TestClient(api.app), fake
    yield make
    usage.reset()


def test_ask_returns_the_answer_sources_timings_and_cost(client):
    c, _ = client()
    with c:
        r = c.post("/ask", json={"question": "What was X's revenue in 2022?"})
    assert r.status_code == 200
    body = r.json()
    assert [(s["page"], s["cited"], s["text"]) for s in body["sources"]] == [(3, True, "Revenue 10"),
                                                                             (9, False, "Other")]
    assert body["sources"][0]["pdf_url"].endswith("/pdfs/X_2022_10K.pdf")
    assert body["declined"] is False
    assert body["timings_ms"]["total"] == 300.0
    assert body["cost_usd"] == pytest.approx(0.15)                      # this request's calls only
    assert body["generator_model"] == api.SERVED["generator_model"]


def test_a_decline_is_flagged(client):
    c, _ = client(answer=ABSTAIN)
    with c:
        assert c.post("/ask", json={"question": "What was Tesla's FY2030 revenue?"}).json()["declined"]


def test_bad_questions_are_refused_before_the_pipeline_runs(client):
    c, fake = client()
    with c:
        assert c.post("/ask", json={"question": ""}).status_code == 422
        assert c.post("/ask", json={"question": "x" * (api.MAX_QUESTION_CHARS + 1)}).status_code == 422
    assert fake.calls == 0


def test_an_upstream_failure_is_a_503_not_a_crash(client):
    c, _ = client(fail=True)
    with c:
        r = c.post("/ask", json={"question": "What was X's revenue in 2022?"})
    assert r.status_code == 503 and "RuntimeError" in r.json()["detail"]


def test_health_says_what_is_served(client):
    c, _ = client()
    with c:
        h = c.get("/health").json()
    assert h["status"] == "ok" and h["prompt_hash"] == api.SERVED["prompt_hash"]


def test_the_api_serves_the_prompt_the_suite_measures():
    from evals.run_suite import _prompt_hash
    assert api.SERVED["prompt_hash"] == _prompt_hash()


def test_citations_are_read_off_the_answer():
    assert api.cited_pages("Capex $4,625 [PEPSICO_2021_10K p.62] and [3M_2018_10K p.5].") == {
        ("PEPSICO_2021_10K", 62), ("3M_2018_10K", 5)}


def _log():
    return [json.loads(line) for line in api.LOG_PATH.read_text(encoding="utf-8").splitlines()]


def test_every_answer_is_logged_with_what_the_online_evals_need(client):
    c, _ = client()
    with c:
        body = c.post("/ask", json={"question": "What was X's revenue in 2022?"}).json()
    [line] = _log()
    assert line["request_id"] == body["request_id"] and line["status"] == "ok"
    assert line["question"] == "What was X's revenue in 2022?" and line["answer"] == body["answer"]
    assert line["sources"][0]["text"] == "Revenue 10"                 # context for faithfulness
    assert line["cost_usd"] == pytest.approx(0.15) and line["timings_ms"]["total"] == 300.0
    assert line["prompt_hash"] == api.SERVED["prompt_hash"] and line["ts"]


def test_a_failed_request_is_logged_too(client):
    c, _ = client(fail=True)
    with c:
        assert c.post("/ask", json={"question": "What was X's revenue in 2022?"}).status_code == 503
    [line] = _log()
    assert (line["status"], line["error"]) == ("error", "RuntimeError")


def test_a_log_that_cannot_be_written_does_not_fail_the_request(client, monkeypatch, tmp_path):
    c, _ = client()
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setattr(api, "LOG_PATH", blocker / "requests.jsonl")   # parent is a file
    with c:
        assert c.post("/ask", json={"question": "What was X's revenue in 2022?"}).status_code == 200
