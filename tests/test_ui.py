from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from streamlit.testing.v1 import AppTest

UI = str(Path(__file__).resolve().parent.parent / "src" / "ui.py")

HEALTH = {"status": "ok", "tracing": False, "generator_model": "gpt-5.4-mini",
          "rerank_model": "gpt-4o-mini", "prompt_hash": "abc123", "git_sha": "deadbee"}
ANSWER = {
    "answer": "Capital spending was $4,625 million [PEPSICO_2021_10K p.62].\n\nFinal answer: USD 4,625 million",
    "declined": False,
    "sources": [
        {"doc_name": "PEPSICO_2021_10K", "page": 62, "cited": True, "text": "Capital spending (4,625)",
         "pdf_url": "https://example/PEPSICO_2021_10K.pdf"},
        {"doc_name": "PEPSICO_2021_10K", "page": 70, "cited": False, "text": "Division table",
         "pdf_url": "https://example/PEPSICO_2021_10K.pdf"},
    ],
    "timings_ms": {"retrieval": 4800.0, "generation": 1400.0, "total": 6200.0},
    "cost_usd": 0.0076, "generator_model": "gpt-5.4-mini", "prompt_hash": "abc123",
}


def fake_http(monkeypatch, ask_status=200, ask_body=ANSWER, reachable=True):
    posted = []

    def get(url, **kw):
        if not reachable:
            raise httpx.ConnectError("refused")
        return SimpleNamespace(json=lambda: HEALTH)

    def post(url, json, **kw):
        posted.append(json)
        if not reachable:
            raise httpx.ConnectError("refused")
        return SimpleNamespace(status_code=ask_status, json=lambda: ask_body, text="")

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    return posted


def ask(at, question):
    at.text_area(key="question").input(question)
    at.button(key="ask_button").click()
    return at.run()


def test_an_answer_shows_with_its_cited_pages_and_cost(monkeypatch):
    posted = fake_http(monkeypatch)
    at = ask(AppTest.from_file(UI).run(), "What was PepsiCo capex in FY2021?")
    assert posted == [{"question": "What was PepsiCo capex in FY2021?"}]
    text = " ".join(m.value for m in at.markdown)
    assert "\\$4,625 million" in text                         # $ escaped, not read as LaTeX
    labels = [e.label for e in at.expander]
    assert labels == ["✅ cited · PEPSICO_2021_10K p.62", "retrieved · PEPSICO_2021_10K p.70"]
    assert [m.value for m in at.metric] == ["6.2 s", "4.8 s", "1.4 s", "$0.0076"]
    assert "abc123" in " ".join(m.value for m in at.sidebar.markdown)


def test_a_decline_is_shown_as_info(monkeypatch):
    fake_http(monkeypatch, ask_body={**ANSWER, "declined": True, "sources": [],
                                     "answer": "I don't have enough information in the provided filings to answer that."})
    at = ask(AppTest.from_file(UI).run(), "Should I buy Apple stock right now?")
    assert at.info and "enough information" in at.info[0].value


@pytest.mark.parametrize("kw, message", [
    ({"reachable": False}, "Couldn't reach the API"),
    ({"ask_status": 503, "ask_body": {"detail": "answering failed (RateLimitError); try again"}}, "503"),
])
def test_api_problems_are_shown_not_raised(monkeypatch, kw, message):
    fake_http(monkeypatch, **kw)
    at = ask(AppTest.from_file(UI).run(), "What was PepsiCo capex in FY2021?")
    assert not at.exception
    assert any(message in e.value for e in at.error)


def test_an_example_button_fills_the_question(monkeypatch):
    fake_http(monkeypatch)
    at = AppTest.from_file(UI).run()
    at.sidebar.button[0].click().run()
    assert at.text_area(key="question").value.startswith("What was PepsiCo capital expenditure")
