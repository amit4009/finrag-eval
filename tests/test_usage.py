from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from src import usage


@pytest.fixture(autouse=True)
def fresh():
    usage.reset()
    yield
    usage.reset()


def test_price_counts_cached_input_at_the_cached_rate():
    # 1M input of which 400k cached, 100k output, at gpt-4o-mini rates
    assert usage.price("gpt-4o-mini", 1_000_000, 100_000, 400_000) == pytest.approx(
        0.6 * 0.15 + 0.4 * 0.075 + 0.1 * 0.60)
    assert usage.price("some-unpriced-model", 10, 10) is None


def test_callback_reads_usage_metadata_and_tags_the_stage():
    usage.set_stage("pipeline")
    message = AIMessage("Final answer: 4.6", usage_metadata={
        "input_tokens": 3000, "output_tokens": 200, "total_tokens": 3200,
        "input_token_details": {"cache_read": 1024}},
        response_metadata={"model_name": "gpt-4o-mini-2024-07-18"})
    usage.counter("generator").on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))

    [row] = usage.summary()["rows"]
    assert (row["stage"], row["role"], row["model"]) == ("pipeline", "generator", "gpt-4o-mini")
    assert (row["calls"], row["input_tokens"], row["cached_tokens"], row["output_tokens"]) == (1, 3000, 1024, 200)
    assert row["usd"] == pytest.approx(usage.price("gpt-4o-mini", 3000, 200, 1024), abs=1e-4)


def test_judge_tokens_are_counted_per_metric():
    usage.set_stage("application")

    def metric(name, tokens_in, tokens_out):
        return SimpleNamespace(name=name, evaluation_model="gpt-4o-mini", input_tokens=tokens_in,
                               output_tokens=tokens_out, evaluation_cost=None)

    result = SimpleNamespace(test_results=[
        SimpleNamespace(metrics_data=[metric("Correctness", 1000, 100)]),
        SimpleNamespace(metrics_data=[metric("Correctness", 2000, 50), metric("Errored", None, None)]),
    ])
    usage.count_judge(result)

    s = usage.summary()
    correctness = next(r for r in s["rows"] if r["role"] == "judge:Correctness")
    assert (correctness["calls"], correctness["input_tokens"], correctness["output_tokens"]) == (2, 3000, 150)
    assert s["by_stage"] == {"application": s["total_usd"]}
    assert set(s["by_role"]) == {"judge"}


def test_unpriced_model_falls_back_to_deepevals_own_cost():
    usage.add("judge:X", "other-model", 10, 10, usd=0.25)
    assert usage.summary()["total_usd"] == 0.25


def test_dated_snapshots_map_to_the_longest_matching_price():
    assert usage._base_model("gpt-4.1-mini-2025-04-14") == "gpt-4.1-mini"
    assert usage._base_model("gpt-4.1-2025-04-14") == "gpt-4.1"
    assert usage._base_model("gpt-5.4-mini-2026-03-17") == "gpt-5.4-mini"
