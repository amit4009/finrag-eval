import math

import pytest

from evals import eval_ops
from evals.metric_registry import rule_for
from src import usage


@pytest.fixture(autouse=True)
def fresh():
    usage.reset()
    yield
    usage.reset()


def test_percentile_matches_numpy_linear_interpolation():
    assert eval_ops.percentile([1, 2, 3, 4], 50) == 2.5
    assert eval_ops.percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48.0)
    assert math.isnan(eval_ops.percentile([], 95))


def test_ops_metrics_from_a_run():
    def answer(total, retrieval):
        return {"timings_ms": {"total": total, "retrieval": retrieval, "generation": total - retrieval}}
    answers = {"q1": answer(1000, 400), "q2": answer(3000, 1000), "safety q": answer(500, 100)}
    usage.set_stage("retriever"); usage.add("reranker", "gpt-4o-mini", 10_000, 10)
    usage.set_stage("generator"); usage.add("generator", "gpt-4o-mini", 99_999, 999)   # gold-page eval
    usage.set_stage("pipeline"); usage.add("generator", "gpt-4o-mini", 5_000, 500)
    usage.add("judge:Faithfulness", "gpt-4o-mini", 50_000, 5_000)                     # evaluation cost
    m = eval_ops.run(answers, ["q1", "q2"], rerank_failures=1, judge_errors=2, judge_calls=200)

    assert m["latency.n"] == 2                                       # dev questions only
    assert m["latency.e2e_p50_ms"] == 2000
    serving = usage.price("gpt-4o-mini", 10_000, 10) + usage.price("gpt-4o-mini", 5_000, 500)
    assert m["cost.cost_per_query_usd"] == pytest.approx(serving / 3, rel=1e-3)   # 3 live queries
    assert m["reliability.error_rate"] == pytest.approx(100 / 3)
    assert m["reliability.judge_error_rate"] == 1.0


def test_guarded_ops_metrics():
    assert rule_for("ops.latency.e2e_p95_ms")["kind"] == "guardrail"
    assert rule_for("ops.cost.cost_per_query_usd")["kind"] == "guardrail"
    assert rule_for("ops.reliability.error_rate")["direction"] == "lower"
    assert rule_for("ops.latency.retrieval_p95_ms")["kind"] == "info"


def test_a_cached_rerank_still_counts_its_original_time(monkeypatch):
    import time as clock
    from types import SimpleNamespace

    from src import rag_pipeline
    from src.llm_reranker import LLMRerankRetriever

    docs = [SimpleNamespace(id=f"d{i}", page_content="", metadata={"doc_name": "X", "page": i})
            for i in range(8)]
    store = SimpleNamespace(similarity_search=lambda q, k, filter=None: docs)
    retriever = LLMRerankRetriever(store, top_k=5)

    def slow_rank(query, candidates):
        clock.sleep(0.05)
        return list(range(len(candidates)))
    monkeypatch.setattr(retriever, "_rank", slow_rank)
    monkeypatch.setattr(rag_pipeline, "generate", lambda q, ctx: "Final answer: 1")
    monkeypatch.setattr(rag_pipeline, "build_retriever", lambda: retriever)

    rag = rag_pipeline.RagPipeline()
    first = rag.invoke("What was X's revenue in 2022?")["timings_ms"]["retrieval"]   # ranks: ~50 ms
    again = rag.invoke("What was X's revenue in 2022?")["timings_ms"]["retrieval"]   # cache hit
    assert first >= 50 and again >= 50              # the hit is charged the original ranking time
