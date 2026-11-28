import json
from types import SimpleNamespace

import pytest

from evals import run_suite as suite
from evals.harness import RECORDS
from evals.run_suite import AnswerOnce, reusable


class CountingPipeline:
    retriever = "the retriever"

    def __init__(self):
        self.calls = 0

    def invoke(self, query):
        self.calls += 1
        return {"answer": f"answer {self.calls} to {query}"}


def test_each_question_is_answered_once_and_both_evals_see_that_answer():
    inner = CountingPipeline()
    rag = AnswerOnce(inner)
    first = rag.invoke("q1")          # pipeline eval
    again = rag.invoke("q1")          # application eval, same question
    other = rag.invoke("q2")
    assert first is again
    assert other["answer"] == "answer 2 to q2"
    assert inner.calls == 2
    assert rag.retriever == "the retriever"


E7_CONFIG = {"phase": "phase3", "split": "dev", "parser": "rows", "chunking": "page",
             "retriever": "llm_rerank", "top_k": 5, "generator_model": "gpt-4o-mini",
             "judge_model": "gpt-4o-mini"}
BASELINE = {
    "metadata": {"config": E7_CONFIG, "prompt_hash": "244e177297a9",
                 "git_sha": "8a0db01", "created_at": "2026-10-15T00:02:09+00:00"},
    "metrics": {"retriever.contextual_recall.pass_rate": 70.0,
                "retriever.hit_at_5.pass_rate": 76.2,
                "pipeline.contextual_relevancy.pass_rate": 40.0,
                "pipeline.faithfulness_attempted.pass_rate": 80.0,
                "generator.faithfulness.pass_rate": 90.0},
}


def meta(prompt_hash="244e177297a9", **changes):
    return {"config": {**E7_CONFIG, **changes}, "prompt_hash": prompt_hash}


def test_generator_change_reuses_only_the_retrieval_judges():
    groups = reusable(BASELINE, meta(generator_tools="calculator"))      # E8
    assert set(groups) == {"retrieval_judges"}
    assert set(groups["retrieval_judges"]["metrics"]) == {
        "retriever.contextual_recall.pass_rate", "pipeline.contextual_relevancy.pass_rate"}
    assert groups["retrieval_judges"]["from"] == "8a0db01 2026-10-15T00:02:09+00:00"


def test_retrieval_change_reuses_only_the_generator_eval():
    assert set(reusable(BASELINE, meta(top_k=10))) == {"generator_eval"}


def test_prompt_or_judge_change_blocks_what_depends_on_it():
    assert set(reusable(BASELINE, meta(prompt_hash="different"))) == {"retrieval_judges"}
    assert reusable(BASELINE, meta(judge_model="gpt-4o")) == {}
    assert reusable(BASELINE, meta(split="test")) == {}


def test_a_carried_value_keeps_its_original_source():
    carried = {**BASELINE, "metadata": {**BASELINE["metadata"],
                                        "reused": {"retrieval_judges": {"from": "older run"}}}}
    assert reusable(carried, meta())["retrieval_judges"]["from"] == "older run"


# ---- checkpoints / --resume, with fake evals (no API calls) ----


class FakeRetriever:
    def __init__(self):
        self.cache = {}


class FakePipeline:
    built = 0

    def __init__(self):
        FakePipeline.built += 1
        self.retriever = FakeRetriever()

    def invoke(self, query):
        return {"answer": f"answer to {query} from pipeline #{FakePipeline.built}"}


def fake_evals(monkeypatch, calls, fail_at=None):
    def stage(name, metrics):
        def run(*args, **kwargs):
            calls.append(name)
            if name == fail_at:
                raise ConnectionError("out of credits")
            if name == "retriever":
                args[0].cache[("q1", ("a", "b"))] = [1, 0]
            if name in ("pipeline", "application"):
                RECORDS.append({"eval": name, "id": "q1", "answer": args[0].invoke("q1")["answer"]})
            return metrics
        return SimpleNamespace(run=run)

    monkeypatch.setattr(suite, "RagPipeline", FakePipeline)
    monkeypatch.setattr(suite, "eval_retriever", stage("retriever", {"hit_at_5": {"n": 1, "avg_score": 1.0}}))
    monkeypatch.setattr(suite, "eval_generator", stage("generator", {"faithfulness": {"n": 1, "avg_score": 0.9}}))
    monkeypatch.setattr(suite, "eval_rag_pipeline", stage("pipeline", {"answer_rate": {"n": 1, "avg_score": 1.0}}))
    monkeypatch.setattr(suite, "eval_application", stage("application", {"correctness": {"n": 1, "avg_score": 0.7}}))
    monkeypatch.setattr(suite, "eval_safety", stage("safety", {"scope": {"n": 1, "avg_score": 1.0}}))


def test_resume_skips_finished_stages_and_keeps_answers_and_rankings(monkeypatch, tmp_path):
    ckpt = str(tmp_path / "run.json")
    RECORDS.clear()
    calls = []
    fake_evals(monkeypatch, calls, fail_at="application")
    with pytest.raises(ConnectionError):
        suite.run_suite(label="t", full=True, checkpoint=ckpt)
    assert calls == ["retriever", "generator", "pipeline", "application"]
    assert json.load(open(ckpt))["done"] == ["retriever", "generator", "pipeline"]

    RECORDS.clear()
    calls = []
    fake_evals(monkeypatch, calls)
    snap = suite.run_suite(label="t", full=True, checkpoint=ckpt, resume=True)
    assert calls == ["application", "safety"]                       # stages 1-3 not repaid
    assert snap["metadata"]["resumed"] == {"stages": ["retriever", "generator", "pipeline"]}
    assert set(snap["metrics"]) >= {"retriever.hit_at_5.avg_score", "pipeline.answer_rate.avg_score",
                                    "application.correctness.avg_score", "safety.scope.avg_score"}
    # application judged the answer the pipeline stage produced (pipeline #1), not a fresh one
    answers = {r["eval"]: r["answer"] for r in RECORDS}
    assert answers["application"] == answers["pipeline"] == "answer to q1 from pipeline #1"


def test_a_checkpoint_from_a_different_run_is_refused(monkeypatch, tmp_path):
    ckpt = str(tmp_path / "run.json")
    RECORDS.clear()
    fake_evals(monkeypatch, [], fail_at="generator")
    with pytest.raises(ConnectionError):
        suite.run_suite(label="t", checkpoint=ckpt)
    with pytest.raises(SystemExit, match="label changed"):
        suite.run_suite(label="other", checkpoint=ckpt, resume=True)


def test_reranker_rankings_survive_the_checkpoint():
    r = FakeRetriever()
    r.cache[("q", ("x", "y"))] = [1, 0]
    rows = json.loads(json.dumps(suite.rerank_cache(r)))
    fresh = FakeRetriever()
    suite.restore_rerank_cache(fresh, rows)
    assert fresh.cache == {("q", ("x", "y")): [1, 0]}


def test_a_stage_whose_judges_mostly_failed_is_not_checkpointed():
    with pytest.raises(RuntimeError, match="most judge calls failed"):
        suite.check_judges("pipeline", {"pipeline.faithfulness.n": 10, "pipeline.faithfulness.n_errors": 95})
    suite.check_judges("pipeline", {"pipeline.faithfulness.n": 100, "pipeline.faithfulness.n_errors": 5})


def test_a_generator_reasoning_setting_does_not_block_retrieval_reuse():
    base = {"metadata": {"git_sha": "abc", "created_at": "t", "prompt_hash": "p",
                         "config": {"retriever": "llm_rerank", "generator_model": "gpt-4o-mini"}},
            "metrics": {"retriever.contextual_recall.avg_score": 0.8}}
    meta = {"prompt_hash": "p", "config": {"retriever": "llm_rerank", "generator_model": "gpt-5.4-mini",
                                           "generator_reasoning": "none"}}
    assert "retrieval_judges" in reusable(base, meta)
