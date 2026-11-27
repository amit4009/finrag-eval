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
