from evals.run_suite import AnswerOnce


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
