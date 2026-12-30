from langchain_core.documents import Document

from evaluation.run import score_answer
from src.rag_pipeline import INSUFFICIENT_CONTEXT, RagAnswer, SourceReference
from src.retriever import SearchResult


def test_scoring_distinguishes_retrieval_from_answer_completeness():
    document = Document(
        page_content="The tower is 53 metres high. The temple was completed in 1035.",
        metadata={"site_name": "Example Temple", "source_url": "https://example.com/inscription"},
    )
    source = SourceReference("250", "Example Temple", "https://example.com/inscription")
    hit = SearchResult("chunk", document.page_content, 0.1, {
        "site_id": source.site_id, "site_name": source.site_name,
        "source_url": source.source_url, "start_index": 0,
    })
    question = {
        "category": "factual",
        "required_evidence": [
            {"site_id": "250", "phrase": "53 metres"},
            {"site_id": "250", "phrase": "completed in 1035"},
        ],
    }
    answer = RagAnswer("“The tower is 53 metres high.” [1]", (source,), (hit,))
    scores = score_answer(question, answer, {"250": document})
    assert scores["all_required_evidence_at_k"]
    assert not scores["answer_correct"]
    assert [entry["included_in_answer"] for entry in scores["evidence"]] == [True, False]
    assert scores["excerpts"][0]["citation_correct"]

    wrong_source = SourceReference("250", "Example Temple", "https://example.com/other")
    bad = score_answer(question, RagAnswer(answer.text, (wrong_source,), (hit,)), {"250": document})
    assert bad["excerpts"][0]["grounded"]
    assert not bad["excerpts"][0]["citation_correct"]


def test_partially_supported_questions_require_abstention():
    question = {"category": "partially_unsupported", "required_evidence": []}
    assert score_answer(question, RagAnswer(INSUFFICIENT_CONTEXT), {})["answer_correct"]
    assert not score_answer(question, RagAnswer("“Unsupported claim.” [1]"), {})["answer_correct"]
