from pathlib import Path
import sys
from unittest.mock import Mock

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from ollama import ResponseError
import pytest

from src import rag_pipeline as rag
from src.retriever import SearchResult


@pytest.fixture
def pipeline(monkeypatch):
    hits = [
        SearchResult("252-600-100-1", "The Taj Mahal is built of white marble.", 0.8, {
            "site_id": "252", "site_name": "Taj Mahal", "start_index": 0,
            "source_url": "https://whc.unesco.org/en/list/252/",
        }),
        SearchResult("251-600-100-1", "Agra Fort is built of red sandstone.", 0.9, {
            "site_id": "251", "site_name": "Agra Fort", "start_index": 0,
            "source_url": "https://whc.unesco.org/en/list/251/",
        }),
    ]
    retriever = Mock()
    retriever.search.return_value = hits
    selector = Mock()
    chat = Mock()
    chat.with_structured_output.return_value = RunnableLambda(selector)
    monkeypatch.setattr(rag, "Retriever", lambda db_dir: retriever)
    monkeypatch.setattr(rag, "ChatOllama", lambda **kwargs: chat)
    return rag.RagPipeline(), retriever, selector


def test_prompt_and_answer_use_retrieved_evidence_and_canonical_citations(pipeline):
    rag_pipeline, retriever, selector = pipeline
    selector.return_value = rag.EvidenceSelection(evidence_ids=[2, 1, 2])
    question = "Compare both building materials."
    answer = rag_pipeline.answer(question, top_k=2)

    retriever.search.assert_called_once_with(question, 2)
    messages = selector.call_args.args[0].to_messages()
    assert question in messages[-1].content
    assert '"site_id": "252"' in messages[-1].content
    assert '"id": 2' in messages[-1].content
    assert "white marble" in messages[-1].content
    assert answer.text.splitlines() == [
        "“Agra Fort is built of red sandstone.” [1]",
        "“The Taj Mahal is built of white marble.” [2]",
    ]
    assert [source.source_url for source in answer.sources] == [
        "https://whc.unesco.org/en/list/251/",
        "https://whc.unesco.org/en/list/252/",
    ]
    assert answer.passages == tuple(retriever.search.return_value)


def test_empty_selection_abstains_even_with_retrieved_chunks(pipeline):
    rag_pipeline, retriever, selector = pipeline
    selector.return_value = rag.EvidenceSelection(evidence_ids=[])
    answer = rag_pipeline.answer("What is today's entry fee?")
    assert answer == rag.RagAnswer(
        rag.INSUFFICIENT_CONTEXT, passages=tuple(retriever.search.return_value)
    )


def test_no_retrieved_context_abstains_without_calling_ollama(pipeline):
    rag_pipeline, retriever, selector = pipeline
    retriever.search.return_value = []
    assert rag_pipeline.answer("Which site has carved wheels?") == rag.RagAnswer(rag.INSUFFICIENT_CONTEXT)
    selector.assert_not_called()


def test_partial_sentences_at_chunk_boundaries_are_excluded():
    hit = SearchResult(
        "250-600-100-2", "movement of the tower. The sanctuary is intact. Its lower",
        0.1, {"start_index": 300, "site_id": "250", "site_name": "Chola Temples",
              "source_url": "https://whc.unesco.org/en/list/250/"},
    )
    candidates = rag._evidence_candidates((hit, hit))
    assert [text for text, _ in candidates] == ["The sanctuary is intact."]


def test_possessive_evidence_keeps_preceding_sentence():
    antecedent = "The Example Temple was completed in 1035."
    sentence = "Its tower rises 53 metres."
    hit = SearchResult(
        "250-600-100-1", f"{antecedent} {sentence}", 0.1,
        {"start_index": 0, "site_id": "250", "site_name": "Chola Temples",
         "source_url": "https://whc.unesco.org/en/list/250/"},
    )
    candidates = rag._evidence_candidates((hit,))
    assert [text for text, _ in candidates] == [antecedent, hit.text]


@pytest.mark.parametrize("bad_ids", [[0], [3], [1, 99], [-1]])
def test_fabricated_evidence_ids_fail_closed(pipeline, bad_ids):
    rag_pipeline, _, selector = pipeline
    selector.return_value = rag.EvidenceSelection(evidence_ids=bad_ids)
    with pytest.raises(rag.RagModelError, match="outside the retrieved passages"):
        rag_pipeline.answer("What is Agra Fort made of?")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ConnectionError("offline"), "Could not reach Ollama"),
        (httpx.ReadTimeout("timed out"), "Could not reach Ollama"),
        (ResponseError("model not found", 404), "could not run llama3.2:3b"),
        (OutputParserException("malformed"), "invalid evidence selection"),
    ],
)
def test_ollama_errors_are_reported_without_an_answer(pipeline, error, message):
    rag_pipeline, _, selector = pipeline
    selector.side_effect = error
    with pytest.raises(rag.RagModelError, match=message):
        rag_pipeline.answer("What is the Taj Mahal made of?")


def test_empty_query_is_rejected_before_retrieval(pipeline):
    rag_pipeline, retriever, selector = pipeline
    with pytest.raises(ValueError, match="non-empty question"):
        rag_pipeline.answer(" \t")
    retriever.search.assert_not_called()
    selector.assert_not_called()


def test_cli_reports_a_missing_index(tmp_path: Path, monkeypatch, capsys):
    missing = tmp_path / "missing"
    monkeypatch.setattr(sys, "argv", ["rag_pipeline", "What is in Agra?", "--db-dir", str(missing)])
    with pytest.raises(SystemExit) as exit_info:
        rag.main()
    assert exit_info.value.code == 1
    error = capsys.readouterr().err
    assert "No HeritageLens index" in error
    assert "python -m src.indexing" in error
    assert not missing.exists()
