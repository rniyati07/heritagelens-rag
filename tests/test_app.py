from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src import rag_pipeline
from src.indexing import IndexUnavailableError
from src.rag_pipeline import INSUFFICIENT_CONTEXT, RagAnswer, RagModelError, SourceReference
from src.retriever import SearchResult


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
TAJ_URL = "https://whc.unesco.org/en/list/252/"
TAJ_PASSAGE = SearchResult(
    "252-600-100-1", "The Taj Mahal is built of white marble.", 0.346,
    {"site_id": "252", "site_name": "Taj Mahal", "state": "Uttar Pradesh",
     "source_url": TAJ_URL, "license": "CC BY-SA 4.0"},
)


@pytest.fixture
def app(monkeypatch):
    pipeline = Mock()
    pipeline.answer.return_value = RagAnswer(
        "“The Taj Mahal is built of white marble.” [1]",
        (SourceReference("252", "Taj Mahal", TAJ_URL),),
        (TAJ_PASSAGE,),
    )
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(rag_pipeline, "RagPipeline", factory)
    return AppTest.from_file(str(APP_PATH)).run(), factory, pipeline


def test_example_and_chat_input_reuse_pipeline_and_render_evidence(app):
    ui, factory, pipeline = app
    assert not ui.exception
    factory.assert_not_called()
    assert ui.sidebar.button(key="new_chat").label == "New Chat"
    assert any(entry.value == "**Knowledge base**" for entry in ui.sidebar.markdown)
    example_button = next(button for button in ui.button if button.label.startswith("What material"))
    example = example_button.label
    example_button.click().run()

    assert not ui.exception
    pipeline.answer.assert_called_once_with(example)
    assert len(ui.chat_message) == 2
    assert any("white marble" in entry.value for entry in ui.markdown)
    assert any(f"[1. Taj Mahal]({TAJ_URL})" in entry.value for entry in ui.markdown)
    assert ui.expander[0].label == "Retrieved passages (1)"
    assert any("252-600-100-1" in entry.value for entry in ui.caption)

    ui.chat_input[0].set_value("Who built it?").run()
    assert len(ui.chat_message) == 4
    assert pipeline.answer.call_args.args == ("Who built it?",)
    factory.assert_called_once_with()

    ui.sidebar.button(key="new_chat").click().run()
    assert not ui.chat_message
    assert any(button.label == example for button in ui.button)
    assert pipeline.answer.call_count == 2
    assert ui.chat_input[0].key == "heritage_question_1"


def test_insufficient_context_keeps_retrieval_available(app):
    ui, _, pipeline = app
    pipeline.answer.return_value = RagAnswer(INSUFFICIENT_CONTEXT, passages=(TAJ_PASSAGE,))
    ui.chat_input[0].set_value("What is today's entry fee?").run()
    assert ui.info[0].value == INSUFFICIENT_CONTEXT
    assert len(ui.expander) == 1
    assert not any(entry.value == "UNESCO sources" for entry in ui.caption)


def test_blank_input_does_not_initialize_pipeline(app):
    ui, factory, _ = app
    ui.chat_input[0].set_value("   ").run()
    assert ui.warning[0].value == "Enter a question about an Indian heritage site."
    assert not ui.chat_message
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("error", "during_init"),
    [
        (IndexUnavailableError("No HeritageLens index. Run python -m src.indexing."), True),
        (RagModelError("Could not reach Ollama. Check that Ollama is running."), False),
        (ValueError("MiniLM allows 256 tokens."), False),
    ],
)
def test_operational_errors_are_shown_in_chat(app, error, during_init):
    ui, factory, pipeline = app
    if during_init:
        factory.side_effect = error
    else:
        pipeline.answer.side_effect = error
    ui.chat_input[0].set_value("What is the Taj Mahal made of?").run()
    assert not ui.exception
    assert ui.error[0].value == str(error)
    assert ui.sidebar.button(key="new_chat").label == "New Chat"
