"""Streamlit interface for the local HeritageLens RAG pipeline."""

from dataclasses import dataclass

import streamlit as st

from src.indexing import IndexUnavailableError
from src.rag_pipeline import RagAnswer, RagModelError, RagPipeline


EXAMPLE_QUESTIONS = (
    "What material was used to build the Taj Mahal?",
    "Which religions are represented at Ellora Caves?",
    "Compare the building materials used for the Taj Mahal and Agra Fort.",
)

STYLES = """
<style>
    .stApp {
        --heritage-ink: #232e47;
        --heritage-muted: #646977;
        --heritage-line: #e5dfd2;
        --heritage-brass: #b4854e;
        --heritage-serif: "Palatino Linotype", Palatino, Georgia, serif;
    }
    [data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] {
        max-width: 51rem;
        padding-inline: clamp(1rem, 3vw, 2rem);
    }
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.6rem;
        padding-bottom: 0.5rem;
    }
    [data-testid="stBottomBlockContainer"] {
        padding-top: 0.65rem;
        padding-bottom: max(1rem, env(safe-area-inset-bottom));
    }
    [data-testid="stChatInput"] textarea {
        font-size: 1rem;
    }
    [data-testid="stChatInput"] > div {
        border-radius: 1rem;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        border-right: 1px solid #303b54;
    }
    .heritage-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding-block: 0.45rem 0.25rem;
        color: #fff8e8;
        font: 1.55rem/1.1 var(--heritage-serif);
        white-space: nowrap;
    }
    .heritage-mark {
        display: inline-block;
        box-sizing: border-box;
        flex: 0 0 auto;
        width: 1.45rem;
        height: 1.55rem;
        border: 1px solid #d7ae74;
        border-radius: 0.9rem 0.9rem 0.22rem 0.22rem;
        background: #303b54;
        box-shadow: inset 0 0 0 3px #202b46, inset 0 0 0 4px #a98a60;
    }
    .st-key-new_chat button {
        justify-content: flex-start;
        min-height: 2.8rem;
        padding-inline: 0.75rem;
        border-color: #d7ae74;
        background: #e9c38e;
        color: #202b46;
        font-weight: 600;
    }
    .st-key-new_chat button:hover {
        border-color: #f5d9b4;
        background: #f1d3ab;
        color: #202b46;
    }
    .st-key-knowledge_base {
        padding-top: 0.9rem;
        border-top: 1px solid #495571;
        margin-top: 0.9rem;
    }
    .st-key-knowledge_base p {
        font-size: 0.875rem;
        line-height: 1.45;
    }
    .st-key-knowledge_base [data-testid="stCaptionContainer"] {
        color: #d0cdd0;
    }
    .heritage-welcome {
        padding-top: clamp(1.4rem, 8vh, 4.2rem);
        text-align: center;
    }
    .heritage-welcome .heritage-mark {
        width: 2.75rem;
        height: 2.9rem;
        border-radius: 1.6rem 1.6rem 0.34rem 0.34rem;
    }
    .heritage-welcome h1 {
        margin: 0.65rem 0 0.5rem;
        padding: 0;
        color: var(--heritage-ink);
        font: 400 clamp(2.6rem, 7vw, 4.15rem)/1.05 var(--heritage-serif);
        letter-spacing: -0.04em;
    }
    .heritage-welcome p {
        margin: 0 auto;
        max-width: 35ch;
        color: var(--heritage-muted);
        font-size: 1rem;
        line-height: 1.55;
    }
    .st-key-examples {
        width: min(100%, 35rem);
        margin: 0.7rem auto 0;
    }
    .st-key-examples button {
        justify-content: flex-start;
        min-height: 2.8rem;
        padding: 0.55rem 0.8rem;
        border: 1px solid var(--heritage-line);
        border-radius: 0.65rem;
        background: #fffdf8;
        color: var(--heritage-ink);
        text-align: left;
    }
    .st-key-examples button:hover {
        border-color: var(--heritage-brass);
        background: #f7f0e3;
        color: var(--heritage-ink);
    }
    .st-key-examples button > div,
    .st-key-examples button [data-has-shortcut] {
        width: 100%;
    }
    .st-key-examples button [data-has-shortcut] {
        justify-content: space-between;
    }
    .st-key-examples button p {
        white-space: normal;
        overflow-wrap: anywhere;
        text-align: left;
    }
    .st-key-examples button:focus-visible, .st-key-new_chat button:focus-visible {
        outline: 2px solid var(--heritage-brass);
        outline-offset: 2px;
    }
    [data-testid="stLayoutWrapper"]:has(> .st-key-thread) {
        flex-basis: max(10rem, calc(100dvh - 9.75rem));
    }
    .st-key-thread {
        scrollbar-width: thin;
    }
    [data-testid="stMainBlockContainer"]:has(.st-key-thread) :is(.heritage-welcome, .st-key-examples) {
        display: none;
    }
    .st-key-thread [data-testid="stChatMessage"] {
        align-items: flex-start;
        gap: 0.7rem;
        padding: 0.2rem 0;
        background: transparent;
    }
    .st-key-thread [data-testid^="stChatMessageAvatar"] {
        width: 2rem;
        height: 2rem;
        flex: 0 0 2rem;
        border-radius: 0.65rem;
        background: #23314e;
        color: #f1d2a1;
    }
    .st-key-thread [data-testid^="stChatMessageAvatar"] [data-testid="stIconMaterial"] {
        color: inherit;
    }
    .st-key-thread [data-testid="stChatMessageContent"] {
        min-width: 0;
        max-width: 42rem;
        margin: 0;
        overflow-wrap: anywhere;
    }
    [class*="st-key-user-turn-"] [data-testid="stChatMessage"] {
        flex-direction: row-reverse;
        justify-content: flex-start;
    }
    [class*="st-key-user-turn-"] [data-testid^="stChatMessageAvatar"] {
        background: #e6eaf4;
        color: var(--heritage-ink);
    }
    [class*="st-key-user-turn-"] [data-testid="stChatMessageContent"] {
        width: fit-content;
        flex: 0 1 auto;
        max-width: min(76%, 35rem);
        padding: 0.65rem 0.9rem;
        border-radius: 1rem 0.28rem 1rem 1rem;
        background: #e9edf6;
    }
    .st-key-thread [data-testid="stText"] {
        white-space: pre-wrap;
        font-family: inherit;
        line-height: 1.5;
    }
    .st-key-thread [data-testid="stExpander"] {
        max-width: 100%;
    }
    .st-key-thread [data-testid="stExpander"] details {
        border-color: var(--heritage-line);
        border-radius: 0.6rem;
    }
    .st-key-thread [data-testid="stExpander"] summary {
        min-height: 2.4rem;
        padding-block: 0.35rem;
    }
    @media (max-width: 640px) {
        .heritage-welcome {
            padding-top: clamp(0.8rem, 5vh, 2rem);
        }
        .st-key-thread [data-testid="stChatMessage"] {
            gap: 0.5rem;
        }
        .st-key-thread [data-testid^="stChatMessageAvatar"] {
            width: 1.75rem;
            height: 1.75rem;
            flex-basis: 1.75rem;
        }
        [class*="st-key-user-turn-"] [data-testid="stChatMessageContent"] {
            max-width: 83%;
        }
    }
</style>
"""

BRAND = """
<div class="heritage-brand">
    <span class="heritage-mark" aria-hidden="true"></span>
    <span>HeritageLens</span>
</div>
"""

WELCOME = """
<section class="heritage-welcome">
    <span class="heritage-mark" aria-hidden="true"></span>
    <h1>HeritageLens</h1>
    <p>Explore India’s World Heritage sites through cited UNESCO descriptions.</p>
</section>
"""


@dataclass(frozen=True)
class ChatTurn:
    question: str
    response: RagAnswer | str


def get_pipeline() -> RagPipeline:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RagPipeline()
    return st.session_state.pipeline


def queue_example(question: str) -> None:
    st.session_state.pending_question = question


def clear_chat() -> None:
    st.session_state.turns = []
    st.session_state.pop("pending_question", None)
    st.session_state.chat_id = st.session_state.get("chat_id", 0) + 1


def show_sidebar() -> None:
    with st.sidebar:
        st.html(BRAND)
        st.button("New Chat", key="new_chat", icon=":material/add:", on_click=clear_chat, width="stretch")
        with st.container(key="knowledge_base", gap="xsmall"):
            st.markdown("**Knowledge base**")
            st.caption("Official English descriptions of World Heritage sites in India.")
            st.markdown("[UNESCO World Heritage Centre](https://whc.unesco.org/en/list/)")


def show_welcome() -> None:
    st.html(WELCOME)
    with st.container(key="examples", gap="xsmall"):
        for question in EXAMPLE_QUESTIONS:
            st.button(
                question, on_click=queue_example, args=(question,), width="stretch",
                icon=":material/arrow_outward:", icon_position="right", wrap=True,
            )


def show_question(question: str, index: int) -> None:
    with st.container(key=f"user-turn-{index}"):
        with st.chat_message("user", avatar=":material/person:"):
            st.text(question)


def show_answer(turn: ChatTurn) -> None:
    answer = turn.response
    if isinstance(answer, str):
        st.error(answer)
        return
    if answer.sources:
        st.markdown(answer.text.replace("\n", "\n\n"))
        links = [
            f"[{number}. {source.site_name}]({source.source_url})"
            for number, source in enumerate(answer.sources, start=1)
        ]
        st.caption("UNESCO sources")
        st.markdown("  ·  ".join(links))
    else:
        st.info(answer.text)

    if answer.passages:
        with st.expander(f"Retrieved passages ({len(answer.passages)})"):
            st.caption("Passages are ordered by cosine distance. A smaller distance means a closer match.")
            for rank, passage in enumerate(answer.passages, start=1):
                if rank > 1:
                    st.divider()
                metadata = passage.metadata
                st.markdown(f"**{rank}. {metadata['site_name']}**")
                st.caption(
                    f"{metadata['state']} | UNESCO {metadata['site_id']} | "
                    f"Chunk {passage.chunk_id} | Cosine distance {passage.distance:.3f}"
                )
                st.markdown(passage.text)
                st.markdown(f"[Source description]({metadata['source_url']}) · {metadata['license']}")


def main() -> None:
    st.set_page_config(
        page_title="HeritageLens", page_icon="🏛️", layout="wide", initial_sidebar_state="auto"
    )
    st.html(STYLES)
    show_sidebar()
    turns = st.session_state.setdefault("turns", [])
    chat_id = st.session_state.get("chat_id", 0)
    entered = st.chat_input("Ask about an Indian heritage site", key=f"heritage_question_{chat_id}")
    example = st.session_state.pop("pending_question", None)
    question = entered if entered is not None else example
    if question is not None:
        question = question.strip()
        if not question:
            st.warning("Enter a question about an Indian heritage site.")

    if not turns and not question:
        show_welcome()
        return

    with st.container(key="thread", height=500, border=False, gap="medium", autoscroll=True):
        for index, turn in enumerate(turns):
            show_question(turn.question, index)
            with st.chat_message("assistant", avatar=":material/temple_hindu:"):
                show_answer(turn)

        if question:
            show_question(question, len(turns))
            with st.chat_message("assistant", avatar=":material/temple_hindu:"):
                try:
                    with st.spinner("Looking up UNESCO descriptions…"):
                        turn = ChatTurn(question, get_pipeline().answer(question))
                except (IndexUnavailableError, RagModelError, ValueError) as exc:
                    turn = ChatTurn(question, str(exc))
                except OSError:
                    turn = ChatTurn(question, "Could not read the local data. Check the project and index files.")
                turns.append(turn)
                show_answer(turn)


if __name__ == "__main__":
    main()
