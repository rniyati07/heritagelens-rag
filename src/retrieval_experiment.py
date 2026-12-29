"""Compare character chunk sizes using a small evidence-based retrieval benchmark."""

from statistics import mean

import numpy as np

from .chunking import CHUNK_CONFIGURATIONS, chunk_documents
from .document_loader import load_documents
from .embeddings import (
    create_embeddings,
    load_tokenizer,
    validate_input_lengths,
    validate_vectors,
)


# Each question specifies a site and the phrases that must appear together
# in one chunk to count as complete evidence.
QUESTIONS = (
    ("How does the Qutb Minar's width change from its base to its peak?", "233",
     ("2.75 m in diameter at its peak", "14.32 m at its base")),
    ("Which two religions are represented at the Khajuraho temples?", "240",
     ("two different religions", "Hinduism and Jainism")),
    ("Who conquered Hampi in 1565, and how long did the pillaging last?", "241",
     ("Deccan Muslim confederacy in 1565", "pillaged over a period of six months")),
    ("When were the earliest Buddhist caves at Ajanta made, and in which period were decorated caves added?", "242",
     ("2nd and 1st centuries B.C.", "During the Gupta period", "richly decorated caves were added")),
    ("What kind of rock were the Ellora caves cut into, and which three religions had sanctuaries there?", "243",
     ("high basalt cliff", "Buddhism, Hinduism and Jainism")),
    ("How many wheels and horses does the sun god's chariot at Konark have?", "246",
     ("24 wheels", "six horses")),
    ("At Mahabalipuram, what are rathas and mandapas?", "249",
     ("rathas (temples in the form of chariots)", "mandapas (cave sanctuaries)")),
    ("Who built the Airavatesvara temple complex at Darasuram, and how tall is its tower?", "250",
     ("The Airavatesvara temple complex", "built by Rajaraja II", "24-m vimana")),
    ("What kinds of buildings were within Agra Fort, and what was one of its audience halls called?", "251",
     ("palaces", "audience halls, such as the Diwan-i-Khas", "mosques")),
    ("Who ordered the construction of the Taj Mahal and whom was it built to commemorate?", "252",
     ("Shah Jahan", "in memory of his favourite wife")),
)


def run_experiment() -> None:
    """Print chunk statistics, token checks, and source and evidence hit rates."""
    documents = load_documents()
    source_text = {document.metadata["site_id"]: document.page_content for document in documents}
    for _, site_id, phrases in QUESTIONS:
        if not all(phrase in source_text[site_id] for phrase in phrases):
            raise ValueError(f"Missing benchmark evidence in site {site_id}.")

    model = create_embeddings()
    tokenizer = load_tokenizer()
    query_texts = [question for question, _, _ in QUESTIONS]
    query_tokens = validate_input_lengths(tokenizer, query_texts)
    queries = validate_vectors(
        [model.embed_query(question) for question in query_texts],
        expected_count=len(query_texts),
    )
    print(f"Queries: {len(queries)} valid {queries.shape[1]}D vectors, "
          f"{min(query_tokens)}-{max(query_tokens)} tokens")
    print("Chars/overlap | Chunks | Chars min/mean/max | Tokens min/max | "
          "Source @1/@3 | Evidence in corpus/@1/@3 | Evidence MRR")

    for size, overlap in CHUNK_CONFIGURATIONS:
        chunks = chunk_documents(documents, chunk_size=size, chunk_overlap=overlap)
        texts = [chunk.page_content for chunk in chunks]
        lengths = [len(text) for text in texts]
        tokens = validate_input_lengths(tokenizer, texts)
        vectors = validate_vectors(model.embed_documents(texts), expected_count=len(chunks))
        # Vectors have unit length, so matrix multiplication gives cosine similarity.
        scores = queries @ vectors.T
        source_ranks = []
        evidence_ranks = []
        missing_evidence = []
        for (_, site_id, phrases), row in zip(QUESTIONS, scores, strict=True):
            source_rank = evidence_rank = 0
            for rank, index in enumerate(np.argsort(-row, kind="stable"), start=1):
                chunk = chunks[index]
                if chunk.metadata["site_id"] == site_id:
                    source_rank = source_rank or rank
                    if all(phrase in chunk.page_content for phrase in phrases):
                        evidence_rank = rank
                        break
            source_ranks.append(source_rank)
            evidence_ranks.append(evidence_rank)
            if not evidence_rank:
                missing_evidence.append(site_id)

        source_at_1 = source_ranks.count(1)
        source_at_3 = sum(0 < rank <= 3 for rank in source_ranks)
        evidence_at_1 = evidence_ranks.count(1)
        evidence_at_3 = sum(0 < rank <= 3 for rank in evidence_ranks)
        evidence_available = len(QUESTIONS) - len(missing_evidence)
        evidence_mrr = mean(1 / rank if rank else 0 for rank in evidence_ranks)
        print(
            f"{size}/{overlap} | {len(chunks)} | {min(lengths)}/{mean(lengths):.1f}/{max(lengths)} "
            f"| {min(tokens)}/{max(tokens)} | {source_at_1}/{source_at_3} "
            f"| {evidence_available}/{evidence_at_1}/{evidence_at_3} | {evidence_mrr:.3f}"
        )
        if missing_evidence:
            print(f"  Split evidence at sites {', '.join(missing_evidence)}")


if __name__ == "__main__":
    run_experiment()
