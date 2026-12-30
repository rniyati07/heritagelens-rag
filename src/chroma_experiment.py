"""Evaluate the persisted index on Phase 4 questions and exploratory queries."""

from statistics import mean

from .retrieval_experiment import QUESTIONS
from .retriever import Retriever, SearchResult


PARAPHRASES = (
    ("What are the measurements across the Delhi minaret at the bottom and at the top?", "233",
     ("2.75 m in diameter at its peak", "14.32 m at its base")),
    ("What faiths shared the rock-cut complex near Aurangabad, and what stone was excavated?", "243",
     ("high basalt cliff", "Buddhism, Hinduism and Jainism")),
    ("At the Pallava coastal site, which structures resemble vehicles and which are carved caverns?", "249",
     ("rathas (temples in the form of chariots)", "mandapas (cave sanctuaries)")),
)

MULTI_SITE = (
    ("Compare when the caves at Ajanta were first started with the religions represented at Ellora.",
     (("242", ("2nd and 1st centuries B.C.",)), ("243", ("Buddhism, Hinduism and Jainism",)))),
    ("Compare the building materials used for the Taj Mahal and Agra Fort.",
     (("252", ("white marble",)), ("251", ("red sandstone",)))),
)

OUT_OF_SCOPE = (
    "What is the current entry fee for the Taj Mahal?",
    "How do I replace a bicycle chain?",
)


def _evidence_rank(results: list[SearchResult], site_id: str, phrases: tuple[str, ...]) -> int:
    return next(
        (rank for rank, hit in enumerate(results, start=1)
         if hit.metadata["site_id"] == site_id and all(phrase in hit.text for phrase in phrases)),
        0,
    )


def run_experiment() -> None:
    retriever = Retriever()
    source_ranks = []
    evidence_ranks = []
    for question, site_id, phrases in QUESTIONS:
        results = retriever.search(question)
        source_ranks.append(_evidence_rank(results, site_id, ()))
        evidence_ranks.append(_evidence_rank(results, site_id, phrases))

    print(f"Opened {retriever.collection.count()} chunks. Benchmark questions: {len(QUESTIONS)}.")
    for label, ranks in (("Source", source_ranks), ("Complete evidence", evidence_ranks)):
        top_three = sum(0 < rank <= 3 for rank in ranks)
        top_four = sum(rank > 0 for rank in ranks)
        mrr = mean(1 / rank if rank else 0 for rank in ranks)
        print(f"{label} hits @1/@3/@4: {ranks.count(1)}/{top_three}/{top_four}; MRR@4 {mrr:.3f}")

    for question, site_id, phrases in PARAPHRASES:
        results = retriever.search(question)
        rank = _evidence_rank(results, site_id, phrases)
        print(f"Paraphrase: {question}\n  Site {site_id} evidence rank {rank or 'missing'}; "
              f'top hit {results[0].metadata["site_id"]} at distance {results[0].distance:.3f}')

    for question, expected in MULTI_SITE:
        results = retriever.search(question)
        ranks = ", ".join(
            f"{site_id} at rank {_evidence_rank(results, site_id, phrases) or 'missing'}"
            for site_id, phrases in expected
        )
        print(f"Multi-site: {question}\n  Evidence {ranks}")

    for question in OUT_OF_SCOPE:
        closest = retriever.search(question)[0]
        print(f"Out of scope: {question}\n  Closest: {closest.metadata['site_name']} "
              f"at distance {closest.distance:.3f}")


if __name__ == "__main__":
    run_experiment()
