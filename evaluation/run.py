"""Run and score the frozen HeritageLens evaluation against the local RAG pipeline."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
from statistics import mean, median
from time import perf_counter

from ollama import Client

from src.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.document_loader import load_documents
from src.embeddings import MODEL_NAME as EMBEDDING_MODEL, MODEL_REVISION
from src.rag_pipeline import (
    INSUFFICIENT_CONTEXT,
    MODEL_NAME,
    OLLAMA_URL,
    RagModelError,
    RagPipeline,
    _evidence_candidates,
)
from src.retriever import DEFAULT_TOP_K


EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
EXPECTED_COUNTS = {
    "factual": 10, "paraphrased": 4, "multi_site": 3, "unsupported": 2,
    "partially_unsupported": 1,
}
EXCERPT = re.compile(r"“(.+)” \[(\d+)\]")
ANSWERABLE = {"factual", "paraphrased", "multi_site"}


def load_questions(documents):
    questions = [json.loads(line) for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()]
    if Counter(item["category"] for item in questions) != EXPECTED_COUNTS:
        raise ValueError("The evaluation does not have the expected category counts.")
    for field in ("id", "question"):
        if len({item[field] for item in questions}) != len(questions):
            raise ValueError(f"Duplicate evaluation {field}.")
    for item in questions:
        for evidence in item["required_evidence"]:
            site_id, phrase = evidence["site_id"], evidence["phrase"]
            if phrase.casefold() not in documents[site_id].page_content.casefold():
                raise ValueError(f'{item["id"]}: evidence not found in UNESCO site {site_id}: {phrase}')
    return questions


def score_answer(question, answer, documents):
    required = question["required_evidence"]
    expected_sites = {evidence["site_id"] for evidence in required}
    retrieved = [
        (hit.metadata["site_id"], hit.text) for hit in answer.passages
    ]
    candidates = [(source.site_id, text) for text, source in _evidence_candidates(answer.passages)]
    ranked_sites = [site_id for site_id, _ in retrieved]
    retrieved_evidence = []
    for evidence in required:
        site_id, phrase = evidence["site_id"], evidence["phrase"].casefold()
        ranks = [
            rank for rank, (source, text) in enumerate(retrieved, start=1)
            if source == site_id and phrase in text.casefold()
        ]
        retrieved_evidence.append({
            **evidence,
            "first_retrieval_rank": ranks[0] if ranks else None,
            "presented_to_model": any(
                source == site_id and phrase in text.casefold() for source, text in candidates
            ),
        })

    abstained = answer.text == INSUFFICIENT_CONTEXT and not answer.sources
    excerpts = []
    covered = set()
    for line in ([] if abstained else answer.text.splitlines()):
        match = EXCERPT.fullmatch(line)
        if not match:
            excerpts.append({
                "text": line, "grounded": False, "citation_correct": False, "relevant": False,
            })
            continue
        text, number = match[1], int(match[2])
        source = answer.sources[number - 1] if 1 <= number <= len(answer.sources) else None
        matches = {
            index for index, evidence in enumerate(required)
            if source and source.site_id == evidence["site_id"]
            and evidence["phrase"].casefold() in text.casefold()
        }
        grounded = any(text in passage for _, passage in retrieved)
        cited_document = documents.get(source.site_id) if source else None
        citation_correct = (
            cited_document is not None
            and source.site_name == cited_document.metadata["site_name"]
            and source.source_url == cited_document.metadata["source_url"]
            and any(site_id == source.site_id and text in passage for site_id, passage in retrieved)
        )
        if citation_correct:
            covered.update(matches)
        excerpts.append({
            "text": text, "citation_number": number,
            "cited_site_id": source.site_id if source else None,
            "grounded": grounded, "citation_correct": citation_correct, "relevant": bool(matches),
        })

    answerable = question["category"] in ANSWERABLE
    all_retrieved = all(item["first_retrieval_rank"] is not None for item in retrieved_evidence)
    all_covered = len(covered) == len(required)
    answer_correct = (
        not abstained and all_covered and bool(excerpts)
        and all(item["grounded"] and item["citation_correct"] for item in excerpts)
    ) if answerable else abstained
    return {
        "target_site_at_1": bool(ranked_sites and ranked_sites[0] in expected_sites) if expected_sites else None,
        "all_target_sites_at_k": expected_sites <= set(ranked_sites) if expected_sites else None,
        "all_required_evidence_at_k": all_retrieved if required else None,
        "evidence": [
            {**item, "included_in_answer": index in covered}
            for index, item in enumerate(retrieved_evidence)
        ],
        "abstained": abstained,
        "answer_correct": answer_correct,
        "excerpts": excerpts,
    }


def summarize(rows):
    answerable = [row for row in rows if row["category"] in ANSWERABLE]
    unsupported = [row for row in rows if row["category"] not in ANSWERABLE]
    excerpts = [item for row in rows for item in (row["scores"] or {}).get("excerpts", [])]
    latencies = sorted(row["elapsed_seconds"] for row in rows)

    def tally(items, key):
        return {
            "passed": sum(bool((row["scores"] or {}).get(key)) for row in items),
            "total": len(items),
        }

    return {
        "completed": len(rows),
        "runtime_errors": sum("error" in row for row in rows),
        "answerable_target_site_at_1": tally(answerable, "target_site_at_1"),
        "answerable_all_target_sites_at_k": tally(answerable, "all_target_sites_at_k"),
        "answerable_all_required_evidence_at_k": tally(answerable, "all_required_evidence_at_k"),
        "answer_correctness": tally(answerable, "answer_correct"),
        "correctness_by_category": {
            category: tally([row for row in rows if row["category"] == category], "answer_correct")
            for category in EXPECTED_COUNTS
        },
        "unsupported_abstention": tally(unsupported, "abstained"),
        "relevant_excerpts": sum(item["relevant"] for item in excerpts),
        "grounded_excerpts": sum(item["grounded"] for item in excerpts),
        "correctly_cited_excerpts": sum(item["citation_correct"] for item in excerpts),
        "total_excerpts": len(excerpts),
        "latency_seconds": {
            "mean": round(mean(latencies), 3), "median": round(median(latencies), 3),
            "p95_nearest_rank": latencies[math.ceil(0.95 * len(latencies)) - 1],
            "min": latencies[0], "max": latencies[-1],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "results.json")
    parser.add_argument(
        "--retry-interrupted", type=Path,
        help="Continue a saved run and retry errors whose wall time exceeded the Ollama timeout.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output to keep past runs.")

    documents = {document.metadata["site_id"]: document for document in load_documents()}
    questions = load_questions(documents)
    ollama = Client(host=OLLAMA_URL, timeout=10)
    model = next(item for item in ollama.list().models if item.model == MODEL_NAME)
    setup_start = perf_counter()
    pipeline = RagPipeline()
    results = {
        "run": {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "question_sha256": sha256(QUESTIONS_PATH.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "ollama_model": MODEL_NAME, "ollama_digest": model.digest,
            "embedding_model": EMBEDDING_MODEL, "embedding_revision": MODEL_REVISION,
            "chunk_size": DEFAULT_CHUNK_SIZE, "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
            "top_k": DEFAULT_TOP_K,
            "setup_seconds": round(perf_counter() - setup_start, 3),
            "scoring": {
                "retrieval": "Top-1 is any expected site first. Top-k completeness requires all sites or all literal gold anchors across the slot, respectively. Unsupported cases are excluded from aggregate retrieval.",
                "correctness": "Answerable cases require all literal gold evidence anchors in correctly cited quotes from the retrieved passages. Off-topic but supported quotes lower relevance separately.",
                "relevance": "An excerpt is relevant if it contains at least one gold anchor for its cited site. This conservative automatic proxy can miss useful surrounding context.",
                "grounding": "An excerpt must occur verbatim in a retrieved passage.",
                "citations": "Each excerpt must appear verbatim in a retrieved passage for that source; its citation number, site name and URL must agree with the manifest.",
                "unsupported": "Exact pipeline abstention with no cited sources, including the partially supported case.",
                "latency": "Wall-clock time for each sequential pipeline.answer call including retrieval and Ollama; setup and grading are excluded.",
            },
        },
        "rows": [],
    }
    prior_rows = {}
    if args.retry_interrupted:
        prior = json.loads(args.retry_interrupted.read_text(encoding="utf-8"))
        contract_keys = (
            "question_sha256", "ollama_digest", "embedding_revision",
            "chunk_size", "chunk_overlap", "top_k",
        )
        if any(prior["run"][key] != results["run"][key] for key in contract_keys):
            parser.error("Retry requires the same questions, models, and retrieval configuration.")
        prior_ids = [row["id"] for row in prior["rows"]]
        if prior_ids != [item["id"] for item in questions[:len(prior_ids)]]:
            parser.error("Retry requires a saved prefix of the same question IDs in the same order.")
        interrupted = [
            row for row in prior["rows"] if "error" in row and row["elapsed_seconds"] > 120
        ]
        if not interrupted and len(prior_ids) == len(questions):
            parser.error("The supplied run has no interrupted requests to retry.")
        retry_ids = {row["id"] for row in interrupted}
        prior_rows = {row["id"]: row for row in prior["rows"] if row["id"] not in retry_ids}
        results["run"]["retry_of"] = args.retry_interrupted.name
        results["run"]["retry_rule"] = "Retry errors whose wall clock exceeded the 120s Ollama timeout."
        results["interrupted_attempts"] = interrupted

    for question in questions:
        if question["id"] in prior_rows:
            row = prior_rows[question["id"]]
        else:
            start = perf_counter()
            try:
                answer = pipeline.answer(question["question"], top_k=DEFAULT_TOP_K)
            except RagModelError as exc:
                elapsed = round(perf_counter() - start, 3)
                row = {**question, "elapsed_seconds": elapsed, "error": str(exc), "scores": None}
            else:
                elapsed = round(perf_counter() - start, 3)
                row = {
                    **question, "elapsed_seconds": elapsed,
                    "answer": answer.text, "sources": [asdict(source) for source in answer.sources],
                    "retrieved": [
                        {"chunk_id": hit.chunk_id, "site_id": hit.metadata["site_id"], "distance": hit.distance}
                        for hit in answer.passages
                    ],
                    "scores": score_answer(question, answer, documents),
                }
            print(f'{question["id"]} {elapsed:.2f}s', flush=True)
        results["rows"].append(row)
        results["summary"] = summarize(results["rows"])
        pending = args.output.with_suffix(args.output.suffix + ".tmp")
        pending.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(args.output)
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
