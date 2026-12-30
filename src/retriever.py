"""Retrieve HeritageLens chunks and their Chroma cosine distances."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from .embeddings import create_embeddings, load_tokenizer, validate_input_lengths, validate_vectors
from .indexing import DB_DIR, IndexUnavailableError, open_index
from .sources import DATA_DIR


DEFAULT_TOP_K = 4


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    text: str
    distance: float
    metadata: dict


class Retriever:
    def __init__(self, db_dir: Path = DB_DIR, data_dir: Path = DATA_DIR):
        self.collection = open_index(db_dir, data_dir)
        self._embeddings = create_embeddings()
        self._tokenizer = load_tokenizer()

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """Return up to top_k matches, with smaller cosine distances ranked first."""
        if not query.strip():
            raise ValueError("Enter a non-empty search query.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        validate_input_lengths(self._tokenizer, [query])
        vector = validate_vectors([self._embeddings.embed_query(query)], expected_count=1)
        results = self.collection.query(
            query_embeddings=vector.tolist(),
            n_results=min(top_k, self.collection.count()),
            include=["documents", "distances", "metadatas"],
        )
        return [
            SearchResult(chunk_id, text, distance, metadata)
            for chunk_id, text, distance, metadata in zip(
                results["ids"][0],
                results["documents"][0],
                results["distances"][0],
                results["metadatas"][0],
                strict=True,
            )
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the existing HeritageLens Chroma index.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--db-dir", type=Path, default=DB_DIR)
    args = parser.parse_args()
    try:
        retriever = Retriever(args.db_dir)
        results = retriever.search(args.query, args.top_k)
    except (IndexUnavailableError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Opened {retriever.collection.count()} indexed chunks. Lower cosine distance ranks first.")
    for rank, result in enumerate(results, start=1):
        print(
            f'{rank}. {result.metadata["site_name"]} | {result.chunk_id} | distance {result.distance:.3f}\n'
            f'{result.metadata["source_url"]}\n{result.text}\n'
        )


if __name__ == "__main__":
    main()
