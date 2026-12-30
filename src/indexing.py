"""Build and reopen the persistent HeritageLens Chroma collection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from filelock import FileLock

from .chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_documents
from .document_loader import load_documents
from .embeddings import (
    EMBEDDING_DIMENSION,
    MODEL_NAME,
    MODEL_REVISION,
    create_embeddings,
    load_tokenizer,
    validate_input_lengths,
    validate_vectors,
)
from .sources import DATA_DIR


DB_DIR = DATA_DIR.parent / "chroma_db"
DISTANCE_METRIC = "cosine"


class IndexUnavailableError(RuntimeError):
    """The on-disk index cannot serve the current corpus."""


def _index_plan(data_dir: Path) -> tuple[str, dict, dict]:
    chunks = chunk_documents(load_documents(data_dir))
    records = {
        chunk.metadata["chunk_id"]: (chunk.page_content, chunk.metadata)
        for chunk in chunks
    }
    if not records:
        raise ValueError("The source corpus contains no chunks to index.")
    config = {
        "schema_version": 1,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "dimension": EMBEDDING_DIMENSION,
        "normalized": True,
        "metric": DISTANCE_METRIC,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
    }
    fingerprint = sha256(json.dumps([config, records], sort_keys=True).encode()).hexdigest()
    return f"heritagelens-{fingerprint}", config, records


def _stored_records(collection: Collection) -> dict:
    stored = collection.get(include=["documents", "metadatas"])
    return {
        chunk_id: (text, metadata)
        for chunk_id, text, metadata in zip(
            stored["ids"], stored["documents"], stored["metadatas"], strict=True
        )
    }


def _check_configuration(collection: Collection, config: dict) -> None:
    metric = (collection.configuration_json.get("hnsw") or {}).get("space")
    if collection.metadata != config or metric != DISTANCE_METRIC:
        raise IndexUnavailableError(
            "The index has an incompatible configuration. Build into a new --db-dir."
        )


def build_index(db_dir: Path = DB_DIR, data_dir: Path = DATA_DIR) -> tuple[Collection, bool]:
    """Return the current collection and whether embeddings were written."""
    name, config, records = _index_plan(data_dir)
    db_dir = db_dir.resolve()
    db_dir.mkdir(parents=True, exist_ok=True)
    # The embedded Chroma client requires one writer process per database path.
    with FileLock(db_dir / ".heritagelens-build.lock", timeout=120):
        client = chromadb.PersistentClient(
            path=str(db_dir), settings=Settings(anonymized_telemetry=False)
        )
        collection = client.get_or_create_collection(
            name=name,
            metadata=config,
            configuration={"hnsw": {"space": DISTANCE_METRIC}},
            embedding_function=None,
        )
        _check_configuration(collection, config)
        stored = _stored_records(collection)
        if stored == records:
            return collection, False
        if stored.keys() - records.keys():
            raise IndexUnavailableError(
                "The index contains unexpected chunk IDs. Build into a new --db-dir."
            )

        changed = {
            chunk_id: record for chunk_id, record in records.items()
            if stored.get(chunk_id) != record
        }
        texts, metadatas = zip(*changed.values(), strict=True)
        model = create_embeddings()
        validate_input_lengths(load_tokenizer(), list(texts))
        vectors = validate_vectors(model.embed_documents(list(texts)), expected_count=len(changed))
        collection.upsert(
            ids=list(changed),
            documents=list(texts),
            metadatas=list(metadatas),
            embeddings=vectors.tolist(),
        )
        if _stored_records(collection) != records:
            raise IndexUnavailableError("The index is incomplete. Run the indexing command again.")
        return collection, True


def open_index(db_dir: Path = DB_DIR, data_dir: Path = DATA_DIR) -> Collection:
    """Open the current index without creating a collection or embedding chunks."""
    name, config, records = _index_plan(data_dir)
    db_dir = db_dir.resolve()
    build_command = f'python -m src.indexing --db-dir "{db_dir}"'
    if not (db_dir / "chroma.sqlite3").is_file():
        raise IndexUnavailableError(f"No HeritageLens index at {db_dir}. Run {build_command}.")

    client = chromadb.PersistentClient(
        path=str(db_dir), settings=Settings(anonymized_telemetry=False)
    )
    try:
        collection = client.get_collection(name=name, embedding_function=None)
    except NotFoundError as exc:
        raise IndexUnavailableError(
            f"No index matches the current corpus and configuration. Run {build_command}."
        ) from exc
    _check_configuration(collection, config)
    if _stored_records(collection) != records:
        raise IndexUnavailableError(f"The current index is incomplete or invalid. Run {build_command}.")
    return collection


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or reuse the HeritageLens Chroma index.")
    parser.add_argument("--db-dir", type=Path, default=DB_DIR)
    args = parser.parse_args()
    try:
        collection, updated = build_index(args.db_dir)
    except (IndexUnavailableError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    action = "Indexed" if updated else "Reused"
    print(f"{action} {collection.count()} chunks in {args.db_dir.resolve()}.")


if __name__ == "__main__":
    main()
