import shutil
import subprocess
import sys

import pytest

from src import indexing, retriever
from src.chunking import chunk_documents
from src.document_loader import load_documents
from src.embeddings import EMBEDDING_DIMENSION
from src.sources import DATA_DIR


class TestEmbeddings:
    """Deterministic vectors for exercising the actual Chroma backend."""

    __test__ = False

    def __init__(self):
        self.indexed_batches = []

    def embed_documents(self, texts):
        self.indexed_batches.append(list(texts))
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.0] * EMBEDDING_DIMENSION
        vector[0 if "white marble" in text.casefold() else 1] = 1.0
        return vector


@pytest.fixture
def local_model(monkeypatch):
    model = TestEmbeddings()

    def tokenizer(texts, **kwargs):
        return {"input_ids": [text.split() for text in texts]}

    for module in (indexing, retriever):
        monkeypatch.setattr(module, "create_embeddings", lambda: model)
        monkeypatch.setattr(module, "load_tokenizer", lambda: tokenizer)
    return model


def test_index_persists_and_reuses_existing_embeddings(tmp_path, local_model):
    db_dir = tmp_path / "db"
    collection, written = indexing.build_index(db_dir)
    expected_chunks = {chunk.id: chunk for chunk in chunk_documents(load_documents())}
    assert written
    assert collection.count() == len(expected_chunks) == 11
    assert len(local_model.indexed_batches) == 1

    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert stored["embeddings"].shape == (11, EMBEDDING_DIMENSION)
    for chunk_id, text, metadata in zip(
        stored["ids"], stored["documents"], stored["metadatas"], strict=True
    ):
        assert text == expected_chunks[chunk_id].page_content
        assert metadata == expected_chunks[chunk_id].metadata

    reopened = subprocess.run(
        [sys.executable, "-c",
         "from pathlib import Path; from src.indexing import open_index; "
         "import sys; collection = open_index(Path(sys.argv[1])); "
         "print(collection.id, collection.count())", str(db_dir)],
        cwd=DATA_DIR.parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=40,
    )
    assert reopened.stdout.strip() == f"{collection.id} 11"
    current, written = indexing.build_index(db_dir)
    assert current.id == collection.id
    assert current.count() == 11
    assert not written
    assert len(local_model.indexed_batches) == 1


def test_missing_index_does_not_create_database(tmp_path):
    db_dir = tmp_path / "missing"
    with pytest.raises(indexing.IndexUnavailableError, match="No HeritageLens index"):
        indexing.open_index(db_dir)
    assert not db_dir.exists()


def test_changed_metadata_requires_a_new_collection(tmp_path, local_model):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copytree(DATA_DIR / "documents", data_dir / "documents")
    sources = data_dir / "sources.csv"
    shutil.copyfile(DATA_DIR / "sources.csv", sources)
    db_dir = tmp_path / "db"
    first, _ = indexing.build_index(db_dir, data_dir)

    original = sources.read_text(encoding="utf-8")
    sources.write_text(original.replace(",Taj Mahal,", ",Taj Mahal (Agra),"), encoding="utf-8")
    with pytest.raises(indexing.IndexUnavailableError, match="No index matches"):
        indexing.open_index(db_dir, data_dir)
    assert len(local_model.indexed_batches) == 1

    current, written = indexing.build_index(db_dir, data_dir)
    assert written
    assert current.id != first.id
    assert first.count() == current.count() == 11
    assert indexing.open_index(db_dir, data_dir).id == current.id


def test_incomplete_index_recovers_without_duplicates(tmp_path, local_model):
    collection, _ = indexing.build_index(tmp_path)
    missing_id = collection.get(limit=1, include=[])["ids"][0]
    collection.delete(ids=[missing_id])
    with pytest.raises(indexing.IndexUnavailableError, match="incomplete"):
        indexing.open_index(tmp_path)

    repaired, written = indexing.build_index(tmp_path)
    assert repaired.id == collection.id
    assert written
    assert repaired.count() == 11
    assert len(local_model.indexed_batches[-1]) == 1


def test_retrieval_returns_scores_and_source_metadata(tmp_path, local_model):
    indexing.build_index(tmp_path)
    search = retriever.Retriever(tmp_path)
    results = search.search("Which building is made from white marble?")
    assert len(results) == 4
    top = results[0]
    assert top.text == next(
        chunk.page_content for chunk in chunk_documents(load_documents()) if chunk.id == top.chunk_id
    )
    assert top.distance == pytest.approx(0.0)
    assert top.metadata["site_id"] == "252"
    assert top.metadata["source_url"] == "https://whc.unesco.org/en/list/252/"
    assert top.metadata["license"] == "CC BY-SA 4.0"
    assert top.metadata["chunk_id"] == top.chunk_id
    assert [hit.distance for hit in results] == sorted(hit.distance for hit in results)
    assert search.search("white marble", top_k=1) == results[:1]
    assert len(search.search("white marble", top_k=30)) == 11


@pytest.mark.parametrize(
    ("query", "top_k", "message"),
    [(" ", 4, "non-empty"), ("temple", 0, "positive integer"), ("temple", 1.5, "positive integer")],
)
def test_retrieval_rejects_invalid_input(tmp_path, local_model, query, top_k, message):
    indexing.build_index(tmp_path)
    with pytest.raises(ValueError, match=message):
        retriever.Retriever(tmp_path).search(query, top_k)
