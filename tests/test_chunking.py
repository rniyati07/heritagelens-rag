from langchain_core.documents import Document
import pytest

from src.chunking import CHUNK_CONFIGURATIONS, chunk_documents
from src.document_loader import load_documents


@pytest.mark.parametrize(("size", "overlap"), CHUNK_CONFIGURATIONS)
def test_chunks_preserve_metadata_and_cover_all_source_text(size, overlap):
    documents = load_documents()
    chunks = chunk_documents(documents, chunk_size=size, chunk_overlap=overlap)
    assert chunks == chunk_documents(documents, chunk_size=size, chunk_overlap=overlap)
    assert len({chunk.id for chunk in chunks}) == len(chunks)

    for document in documents:
        site_id = document.metadata["site_id"]
        site_chunks = [chunk for chunk in chunks if chunk.metadata["site_id"] == site_id]
        covered_positions = set()
        for index, chunk in enumerate(site_chunks, start=1):
            assert all(chunk.metadata[key] == value for key, value in document.metadata.items())
            assert chunk.metadata["chunk_index"] == index
            assert chunk.metadata["chunk_id"] == chunk.id
            assert 0 < len(chunk.page_content) <= size
            start = chunk.metadata["start_index"]
            end = start + len(chunk.page_content)
            assert start >= 0
            assert document.page_content[start:end] == chunk.page_content
            covered_positions.update(range(start, end))
        source_positions = {
            index for index, char in enumerate(document.page_content) if not char.isspace()
        }
        assert source_positions <= covered_positions


def test_default_uses_selected_configuration():
    documents = load_documents()
    assert chunk_documents(documents) == chunk_documents(
        documents, chunk_size=600, chunk_overlap=100
    )


def test_chunks_can_overlap():
    document = Document(page_content="alpha bravo charlie delta echo", metadata={"site_id": "1"})
    chunks = chunk_documents([document], chunk_size=20, chunk_overlap=8)
    first, second = chunks
    assert first.page_content.endswith("charlie")
    assert second.page_content.startswith("charlie")
    assert document.metadata == {"site_id": "1"}


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (20, -1), (20, 20)])
def test_chunking_rejects_invalid_sizes(size, overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_documents([], chunk_size=size, chunk_overlap=overlap)


@pytest.mark.parametrize("site_ids", [({},), ({"site_id": "1"}, {"site_id": "1"})])
def test_chunking_requires_unique_source_ids(site_ids):
    documents = [Document(page_content="Example", metadata=metadata) for metadata in site_ids]
    with pytest.raises(ValueError, match="unique site ID"):
        chunk_documents(documents, chunk_size=20, chunk_overlap=5)
