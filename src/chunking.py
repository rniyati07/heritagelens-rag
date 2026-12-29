"""Split HeritageLens documents into traceable character-based chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_CONFIGURATIONS = ((250, 40), (400, 60), (600, 100))
DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP = CHUNK_CONFIGURATIONS[-1]


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Preserve source metadata and assign a stable ID within each configuration."""
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk overlap must be nonnegative and smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks = []
    site_ids = set()
    for document in documents:
        site_id = document.metadata.get("site_id")
        if not site_id or site_id in site_ids:
            raise ValueError(f"Expected one document per unique site ID, got {site_id!r}.")
        site_ids.add(site_id)

        for index, chunk in enumerate(splitter.split_documents([document]), start=1):
            chunk_id = f"{site_id}-{chunk_size}-{chunk_overlap}-{index}"
            chunk.id = chunk_id
            chunk.metadata.update(chunk_id=chunk_id, chunk_index=index)
            chunks.append(chunk)
    return chunks
