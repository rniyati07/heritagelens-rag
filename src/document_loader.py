"""Load cleaned descriptions as LangChain documents with source metadata."""

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from .sources import DATA_DIR, read_sources


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load exactly one UTF-8 document for each source row."""
    documents = []
    for source in read_sources(data_dir):
        path = data_dir / "documents" / source["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing cleaned document or path is not a file: {path}")
        try:
            document, = TextLoader(path, encoding="utf-8-sig").load()
        except RuntimeError as exc:
            raise ValueError(f"Cannot load cleaned document {path}: {exc.__cause__ or exc}") from exc
        if not document.page_content.strip() or "\0" in document.page_content:
            raise ValueError(f"Empty or invalid text in cleaned document {path}")
        document.metadata.update(source)
        documents.append(document)
    return documents


if __name__ == "__main__":
    try:
        documents = load_documents()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    total_words = 0
    for document in documents:
        word_count = len(document.page_content.split())
        print(f'{document.metadata["site_id"]} {document.metadata["site_name"]}: {word_count} words')
        total_words += word_count
    print(f"Loaded {len(documents)} documents with {total_words} words.")
