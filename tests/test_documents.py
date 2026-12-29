import csv

import pytest
from langchain_core.documents import Document

from src.document_loader import load_documents
from src.preprocess import clean_text, preprocess_documents
from src.sources import DATA_DIR, read_sources


EXPECTED_SITES = {
    "233": ("qutb_minar.txt", "Delhi"),
    "240": ("khajuraho.txt", "Madhya Pradesh"),
    "241": ("hampi.txt", "Karnataka"),
    "242": ("ajanta_caves.txt", "Maharashtra"),
    "243": ("ellora_caves.txt", "Maharashtra"),
    "246": ("konark_sun_temple.txt", "Odisha"),
    "249": ("mahabalipuram.txt", "Tamil Nadu"),
    "250": ("great_living_chola_temples.txt", "Tamil Nadu"),
    "251": ("agra_fort.txt", "Uttar Pradesh"),
    "252": ("taj_mahal.txt", "Uttar Pradesh"),
}


@pytest.fixture
def sample_data(tmp_path):
    source = {
        "site_id": "252",
        "filename": "taj_mahal.txt",
        "site_name": "Taj Mahal",
        "state": "Uttar Pradesh",
        "source_organization": "UNESCO World Heritage Centre",
        "source_url": "https://whc.unesco.org/en/list/252/",
        "license": "CC BY-SA 4.0",
    }
    write_sources(tmp_path, [source])
    (tmp_path / "raw").mkdir()
    (tmp_path / "documents").mkdir()
    return tmp_path, source


def write_sources(data_dir, rows):
    with (data_dir / "sources.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_clean_text_preserves_paragraphs_and_unicode():
    raw = "\ufeff  Konârak\t temple  \r\n text. \r\n\r\n\u00a0Second paragraph.\n\n"
    raw += "Description is available under license CC-BY-SA IGO 3.0\n"
    assert clean_text(raw) == "Konârak temple text.\n\nSecond paragraph."


def test_preprocessing_and_loading(sample_data):
    data_dir, source = sample_data
    raw_path = data_dir / "raw" / source["filename"]
    original = b"  Sample\ttext.  "
    raw_path.write_bytes(original)

    cleaned_path, = preprocess_documents(data_dir)
    assert raw_path.read_bytes() == original
    assert cleaned_path.read_bytes() == b"Sample text.\n"
    document, = load_documents(data_dir)
    assert isinstance(document, Document)
    assert document.page_content == "Sample text.\n"
    assert document.metadata == {"source": str(cleaned_path), **source}


@pytest.mark.parametrize(
    ("content", "error", "message"),
    [
        (None, OSError, "Cannot read raw document"),
        (b" \t\n", ValueError, "Empty or invalid text"),
        (b"\xff", ValueError, "Invalid UTF-8"),
        (b"hello\x00", ValueError, "Empty or invalid text"),
    ],
)
def test_preprocessing_reports_invalid_input(sample_data, content, error, message):
    data_dir, source = sample_data
    if content is not None:
        (data_dir / "raw" / source["filename"]).write_bytes(content)
    with pytest.raises(error, match=message):
        preprocess_documents(data_dir)
    assert not list((data_dir / "documents").iterdir())


@pytest.mark.parametrize(
    ("content", "error", "message"),
    [
        (None, FileNotFoundError, "Missing cleaned document"),
        (b" \t\n", ValueError, "Empty or invalid text"),
        (b"\xff", ValueError, "Cannot load cleaned document"),
        (b"text\x00", ValueError, "Empty or invalid text"),
    ],
)
def test_loader_reports_invalid_input(sample_data, content, error, message):
    data_dir, source = sample_data
    if content is not None:
        (data_dir / "documents" / source["filename"]).write_bytes(content)
    with pytest.raises(error, match=message):
        load_documents(data_dir)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"filename": "other.txt"}, "duplicate site ID"),
        ({"site_id": "251", "source_url": "https://whc.unesco.org/en/list/251/"}, "duplicate filename"),
        ({"state": " "}, "every source field"),
        ({"filename": "../taj_mahal.txt"}, "simple .txt filename"),
        ({"source_url": "https://whc.unesco.org/en/list/251/"}, "URL must match"),
    ],
)
def test_manifest_rejects_invalid_metadata(sample_data, changes, message):
    data_dir, source = sample_data
    write_sources(data_dir, [source, {**source, **changes}])
    with pytest.raises(ValueError, match=message):
        read_sources(data_dir)


def test_complete_dataset_matches_manifest():
    sources = read_sources()
    assert {row["site_id"]: (row["filename"], row["state"]) for row in sources} == EXPECTED_SITES

    filenames = {source["filename"] for source in sources}
    for directory in ("raw", "documents"):
        assert {path.name for path in (DATA_DIR / directory).glob("*.txt")} == filenames

    documents = load_documents()
    assert len(documents) == len(EXPECTED_SITES)
    for source, document in zip(sources, documents, strict=True):
        raw = (DATA_DIR / "raw" / source["filename"]).read_text(encoding="utf-8")
        assert raw.strip()
        assert document.page_content == clean_text(raw) + "\n"
        assert document.page_content.split() == raw.split()
        assert document.metadata == {
            "source": str(DATA_DIR / "documents" / source["filename"]),
            **source,
        }
        assert source["source_organization"] == "UNESCO World Heritage Centre"
        assert source["license"] == "CC BY-SA 4.0"
