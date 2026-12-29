"""Create clean text copies of the descriptions listed in sources.csv."""

from pathlib import Path

from .sources import DATA_DIR, read_sources


def clean_text(text: str) -> str:
    """Normalize line wrapping and whitespace while retaining paragraph breaks."""
    paragraphs = []
    lines = []
    for line in text.lstrip("\ufeff").splitlines():
        line = " ".join(line.split())
        if line.casefold().startswith("description is available under license "):
            continue
        if line:
            lines.append(line)
        elif lines:
            paragraphs.append(" ".join(lines))
            lines.clear()
    if lines:
        paragraphs.append(" ".join(lines))
    return "\n\n".join(paragraphs)


def preprocess_documents(data_dir: Path = DATA_DIR) -> list[Path]:
    """Validate all raw text before writing the cleaned files."""
    cleaned = {}
    for source in read_sources(data_dir):
        raw_path = data_dir / "raw" / source["filename"]
        try:
            text = clean_text(raw_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise OSError(f"Cannot read raw document {raw_path}: {exc}") from exc
        except UnicodeError as exc:
            raise ValueError(f"Invalid UTF-8 in raw document {raw_path}") from exc
        if not text or "\0" in text:
            raise ValueError(f"Empty or invalid text in raw document {raw_path}")
        cleaned[source["filename"]] = text

    output_dir = data_dir / "documents"
    output_dir.mkdir(exist_ok=True)
    output_paths = []
    for filename, text in cleaned.items():
        output_path = output_dir / filename
        output_path.write_text(text + "\n", encoding="utf-8", newline="\n")
        output_paths.append(output_path)
    return output_paths


if __name__ == "__main__":
    try:
        print(f"Preprocessed {len(preprocess_documents())} descriptions.")
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
