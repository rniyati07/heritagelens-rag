"""Read and validate the metadata shared by preprocessing and loading."""

import csv
from pathlib import Path
import re


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SOURCE_FIELDS = {
    "site_id", "filename", "site_name", "state",
    "source_organization", "source_url", "license",
}


def read_sources(data_dir: Path = DATA_DIR) -> list[dict[str, str]]:
    """Read one metadata row per site, with unique IDs and filenames."""
    manifest = data_dir / "sources.csv"
    sources = []
    site_ids = set()
    filenames = set()
    try:
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            headers = reader.fieldnames or []
            if len(headers) != len(SOURCE_FIELDS) or set(headers) != SOURCE_FIELDS:
                raise ValueError(f"{manifest}: expected columns {', '.join(sorted(SOURCE_FIELDS))}")

            for row in reader:
                location = f"{manifest}:{reader.line_num}"
                if None in row or any(not value or not value.strip() for value in row.values()):
                    raise ValueError(f"{location}: every source field must have a value")
                row = {key: value.strip() for key, value in row.items()}
                site_id = row["site_id"]
                filename = row["filename"]
                if not re.fullmatch(r"[1-9][0-9]*", site_id):
                    raise ValueError(f"{location}: invalid site ID {site_id!r}")
                if not re.fullmatch(r"[a-z0-9_-]+\.txt", filename, re.IGNORECASE | re.ASCII):
                    raise ValueError(f"{location}: expected a simple .txt filename, got {filename!r}")
                if row["source_url"] != f"https://whc.unesco.org/en/list/{site_id}/":
                    raise ValueError(f"{location}: source URL must match the UNESCO site ID {site_id}")
                if site_id in site_ids:
                    raise ValueError(f"{location}: duplicate site ID {site_id}")
                if filename.lower() in filenames:
                    raise ValueError(f"{location}: duplicate filename {filename}")
                site_ids.add(site_id)
                filenames.add(filename.lower())
                sources.append(row)
    except OSError as exc:
        raise OSError(f"Cannot read source metadata {manifest}: {exc}") from exc
    except (UnicodeError, csv.Error) as exc:
        raise ValueError(f"Invalid UTF-8 CSV in {manifest}: {exc}") from exc

    if not sources:
        raise ValueError(f"{manifest}: no source rows")
    return sources
