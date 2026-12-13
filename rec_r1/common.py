"""Paths and small, dependency-free file helpers."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/amazon_c4"
PROCESSED = ROOT / "data/processed/core"
INDEX = ROOT / "database/amazon_c4/pyserini_index"
CORPUS = DATA / "raw/sampled_item_metadata_1M.jsonl"
DOMAINS = ("Video_Games", "Baby", "Office", "Sports")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from exc


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_sources():
    paths = {"others": DATA / "test_subset/others.json"}
    paths.update({domain: DATA / f"subset/{domain}/test.json" for domain in DOMAINS})
    result = {}
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python3 scripts/fetch_queries.py first.")
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Expected a non-empty JSON array: {path}")
        for i, row in enumerate(rows):
            if not isinstance(row.get("query"), str) or not row["query"].strip():
                raise ValueError(f"{path}, row {i}: empty/non-string query")
            if not isinstance(row.get("item_id"), str) or not row["item_id"].strip():
                raise ValueError(f"{path}, row {i}: empty/non-string item_id")
        result[key] = rows
    return result, paths


def keyed_rows(path):
    rows = list(read_jsonl(path))
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample_id in {path}")
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows
