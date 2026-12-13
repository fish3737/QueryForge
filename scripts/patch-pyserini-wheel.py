"""Fix Pyserini 0.40.0's unavailable `faiss` distribution requirement.

The published wheel names `faiss`, while the supported CPU distribution is
`faiss-cpu` (both expose the `faiss` Python module). Preserve all code/JAR bytes,
record a local version, and rebuild wheel RECORD hashes. No dependencies are
silenced or replaced with dummy packages.
"""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".cache/wheels/pyserini-0.40.0-py3-none-any.whl"
OUTPUT = ROOT / ".cache/wheels/pyserini-0.40.0+recr1.1-py3-none-any.whl"
EXPECTED_SHA256 = "fbda53e84dbded1b120055a900976c37d6a53cc841d518f40e2a8b00e454377f"


def main():
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert source_hash == EXPECTED_SHA256, "Unexpected upstream wheel; do not patch"
    original_info = "pyserini-0.40.0.dist-info/"
    patched_info = "pyserini-0.40.0+recr1.1.dist-info/"
    records = []
    with zipfile.ZipFile(SOURCE) as source, zipfile.ZipFile(OUTPUT, "w") as target:
        for entry in source.infolist():
            if entry.filename == original_info + "RECORD":
                continue
            data = source.read(entry.filename)
            name = entry.filename.replace(original_info, patched_info)
            if entry.filename == original_info + "METADATA":
                metadata = data.decode()
                metadata, changes = re.subn(r"(?m)^Requires-Dist: faiss(?=[ >(<!=~])",
                                             "Requires-Dist: faiss-cpu", metadata)
                assert changes == 1
                metadata = metadata.replace("Version: 0.40.0\n", "Version: 0.40.0+recr1.1\n")
                data = metadata.encode()
            info = zipfile.ZipInfo(name, date_time=entry.date_time)
            info.external_attr = entry.external_attr
            target.writestr(info, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            records.append((name, "sha256=" + digest, len(data)))
        record_path = patched_info + "RECORD"
        records.append((record_path, "", ""))
        buffer = io.StringIO(newline="")
        csv.writer(buffer).writerows(records)
        target.writestr(zipfile.ZipInfo(record_path, date_time=(1980, 1, 1, 0, 0, 0)),
                        buffer.getvalue())
    report = {
        "source_url": "https://pypi.org/project/pyserini/0.40.0/",
        "source_sha256": source_hash,
        "patched_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "version": "0.40.0+recr1.1",
        "change": "Metadata only: faiss>1.7.0 -> faiss-cpu>1.7.0; code and JAR unchanged",
    }
    (ROOT / "logs/pyserini-wheel-patch.json").write_text(json.dumps(report, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
