"""Fetch the five Amazon-C4 query files, pinned to a single Rec-R1 commit."""
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rec_r1.common import DATA, sha256

COMMIT = "7473e31d256aa553c21b30e5c01155b381751577"
SOURCE = f"https://raw.githubusercontent.com/linjc16/Rec-R1/{COMMIT}/data/amazon_c4"
FILES = {
    "test_subset/others.json": "23cd2cc23ce48311892c8217784783d341fedf6ab5e5f0bb2ec84a2028c466e2",
    "subset/Baby/test.json": "4c1596ac363815cbdd1987d05f22f4dea4083eae8c7a7d30ea3d103459c975cf",
    "subset/Office/test.json": "da2f143bbac28ac14584637661e85f345c54a2e50b5a87b21031975ae7ae3e57",
    "subset/Sports/test.json": "22269a15561bac72068ef6fb8cff0677a82e9a74ccb87704e757bdc04f4b2ced",
    "subset/Video_Games/test.json": "9bf841ece8bc63e14daa06fe16544a89f8663262edd18ab10f5d079b6467b720",
}


def fetch(name, digest):
    destination = DATA / name
    if destination.exists():
        if sha256(destination) != digest:
            raise ValueError(f"SHA-256 mismatch at {destination}. Back up your file before retrying.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "2", "--connect-timeout", "15", "--max-time", "180",
                        "--output", str(temporary), f"{SOURCE}/{name}"], check=True)
        if sha256(temporary) != digest:
            raise ValueError(f"SHA-256 mismatch for downloaded {name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    for name, digest in FILES.items():
        fetch(name, digest)
        print(f"Verified {name}")
