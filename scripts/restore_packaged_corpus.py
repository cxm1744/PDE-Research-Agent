"""Restore the two bundled OpenFOAM v10 corpus blobs, verifying their bytes."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile


PACKED_PATHS = (
    "raw/openfoam_tutorials_details.txt",
    "faiss/Qwen_Qwen3-Embedding-0.6B/openfoam_tutorials_details/index.pkl",
)


def blocks(stream):
    return iter(lambda: stream.read(1024 * 1024), b"")


def verify(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    digest = sha256()
    with path.open("rb") as stream:
        for block in blocks(stream):
            digest.update(block)
    return digest.hexdigest() == expected["sha256"]


def restore(root):
    manifest = json.loads((root / "compressed-corpus.json").read_text(encoding="utf-8"))
    if set(manifest) != set(PACKED_PATHS):
        raise ValueError("Unexpected packaged corpus manifest.")
    for name in PACKED_PATHS:
        target = root / name
        expected = manifest[name]
        if verify(target, expected):
            continue
        if target.exists():
            raise ValueError("Existing corpus differs; refusing to overwrite " + name)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as f:
                temp = Path(f.name)
                with gzip.open(str(target) + ".gz", "rb") as packed:
                    for block in blocks(packed):
                        f.write(block)
            if not verify(temp, expected):
                raise ValueError("Packaged corpus failed integrity check: " + name)
            temp.replace(target)
        finally:
            if temp is not None and temp.exists():
                temp.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "database/foundation-v10"
    parser.add_argument("--database-path", type=Path, default=default)
    restore(parser.parse_args().database_path)
    print("Packaged Foundation v10 corpus restored and checked.")
