"""Verify source/revised hashes and that FCET modules import from the bundle."""
import csv
import hashlib
from pathlib import Path

import backbone.feature_extract
import backbone.loss
import train.kan_fusion_ranker


CODE = Path(__file__).resolve().parent
BUNDLE = CODE.parent
REPO = BUNDLE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with (BUNDLE / "changes_manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        revised = CODE / row["revised_relative_path"]
        if not revised.is_file() or sha(revised) != row["revised_sha256"]:
            raise ValueError(f"Revised file changed since manifest: {revised}")
        if row["source_relative_path"]:
            source = REPO / row["source_relative_path"]
            if not source.is_file() or sha(source) != row["source_sha256"]:
                raise ValueError(f"Original source changed since manifest: {source}")
        elif row["action"] != "added":
            raise ValueError(f"Missing source path for non-added file: {revised}")
    for module in (backbone.feature_extract, backbone.loss, train.kan_fusion_ranker):
        if not Path(module.__file__).resolve().is_relative_to(CODE):
            raise ValueError(f"Module imported outside bundle: {module.__file__}")
    print(f"Verified {len(rows)} file hashes and 3 bundle module paths")


if __name__ == "__main__":
    main()
