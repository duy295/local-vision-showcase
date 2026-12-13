"""Rebuild source hashes, changes_manifest.csv and patches/changes.diff."""
import csv
import difflib
import hashlib
from pathlib import Path


CODE = Path(__file__).resolve().parent
BUNDLE = CODE.parent
REPO = BUNDLE.parent
FIELDS = ("source_relative_path", "revised_relative_path", "action", "task_ids",
          "reason", "source_sha256", "revised_sha256", "verification_status")
TASKS = {
    "train/kan_fusion_ranker.py": "T01,T07",
    "backbone/loss.py": "T03",
    "train/main.py": "T03,T09",
    "utils/data_loader.py": "T03,T09",
    "backbone/scorer_adapter.py": "T02",
    "train/Ec_generate.py": "T02,T04",
    "train/Ec_synthesizer.py": "T02,T04",
    "train/predict_all.py": "T02,T07",
    "backbone/feature_extract.py": "T02,T09",
    "fcet_runner.py": "T01,T07,T10",
    "fcet_analysis.py": "T06,T07",
    "config/config.yaml": "T09",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    patches = []
    for path in sorted(CODE.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(CODE).as_posix()
        original = REPO / relative
        source_hash = digest(original) if original.is_file() else ""
        revised_hash = digest(path)
        action = ("added" if not original.is_file() else
                  "copied_unchanged" if source_hash == revised_hash else "modified")
        task_ids = TASKS.get(relative, "T09" if relative.startswith("configs/") else "")
        reason = ("Required internal dependency" if action == "copied_unchanged" else
                  "Experiment implementation, configuration or verification")
        rows.append({"source_relative_path": relative if original.is_file() else "",
                     "revised_relative_path": relative, "action": action,
                     "task_ids": task_ids, "reason": reason,
                     "source_sha256": source_hash, "revised_sha256": revised_hash,
                     "verification_status": "hash_verified"})
        if action != "copied_unchanged":
            old = original.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if original.is_file() else []
            new = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            patches.extend(difflib.unified_diff(old, new,
                fromfile=f"a/{relative}" if original.is_file() else "/dev/null",
                tofile=f"b/fcet_fscil_revised/code/{relative}"))
    with (BUNDLE / "changes_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (BUNDLE / "patches" / "changes.diff").write_text("".join(patches), encoding="utf-8")
    print(f"{len(rows)} files; {sum(row['action']=='modified' for row in rows)} modified; "
          f"{sum(row['action']=='added' for row in rows)} added")


if __name__ == "__main__":
    main()
