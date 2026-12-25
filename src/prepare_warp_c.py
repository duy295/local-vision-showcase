"""Build the fixed 15-base/10-novel, 5-shot protocol from the official WaRP-C folders."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re


REVISION = "4f5f8cf6d3154d9ae0cde0c7c6333d307a12740b"
SEED = 20261224


def frame_id(path):
    match = re.fullmatch(r"(.+)_\d+", path.stem)
    if not match:
        raise ValueError(f"Unrecognized crop filename: {path}")
    return match.group(1)


def rows(folder, root):
    for path in sorted(folder.rglob("*.jpg")):
        yield {
            "path": path.relative_to(root).as_posix(),
            "class_id": path.parent.name,
            "frame": frame_id(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/warp_c/data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/warp_c/manifest.json"))
    args = parser.parse_args()
    train = list(rows(args.data / "train_crops", args.data))
    test = list(rows(args.data / "test_crops", args.data))
    counts = Counter(r["class_id"] for r in train)
    if len(counts) != 28 or len(train) != 8823 or len(test) != 1551:
        raise ValueError("Expected the 28-class WaRP-C GitHub release, with 8823 train and 1551 test crops.")
    ranked = sorted(counts, key=lambda name: (-counts[name], name))
    selected = sorted(ranked[:25])
    rng = random.Random(SEED)
    rng.shuffle(selected)
    base, novel = sorted(selected[:15]), sorted(selected[15:])
    test = [r for r in test if r["class_id"] in selected]
    used_frames = {r["frame"] for r in test}
    used_hashes = {r["sha256"] for r in test}
    pool = defaultdict(list)
    for row in train:
        if row["class_id"] in selected and row["frame"] not in used_frames and row["sha256"] not in used_hashes:
            pool[row["class_id"]].append(row)
            used_hashes.add(row["sha256"])
    support = []
    for name in novel:
        candidates = list(pool[name])
        rng.shuffle(candidates)
        picked = []
        for row in candidates:
            if row["frame"] not in used_frames:
                picked.append(row)
                used_frames.add(row["frame"])
            if len(picked) == 5:
                break
        if len(picked) != 5:
            raise ValueError(f"Insufficient distinct support frames for {name}")
        support.extend(picked)
    base_rows = [r for name in base for r in pool[name] if r["frame"] not in used_frames]
    frames = sorted({r["frame"] for r in base_rows})
    rng.shuffle(frames)
    val_frames = set(frames[:round(0.20 * len(frames))])
    splits = {
        "base_train": [r for r in base_rows if r["frame"] not in val_frames],
        "base_val": [r for r in base_rows if r["frame"] in val_frames],
        "novel_support": support,
        "test": test,
    }
    for part, labels in [("base_train", base), ("base_val", base), ("test", selected)]:
        if {r["class_id"] for r in splits[part]} != set(labels):
            raise ValueError(f"Missing class in {part}")
    manifest = {
        "source": f"https://github.com/Cognitive-AI-Systems/WaRP/tree/{REVISION}/Warp-C",
        "seed": SEED, "selection": "25 most frequent official train classes; seeded 15/10 class partition",
        "excluded_classes": ranked[25:], "original_train_class_counts": counts,
        "base_classes": base, "novel_classes": novel, "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print({name: len(part) for name, part in splits.items()})
    print(f"Excluded {ranked[25:]}")


if __name__ == "__main__":
    main()
