"""Prepare labeled VietForest image splits without copying the source images."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset

from src.bioclip_plants import IMAGE_SUFFIXES, class_id_from_folder, read_classes


SPLITS = ("train", "test")
LEGACY_SPLITS = ("train", "val", "test")
BASE_CLASS_COUNT = 100
TRAIN_IMAGES_PER_CLASS = 50
IMAGE_ORDER = "natural_filename"


def natural_path_key(row):
    path = row["path"]
    parts = re.split(r"([0-9]+)", path.casefold())
    return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), path


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def scan_split(directory, root, known_ids, selected_ids):
    by_id = defaultdict(list)
    for class_dir in sorted(directory.iterdir()):
        if not class_dir.is_dir():
            continue
        class_id = class_id_from_folder(class_dir.name)
        if class_id is None:
            continue
        if class_id not in known_ids:
            raise ValueError(f"Unknown VietForest class ID in {class_dir}")
        if class_id not in selected_ids:
            continue
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            resolved = path.resolve()
            with resolved.open("rb") as image:
                digest = hashlib.file_digest(image, "sha256").hexdigest()
            by_id[class_id].append({
                "path": resolved.relative_to(root).as_posix(),
                "class_id": class_id,
                "sha256": digest,
            })
    return by_id


def unique_rows(groups, keep_split, *, split_aliases=None):
    split_aliases = split_aliases or {}
    seen = {}
    duplicates = 0
    for split, by_id in groups.items():
        destination = split_aliases.get(split, split)
        for class_id, rows in by_id.items():
            unique = []
            for row in rows:
                digest = row["sha256"]
                previous = seen.get(digest)
                if previous is None:
                    seen[digest] = (destination, class_id, row["path"])
                    unique.append(row)
                    continue
                old_split, old_id, old_path = previous
                if class_id != old_id or (keep_split and destination != old_split):
                    raise ValueError(f"Duplicate image across labels or supplied splits: {old_path} and {row['path']}")
                duplicates += 1
            by_id[class_id] = unique
    return duplicates


def exclude_cross_label_duplicates(groups):
    by_digest = defaultdict(list)
    for by_id in groups.values():
        for rows in by_id.values():
            for row in rows:
                by_digest[row["sha256"]].append(row)
    conflicts = {
        digest: rows for digest, rows in by_digest.items()
        if len({row["class_id"] for row in rows}) > 1
    }
    for by_id in groups.values():
        for class_id, rows in by_id.items():
            by_id[class_id] = [row for row in rows if row["sha256"] not in conflicts]
    return [row for rows in conflicts.values() for row in rows]


def merge_validation_into_train(manifest):
    splits = manifest["splits"]
    if "val" not in splits:
        return manifest
    training = sorted(
        splits["train"] + splits["val"], key=lambda row: (row["class_id"], natural_path_key(row)),
    )
    return {
        **manifest,
        "merged_validation_counts": dict(Counter(row["class_id"] for row in splits["val"])),
        "splits": {"train": training, "test": splits["test"]},
    }


def prepare_splits(
    root, classes_path, class_ids_path, seed, train_images_per_class=TRAIN_IMAGES_PER_CLASS,
    *, drop_cross_label_duplicates=False, train_fraction=None,
):
    if train_fraction is not None and not 0 < train_fraction < 1:
        raise ValueError("Train fraction must be between 0 and 1.")
    if train_fraction is None and train_images_per_class < 2:
        raise ValueError("Train image limit must be at least 2 per class.")
    root = root.resolve(strict=True)
    classes = read_classes(classes_path)
    if class_ids_path:
        selected = {name.zfill(5) for name in class_ids_path.read_text(encoding="utf-8-sig").split()}
    else:
        selected = set(sorted(classes)[:BASE_CLASS_COUNT])
    if not 2 <= len(selected) <= BASE_CLASS_COUNT or not selected <= classes.keys():
        raise ValueError(f"Select between 2 and {BASE_CLASS_COUNT} known VietForest IDs.")
    class_ids = sorted(selected)

    supplied = {split: root / split for split in LEGACY_SPLITS if (root / split).is_dir()}
    if "val" not in supplied and (root / "validation").is_dir():
        supplied["val"] = root / "validation"
    if supplied and not {"train", "test"} <= supplied.keys():
        raise ValueError("A dataset with existing splits needs train and test directories.")

    source_dirs = supplied or {"train": root}
    groups = {
        name: scan_split(directory, root, classes, selected)
        for name, directory in source_dirs.items()
    }
    excluded = exclude_cross_label_duplicates(groups) if drop_cross_label_duplicates else []
    duplicates = unique_rows(
        groups, keep_split=bool(supplied) and train_fraction is None, split_aliases={"val": "train"},
    )
    split_names = LEGACY_SPLITS if train_fraction is None else SPLITS
    splits = {split: [] for split in split_names}
    for class_id in class_ids:
        source_train, validation, testing = (
            sorted(groups.get(split, {}).get(class_id, []), key=natural_path_key)
            for split in LEGACY_SPLITS
        )
        if train_fraction is not None:
            rows = source_train + validation + testing
            if len(rows) < 3:
                raise ValueError(f"Class {class_id} needs at least 3 unique source images.")
            train_count = max(2, min(len(rows) - 1, round(len(rows) * train_fraction)))
            splits["train"].extend(rows[:train_count])
            splits["test"].extend(rows[train_count:])
            continue
        training = source_train[:train_images_per_class]
        if "val" not in supplied:
            if not supplied and len(source_train) < 3:
                raise ValueError(f"Class {class_id} needs at least 3 unique source images.")
            # Reuse the original test boundary when the source could be split three ways.
            reserved = 1 if supplied else 2
            train_count = min(train_images_per_class, max(2, len(source_train) - reserved))
            training = source_train[:train_count]
            remaining = source_train[train_count:]
            val_count = min(max(1, round(len(source_train) * 0.1)), max(0, len(remaining) - (reserved - 1)))
            validation = remaining[:val_count]
            if not supplied:
                testing = remaining[val_count:]
        if len(training) + len(validation) < 2 or not testing:
            raise ValueError(f"Class {class_id} needs at least 2 train images and 1 test image.")
        for split, rows in zip(LEGACY_SPLITS, (training, validation, testing)):
            splits[split].extend(rows)
    manifest = {
        "seed": seed,
        "image_order": IMAGE_ORDER,
        "train_images_per_class": train_images_per_class,
        "duplicates_removed": duplicates + len(excluded),
        "class_ids": class_ids,
        "class_mapping": {
            class_id: {
                "scientific_name": classes[class_id].get("scientific_name"),
                "bioclip_name": classes[class_id].get("bioclip_name"),
            }
            for class_id in class_ids
        },
        "splits": splits,
    }
    if train_fraction is not None:
        manifest["train_fraction"] = train_fraction
        manifest["train_images_per_class"] = max(Counter(row["class_id"] for row in splits["train"]).values())
    if drop_cross_label_duplicates:
        manifest["cross_label_duplicates_excluded"] = excluded
    return merge_validation_into_train(manifest)


class PlantImages(Dataset):
    def __init__(self, root, rows, class_ids, transform):
        self.root = root
        self.rows = rows
        self.classes = class_ids
        self.transform = transform
        label_by_id = {class_id: label for label, class_id in enumerate(class_ids)}
        self.targets = [label_by_id[row["class_id"]] for row in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.root / self.rows[index]["path"]) as image:
            pixels = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return pixels, self.targets[index], index


def load_splits(root, path, catalogs):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    train_limit = manifest.get("train_images_per_class")
    if manifest.get("image_order") != IMAGE_ORDER or not isinstance(train_limit, int) or train_limit < 2:
        raise ValueError("Regenerate the split with prepare to select ordered training images.")
    class_ids = manifest["class_ids"]
    if len(class_ids) > BASE_CLASS_COUNT:
        raise ValueError(f"Run prepare again to create a split with at most {BASE_CLASS_COUNT} base classes.")
    if len(class_ids) < 2 or class_ids != sorted(set(class_ids)) or not set(class_ids) <= catalogs.keys():
        raise ValueError("Invalid ordered class IDs in split manifest.")
    splits = manifest["splits"]
    split_names = LEGACY_SPLITS if "val" in splits else SPLITS
    if set(splits) != set(split_names):
        raise ValueError("Expected train and test splits, with optional legacy validation.")
    merged_counts = manifest.get("merged_validation_counts", {})
    if not isinstance(merged_counts, dict) or any(
        class_id not in class_ids or type(count) is not int or count < 0
        for class_id, count in merged_counts.items()
    ):
        raise ValueError("Invalid merged validation counts in split manifest.")
    paths = set()
    digests = set()
    for split in split_names:
        counts = dict.fromkeys(class_ids, 0)
        for row in splits[split]:
            image = (root / row["path"]).resolve()
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Invalid image path in split manifest: {row['path']}")
            if image in paths or row["sha256"] in digests:
                raise ValueError(f"Duplicate image in split manifest: {row['path']}")
            paths.add(image)
            digests.add(row["sha256"])
            counts[row["class_id"]] += 1
        if min(counts.values()) < (2 if split == "train" else 1):
            raise ValueError(f"Insufficient image coverage for the {split} split.")
        if split == "train" and any(
            count > train_limit + merged_counts.get(class_id, 0) for class_id, count in counts.items()
        ):
            raise ValueError("The manifest exceeds its per-class training image limit.")
    return manifest
