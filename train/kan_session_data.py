"""Prepare the CUB-200 cumulative FSCIL protocol for KAN retraining."""

import json
from dataclasses import dataclass
from pathlib import Path

from Model.kan_model import canonical_path, image_identity
from train.kan_fusion_ranker import normalize_name
from train.predict_all import SUPPORTED_IMAGE_EXTS, _select_segment_representatives


ROOT = Path(__file__).resolve().parents[1]
BASE_CLASSES = 100
CLASSES_PER_SESSION = 10
TOTAL_CLASSES = 200
NOVEL_SHOTS = 10
NOVEL_SUPPORT_POLICIES = ("representatives", "all", "top10")


@dataclass
class SessionView:
    session: int
    seen_classes: list
    support: dict
    train_samples: list
    test_samples: list


@dataclass
class SessionData:
    base_samples: list
    novel_samples_by_class: dict
    support_by_class: dict
    test_samples_by_class: dict
    identities: dict
    support_rows_by_class: dict
    ec_metadata: dict
    novel_support_policy: str
    remapped_paths: int

    def view(self, session_id):
        if not 0 <= session_id <= (TOTAL_CLASSES - BASE_CLASSES) // CLASSES_PER_SESSION:
            raise ValueError(f"Invalid CUB session: {session_id}")
        seen_count = BASE_CLASSES + CLASSES_PER_SESSION * session_id
        seen_classes = list(self.support_by_class)[:seen_count]
        support = {name: self.support_by_class[name] for name in seen_classes}
        train_samples = self.base_samples + [
            sample for name in seen_classes[BASE_CLASSES:]
            for sample in self.novel_samples_by_class[name]
        ]
        test_samples = [
            sample for name in seen_classes for sample in self.test_samples_by_class[name]
        ]
        return SessionView(session_id, seen_classes, support, train_samples, test_samples)


def _class_id(name):
    prefix = name.split(".", 1)[0]
    return int(prefix) if prefix.isdigit() else None


def _by_class_id(paths, description):
    classes = {}
    for path in paths:
        class_id = _class_id(path.name)
        if class_id is None:
            continue
        if class_id in classes:
            raise ValueError(f"Duplicate class ID {class_id} in {description}")
        classes[class_id] = path
    if set(classes) != set(range(1, TOTAL_CLASSES + 1)):
        raise ValueError(f"Expected numbered classes 1..{TOTAL_CLASSES} in {description}")
    return classes


def _list_images(folder):
    return [path for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTS]


def _identity(path, identities):
    path = str(Path(path).resolve())
    if path not in identities:
        identities[path] = image_identity(path)
    return identities[path]


def _sample(path, name, identities):
    path = str(Path(path).resolve())
    return {"image_path": path, "true_class": name,
            "image_sha256": _identity(path, identities)}


def _official_split(root):
    images_file = root / "images.txt"
    split_file = root / "train_test_split.txt"
    if not images_file.is_file() or not split_file.is_file():
        return None
    split = {int(line.split()[0]): int(line.split()[1])
             for line in split_file.read_text(encoding="utf-8").splitlines()}
    result = {}
    for line in images_file.read_text(encoding="utf-8").splitlines():
        index, relative = line.split(maxsplit=1)
        result[relative] = split[int(index)]
    return result


def _remap_rows(payload, class_id, train_dirs, original_root, split):
    rows = sorted(payload["Ec"], key=lambda row: row["rank"])
    if len({row["rank"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate EC rank for class {class_id}")
    remapped = 0
    result = []
    for row in rows:
        old = Path(row["path"])
        member_id = _class_id(old.parent.name)
        if member_id not in train_dirs:
            raise ValueError(f"Unknown source class for {old}")
        source_folder = train_dirs[member_id]
        if normalize_name(source_folder.name) != normalize_name(old.parent.name):
            raise ValueError(f"Source class name differs for {old}")
        relative = f"{source_folder.name}/{old.name}"
        path = source_folder / old.name
        if split is not None and split.get(relative) != 1:
            raise ValueError(f"EC source is not in the official train split: {relative}")
        if not path.is_file():
            # A local split copy can be incomplete. Only the exact original
            # image verified by CUB's train-test metadata may replace it.
            original = original_root / "images" / relative
            if split is None or split.get(relative) != 1 or not original.is_file():
                raise FileNotFoundError(path)
            path = original
        if class_id <= BASE_CLASSES:
            if member_id != class_id:
                raise ValueError(f"Base EC contains another class: {old}")
        elif row.get("source") == "fewshot":
            if member_id != class_id:
                raise ValueError(f"Fewshot entry belongs to another class: {old}")
        elif row.get("source") == "synthesized":
            if member_id > BASE_CLASSES and member_id != class_id:
                raise ValueError(f"Synthesized donor is from another novel class: {old}")
        else:
            raise ValueError(f"Unknown EC source for {old}")
        resolved = path.resolve()
        remapped += old.resolve() != resolved
        result.append(dict(row, path=str(resolved)))
    return result, remapped


def _select_rows(rows, policy):
    if policy == "all":
        return rows
    if policy == "top10":
        rows = rows[:10]
    paths = [row["path"] for row in rows]
    indices = _select_segment_representatives(list(range(len(paths))), num_segments=3)
    return [rows[i] for i in indices]


def load_session_data(dataset_root, ec_dir=ROOT / "Ec_result",
                      novel_support_policy="all"):
    """Use the fixed base train split and only recorded novel fewshot queries."""
    if novel_support_policy not in NOVEL_SUPPORT_POLICIES:
        raise ValueError(f"Unknown novel support policy: {novel_support_policy}")
    dataset = Path(dataset_root).resolve()
    train_dir = dataset / "train"
    test_dir = dataset / "test"
    train_dirs = _by_class_id((path for path in train_dir.iterdir() if path.is_dir()), train_dir)
    test_dirs = _by_class_id((path for path in test_dir.iterdir() if path.is_dir()), test_dir)
    ec_files = _by_class_id(Path(ec_dir).glob("*_Ec.json"), ec_dir)
    split = _official_split(dataset.parent)
    identities = {}
    support = {}
    selected_rows = {}
    novel_queries = {}
    ec_metadata = {}
    remapped_paths = 0
    for class_id in range(1, TOTAL_CLASSES + 1):
        name = train_dirs[class_id].name
        if normalize_name(name) != normalize_name(test_dirs[class_id].name):
            raise ValueError(f"Train/test class mismatch for {class_id}")
        payload = json.loads(ec_files[class_id].read_text(encoding="utf-8-sig"))
        if normalize_name(name) != normalize_name(payload.get("class_folder", payload["class_name"])):
            raise ValueError(f"EC class mismatch for {class_id}")
        rows, remapped = _remap_rows(payload, class_id, train_dirs, dataset.parent, split)
        remapped_paths += remapped
        if class_id <= BASE_CLASSES:
            if len(rows) < 10:
                raise ValueError(f"Less than 10 ranked base EC entries for {name}")
            chosen = _select_rows(rows, "top10")
        else:
            fewshots = [row for row in rows if row["source"] == "fewshot"]
            synthesized = [row for row in rows if row["source"] == "synthesized"]
            if len(fewshots) != NOVEL_SHOTS or payload["num_fewshot"] != NOVEL_SHOTS:
                raise ValueError(f"Expected {NOVEL_SHOTS} recorded fewshots for {name}")
            if len(rows) != 40 or len(synthesized) != 30 or payload["num_synthesized"] != 30:
                raise ValueError(f"Expected 10 fewshot and 30 synthesized EC entries for {name}")
            novel_queries[name] = [_sample(row["path"], name, identities) for row in fewshots]
            chosen = _select_rows(rows, novel_support_policy)
        if len(chosen) < 2:
            raise ValueError(f"EC needs multiple images for leave-one-out scoring: {name}")
        selected_rows[name] = chosen
        support[name] = [row["path"] for row in chosen]
        ec_metadata[name] = {key: value for key, value in payload.items() if key != "Ec"}
        for path in support[name]:
            _identity(path, identities)

    # Base queries remain fixed across sessions; remove only base support content.
    base_support_hashes = {
        identities[path] for paths in list(support.values())[:BASE_CLASSES] for path in paths
    }
    used_query_hashes = set(base_support_hashes)
    base_queries = []
    for class_id in range(1, BASE_CLASSES + 1):
        name = train_dirs[class_id].name
        before = len(base_queries)
        for path in _list_images(train_dirs[class_id]):
            if split is not None and split.get(f"{name}/{path.name}") != 1:
                raise ValueError(f"Base query is not in the official train split: {path}")
            sample = _sample(path, name, identities)
            if sample["image_sha256"] not in used_query_hashes:
                base_queries.append(sample)
                used_query_hashes.add(sample["image_sha256"])
        if len(base_queries) == before:
            raise ValueError(f"No disjoint base train queries for {name}")

    training_hashes = {sample["image_sha256"] for sample in base_queries}
    for name, samples in novel_queries.items():
        for sample in samples:
            identity = sample["image_sha256"]
            if identity in training_hashes:
                raise ValueError(f"Duplicate recorded training content: {sample['image_path']}")
            training_hashes.add(identity)

    # Novel fewshots may be their own EC; scoring masks those memberships by SHA.
    # The held-out test images must be disjoint from queried and EC image content.
    support_hashes = {identities[path] for paths in support.values() for path in paths}
    forbidden_test_hashes = support_hashes | training_hashes
    test_queries = {}
    for class_id in range(1, TOTAL_CLASSES + 1):
        name = train_dirs[class_id].name
        samples = []
        for path in _list_images(test_dirs[class_id]):
            if split is not None and split.get(f"{test_dirs[class_id].name}/{path.name}") != 0:
                raise ValueError(f"Query is not in the official test split: {path}")
            sample = _sample(path, name, identities)
            identity = sample["image_sha256"]
            if identity in forbidden_test_hashes:
                raise ValueError(f"Test content overlaps train/support/test: {path}")
            forbidden_test_hashes.add(identity)
            samples.append(sample)
        if not samples:
            raise ValueError(f"No test images for {name}")
        test_queries[name] = samples

    return SessionData(base_queries, novel_queries, support, test_queries, identities,
                       selected_rows, ec_metadata, novel_support_policy, remapped_paths)


def session_lineage(view, identities):
    """Record valid train/support overlap without treating it as test leakage."""
    supp = {canonical_path(path): identities[path]
            for paths in view.support.values() for path in paths}
    support_paths = sorted(supp)
    return {
        "query_paths": [canonical_path(row["image_path"]) for row in view.train_samples],
        "query_sha256": [row["image_sha256"] for row in view.train_samples],
        "support_paths": support_paths,
        "support_sha256": [supp[path] for path in support_paths],
    }


def save_session_support(data, session_id, session_dir):
    """Write exactly the seen EC membership for the normal Model/Kan-model.py CLI."""
    support = data.view(session_id).support
    directory = Path(session_dir) / "ec"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "Ec_all_classes.json"
    payload = json.dumps(support, ensure_ascii=False, indent=2)
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != support:
        raise ValueError(f"Existing session EC differs: {target}")
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(target)
    return directory
