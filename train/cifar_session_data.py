"""Full CIFAR-100 FSCIL data, using the existing 10-shot + synthetic EC memory."""

import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from train.kan_fusion_ranker import normalize_name
from train.kan_session_data import SessionView, _class_id, _list_images, _select_rows


ROOT = Path(__file__).resolve().parents[1]
BASE_CLASSES = 60
CLASSES_PER_SESSION = 5
TOTAL_CLASSES = 100
NOVEL_SHOTS = 10


@dataclass
class CIFARSessionData:
    base_samples: list
    novel_samples_by_class: dict
    support_by_class: dict
    test_samples_by_class: dict
    identities: dict
    support_rows_by_class: dict
    ec_metadata: dict
    novel_support_policy: str
    remapped_paths: int
    recovered_test_paths: list
    base_query_exclusions: dict
    test_duplicate_count: int

    def view(self, session_id):
        end = (TOTAL_CLASSES - BASE_CLASSES) // CLASSES_PER_SESSION
        if not 0 <= session_id <= end:
            raise ValueError(f"Invalid CIFAR-100 session: {session_id}")
        seen_count = BASE_CLASSES + CLASSES_PER_SESSION * session_id
        seen_classes = list(self.support_by_class)[:seen_count]
        support = {name: self.support_by_class[name] for name in seen_classes}
        train = self.base_samples + [sample for name in seen_classes[BASE_CLASSES:]
                                     for sample in self.novel_samples_by_class[name]]
        test = [sample for name in seen_classes for sample in self.test_samples_by_class[name]]
        return SessionView(session_id, seen_classes, support, train, test)


def _by_id(paths, description):
    classes = {}
    for path in paths:
        number = _class_id(path.name)
        if number is None:
            continue
        if number in classes:
            raise ValueError(f"Duplicate class ID {number} in {description}")
        classes[number] = path
    if set(classes) != set(range(1, TOTAL_CLASSES + 1)):
        raise ValueError(f"Expected numeric classes 1..{TOTAL_CLASSES} in {description}")
    return classes


def _content_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash_paths(paths, identities):
    missing = list(dict.fromkeys(str(path) for path in paths if str(path) not in identities))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, identity in zip(missing, pool.map(_content_id, missing)):
            identities[path] = identity


def _sample(path, name, identities):
    path = str(path)
    return {"image_path": path, "true_class": name, "image_sha256": identities[path]}


def _collect_test(dataset, test_dirs, recovery_dir):
    """Recover absent split copies from the exact local archive, outside the dataset."""
    tests = {i: [path.resolve() for path in _list_images(folder)] for i, folder in test_dirs.items()}
    archive = dataset.with_suffix(".zip")
    recovered = []
    if not archive.is_file():
        return tests, recovered

    by_name = {normalize_name(folder.name): i for i, folder in test_dirs.items()}
    expected = {i: {} for i in test_dirs}
    with zipfile.ZipFile(archive) as source:
        prefix = (dataset.name, "test")
        for item in source.infolist():
            parts = item.filename.split("/")
            if len(parts) != 4 or tuple(parts[:2]) != prefix or item.is_dir():
                continue
            class_id = by_name.get(normalize_name(parts[2]))
            if class_id is None or Path(parts[3]).suffix.lower() != ".png":
                continue
            if parts[3] in expected[class_id]:
                raise ValueError(f"Duplicate test entry in CIFAR archive: {item.filename}")
            expected[class_id][parts[3]] = item.filename
        if any(len(entries) != 100 for entries in expected.values()):
            raise ValueError("Expected 100 archived test images for every CIFAR-100 class")

        for class_id, pairs in expected.items():
            available = {path.name: path for path in tests[class_id]}
            if available.keys() - pairs.keys():
                raise ValueError(f"Local test contains unexpected files for class {class_id}")
            for name, entry in pairs.items():
                if name in available:
                    continue
                data = source.read(entry)
                target = (recovery_dir / test_dirs[class_id].name / name).resolve()
                if target.exists() and target.read_bytes() != data:
                    raise ValueError(f"Recovered test file does not match the archive: {target}")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    temporary.write_bytes(data)
                    temporary.replace(target)
                tests[class_id].append(target)
                recovered.append(str(target))
            tests[class_id].sort(key=lambda path: path.name)
    return tests, recovered


def _remap_rows(rows, class_id, train_dirs, by_name, identities):
    result = []
    alternate_paths = []
    remapped = 0
    for row in rows:
        previous = Path(row["path"])
        member_id = by_name.get(normalize_name(previous.parent.name))
        if member_id is None:
            raise ValueError(f"Unknown EC source class for {previous}")
        path = (train_dirs[member_id] / previous.name).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if class_id <= BASE_CLASSES:
            if member_id != class_id:
                raise ValueError(f"Base EC belongs to another class: {previous}")
        elif row.get("source") == "fewshot":
            if member_id != class_id:
                raise ValueError(f"Fewshot EC belongs to another class: {previous}")
        elif row.get("source") == "synthesized":
            if member_id > BASE_CLASSES and member_id != class_id:
                raise ValueError(f"Novel memory references an unavailable donor: {previous}")
        else:
            raise ValueError(f"Unknown EC source: {previous}")
        if previous.resolve() != path:
            remapped += 1
            if previous.is_file():
                alternate_paths.append((str(previous.resolve()), str(path)))
        result.append(dict(row, path=str(path)))

    _hash_paths((row["path"] for row in result), identities)
    for previous, current in alternate_paths:
        if _content_id(previous) != identities[current]:
            raise ValueError(f"EC copy differs from canonical training image: {previous}")
    return result, remapped


def load_cifar_session_data(dataset_root, ec_dir=ROOT / "Ec_result/cifar100",
                            novel_support_policy="all", recovery_dir=ROOT / "artifacts/cifar100_recovered_test"):
    """Keep every base image eligible for training after support/content exclusion.

    Novel query samples are restricted to the 10 original fewshot entries in the
    recorded EC. Test copies are never used as query training or EC support.
    """
    if novel_support_policy != "all":
        raise ValueError("This protocol uses all 40 recorded EC entries per novel class")
    dataset = Path(dataset_root).resolve()
    train_dirs = _by_id((p for p in (dataset / "train").iterdir() if p.is_dir()), "CIFAR train")
    test_dirs = _by_id((p for p in (dataset / "test").iterdir() if p.is_dir()), "CIFAR test")
    ec_files = _by_id(Path(ec_dir).glob("*_Ec.json"), "CIFAR EC")
    by_name = {normalize_name(folder.name): i for i, folder in train_dirs.items()}
    if len(by_name) != TOTAL_CLASSES:
        raise ValueError("CIFAR class names must be unique after normalization")

    tests, recovered = _collect_test(dataset, test_dirs, Path(recovery_dir))
    identities = {}
    _hash_paths((path for paths in tests.values() for path in paths), identities)
    test_hashes = {identities[str(path)] for paths in tests.values() for path in paths}
    duplicate_test = sum(map(len, tests.values())) - len(test_hashes)

    support, selected_rows, novel_queries, ec_metadata = {}, {}, {}, {}
    remapped_paths = 0
    for class_id in range(1, TOTAL_CLASSES + 1):
        name = train_dirs[class_id].name
        if normalize_name(name) != normalize_name(test_dirs[class_id].name):
            raise ValueError(f"Train/test class mismatch for {class_id}")
        payload = json.loads(ec_files[class_id].read_text(encoding="utf-8-sig"))
        if normalize_name(name) != normalize_name(payload.get("class_folder", payload["class_name"])):
            raise ValueError(f"EC class mismatch for {class_id}")
        rows = sorted(payload["Ec"], key=lambda row: row["rank"])
        if len({row["rank"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate EC rank for {name}")
        if class_id <= BASE_CLASSES:
            if len(rows) < 10:
                raise ValueError(f"Fewer than 10 base EC entries for {name}")
            rows = _select_rows(rows, "top10")
        elif (len(rows) != 40 or payload.get("num_fewshot") != NOVEL_SHOTS or
              payload.get("num_synthesized") != 30 or
              sum(row.get("source") == "fewshot" for row in rows) != 10 or
              sum(row.get("source") == "synthesized" for row in rows) != 30):
            raise ValueError(f"Expected 10 fewshot and 30 synthesized entries for {name}")
        rows, remapped = _remap_rows(rows, class_id, train_dirs, by_name, identities)
        remapped_paths += remapped
        overlapping = [row for row in rows if identities[row["path"]] in test_hashes]
        if overlapping:
            if class_id <= BASE_CLASSES or any(row.get("source") != "synthesized" for row in overlapping):
                raise ValueError(f"Selected EC overlaps held-out test content for {name}")
            # Official CIFAR-100 has a byte-identical train/test duplicate (cichlid_fish_s_000051
            # vs cichlid_s_000047). Drop synthesized donors that match held-out test bytes so
            # the full 10,000-image test split remains strictly disjoint from EC memory.
            rows = [row for row in rows if identities[row["path"]] not in test_hashes]
        if len(rows) < 2:
            raise ValueError(f"EC needs multiple images for leave-one-out scoring: {name}")
        selected_rows[name] = rows
        support[name] = [row["path"] for row in rows]
        meta = {key: value for key, value in payload.items() if key != "Ec"}
        if overlapping:
            meta["excluded_test_overlap_paths"] = [row["path"] for row in overlapping]
        ec_metadata[name] = meta
        if class_id > BASE_CLASSES:
            novel_queries[name] = [_sample(row["path"], name, identities)
                                   for row in rows if row["source"] == "fewshot"]

    base_support_hashes = {identities[path] for name in list(support)[:BASE_CLASSES]
                           for path in support[name]}
    base_by_class = {}
    for class_id in range(1, BASE_CLASSES + 1):
        name = train_dirs[class_id].name
        paths = [path.resolve() for path in _list_images(train_dirs[class_id])]
        if len(paths) != 500:
            raise ValueError(f"Expected 500 base training images, got {len(paths)} for {name}")
        base_by_class[name] = paths
    _hash_paths((path for paths in base_by_class.values() for path in paths), identities)

    used = set()
    base_queries = []
    exclusions = dict(support=0, duplicate=0, test_overlap=0)
    for name, paths in base_by_class.items():
        before = len(base_queries)
        for path in paths:
            identity = identities[str(path)]
            if identity in base_support_hashes:
                exclusions["support"] += 1
            elif identity in test_hashes:
                exclusions["test_overlap"] += 1
            elif identity in used:
                exclusions["duplicate"] += 1
            else:
                base_queries.append(_sample(path, name, identities))
                used.add(identity)
        if len(base_queries) == before:
            raise ValueError(f"No disjoint base query for {name}")

    for samples in novel_queries.values():
        for sample in samples:
            identity = sample["image_sha256"]
            if identity in used or identity in test_hashes:
                raise ValueError(f"Duplicate/held-out novel fewshot: {sample['image_path']}")
            used.add(identity)
    test_queries = {}
    for class_id in range(1, TOTAL_CLASSES + 1):
        name = train_dirs[class_id].name
        test_queries[name] = [_sample(path, name, identities) for path in tests[class_id]]

    return CIFARSessionData(base_queries, novel_queries, support, test_queries,
                            identities, selected_rows, ec_metadata, novel_support_policy,
                            remapped_paths, recovered, exclusions, duplicate_test)
