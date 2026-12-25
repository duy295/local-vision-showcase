"""Package the PoMu KAN inputs from the local VietForest checkout."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path, PureWindowsPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REPO = HERE.parents[3]
FUZZY = REPO / "weights" / "vietforest"
EMBEDDINGS = REPO / "artifacts" / "vietforest" / "clip"
RANKER = "train/kan_fusion_ranker.py"
PIPELINE_CODE = (
    RANKER, "train/__init__.py", "train/clip_topk_from_json_fixed.py",
    "train/predict_all.py", "train/Ec_generate.py", "Model/__init__.py",
    "Model/FuzzyModel.py", "Model/kan_model.py", "backbone/__init__.py",
    "backbone/feature_extract.py", "backbone/relation_net.py", "backbone/calculate_score.py",
    "src/__init__.py", "src/bioclip_plants.py", "utils/__init__.py", "utils/vietforest.py",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_json(archive, name, value):
    archive.writestr(name, json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def add_scores(archive, class_ids):
    source = RUN / "kan_quickstart_pomu" / "02_fuzzy_ec_scores.json"
    rows = load_json(source)["results"]
    packed = []
    expected = set(class_ids)
    for row in rows:
        label = row["true_class_raw"]
        final = row["final_topk"]
        fuzzy = [{"class_raw": x["class_raw"], "mean_score": x["mean_score"], "rank": x["rank"]}
                 for x in final["top_k"]]
        clip = [{"class_name": x["class_name"], "similarity": x["similarity"], "rank": x["rank"]}
                for x in final["clip_topk"]]
        if (len(fuzzy) != len(expected) or len(clip) != len(expected)
                or {x["class_raw"] for x in fuzzy} != expected
                or {x["class_name"] for x in clip} != expected
                or label not in expected or row["global_topk"]["top_k"] or row["global_topk"]["clip_topk"]):
            raise ValueError(f"Unexpected candidates or global input for {row['image_path']}")
        packed.append({
            "image_path": f"{label}/{PureWindowsPath(row['image_path']).name}",
            "true_class_raw": label,
            "final_topk": {"top_k": fuzzy, "clip_topk": clip},
        })
    add_json(archive, "02_fuzzy_ec_scores.json", {"results": packed})
    archive.write(REPO / RANKER, RANKER)
    return len(packed)


def add_images(archive, base, class_ids, image_root, query_manifest, original_zip):
    split = load_json(FUZZY / "splits.json")
    if class_ids != split["class_ids"]:
        raise ValueError("Base Ec classes must match the archived fuzzy split")
    train = {row["path"]: row for row in split["splits"]["train"]}
    held_out = {row["sha256"] for row in split["splits"]["test"]}
    support_hashes = {train[item["relative_path"]]["sha256"] for items in base.values() for item in items}

    def add_image(relative):
        target = (image_root / relative).resolve()
        if not target.is_relative_to(image_root):
            raise ValueError(f"Image path outside dataset: {target}")
        if original_zip is None:
            content = target.read_bytes()
        else:
            content = original_zip.read(f"{image_root.name}/{relative}")
        digest = hashlib.sha256(content).hexdigest()
        if digest != train[relative]["sha256"]:
            raise ValueError(f"Image SHA-256 mismatches original fuzzy split: {relative}")
        name = f"images/{relative}"
        archive.writestr(name, content, compress_type=ZIP_STORED)
        return name

    portable_ec = {}
    for class_id in class_ids:
        items = sorted(base[class_id], key=lambda item: item["rank"])[:5]
        if len(items) != 5 or any(train[item["relative_path"]]["class_id"] != class_id for item in items):
            raise ValueError(f"Expected five support images from class {class_id}")
        portable_ec[class_id] = [
            {**item, "path": add_image(item["relative_path"])} for item in items
        ]

    queries = []
    seen = set()
    for row in load_json(query_manifest):
        path = Path(row["image_path"])
        path = path if path.is_absolute() else query_manifest.parent / path
        relative = path.resolve().relative_to(image_root).as_posix()
        reference = train[relative]
        label, digest = row["true_class"], reference["sha256"]
        if label != reference["class_id"] or digest in seen or digest in support_hashes or digest in held_out:
            raise ValueError(f"Invalid or overlapping KAN query: {relative}")
        seen.add(digest)
        queries.append({"image_path": add_image(relative), "true_class": label})
    if len(queries) < 5:
        raise ValueError("KAN requires at least five labeled query images")

    add_json(archive, "train_queries.json", queries)
    add_json(archive, "ec_base/Ec_all_classes.json", portable_ec)
    for name in PIPELINE_CODE:
        archive.write(REPO / name, name)
    for name in ("backbone_full.pth", "relation_full.pth", "score_combiner_full.pth"):
        archive.write(FUZZY / name, f"weights/fuzzy/{name}", compress_type=ZIP_STORED)
    for name in ("open_clip_config.json", "open_clip_pytorch_model.bin"):
        archive.write(REPO / "weights" / "bioclip" / name, f"weights/bioclip/{name}", compress_type=ZIP_STORED)
    archive.write(EMBEDDINGS / "metadata.json", "embeddings/metadata.json")
    for class_id in class_ids:
        name = f"VietForest/{class_id}_final.json"
        archive.write(EMBEDDINGS / name, f"embeddings/{name}")
    return len(queries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("scores", "images"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--image-root", type=Path, default=REPO.parent / "tree-co LAN" / "AI")
    parser.add_argument("--image-archive", type=Path, help="Optional original ZIP with the image-root folder inside")
    parser.add_argument("--query-manifest", type=Path, default=RUN / "kan" / "train_queries.json")
    args = parser.parse_args()
    output = args.output or HERE / f"vietforest_kan_{args.mode}.zip"
    if output.exists():
        parser.error(f"Use a new output filename: {output}")
    base = load_json(RUN / "ec_base" / "Ec_all_classes.json")
    class_ids = sorted(base)
    created = False
    try:
        with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            created = True
            if args.mode == "scores":
                query_count = add_scores(archive, class_ids)
            else:
                source_zip = args.image_archive or args.image_root.with_suffix(".zip")
                source = ZipFile(source_zip) if args.image_archive or source_zip.is_file() else nullcontext(None)
                with source as original_zip:
                    query_count = add_images(
                        archive, base, class_ids, args.image_root.resolve(),
                        args.query_manifest.resolve(strict=True), original_zip,
                    )
            add_json(archive, "kan_bundle.json", {
                "mode": args.mode, "base_class_ids": class_ids, "query_count": query_count,
            })
    except Exception:
        if created and output.is_file():
            output.unlink()
        raise
    print(f"{output.resolve()} | {query_count} queries | {len(class_ids)} classes")


if __name__ == "__main__":
    main()
