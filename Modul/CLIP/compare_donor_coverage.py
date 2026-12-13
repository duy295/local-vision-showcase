"""Plot paired nearest-donor distances for novel ECs with and without CLIP."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel


TIE_TOLERANCE = 1e-6
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_FIELDS = (
    "class_folder", "query_path", "with_clip_donor_path", "without_clip_donor_path",
    "distance_with_clip", "distance_without_clip", "delta", "winner",
)


def load_ec_directory(directory):
    classes = {}
    for source in sorted(directory.glob("*_Ec.json")):
        document = json.loads(source.read_text(encoding="utf-8-sig"))
        name = document.get("class_folder")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError(f"Invalid or missing class_folder in {source}")
        if name in classes:
            raise ValueError(f"Duplicate EC for {name} in {directory}")
        if not isinstance(document.get("Ec"), list):
            raise ValueError(f"Missing EC image list in {source}")
        classes[name] = (source, document["Ec"])
    if not classes:
        raise ValueError(f"No per-class *_Ec.json files in {directory}")
    return classes


def ranked_paths(ec, role):
    source, entries = ec
    selected = []
    for position, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or entry.get("source") != role:
            continue
        name = entry.get("path")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Missing {role} image path in {source}")
        rank = entry.get("rank", position)
        if not isinstance(rank, int) or rank < 1:
            raise ValueError(f"Expected a positive integer rank for {name} in {source}")
        path = Path(name)
        if not path.is_absolute():
            local = source.parent / path
            path = local if local.is_file() else ROOT / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Cannot find {role} image {path} from {source}")
        selected.append((rank, path))
    paths = [path for _, path in sorted(selected, key=lambda pair: pair[0])]
    if not paths:
        raise ValueError(f"No source={role!r} images in {source}")
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate {role} image paths in {source}")
    return paths


def prepare_classes(with_clip_dir, without_clip_dir, test_dir):
    clip_ec = load_ec_directory(with_clip_dir)
    no_clip_ec = load_ec_directory(without_clip_dir)
    missing = sorted(clip_ec.keys() - no_clip_ec.keys())
    if missing:
        raise ValueError(f"Missing no-CLIP EC for classes: {', '.join(missing)}")

    classes = {}
    ec_images, queries = set(), set()
    for name in sorted(clip_ec):
        clip = clip_ec[name]
        no_clip = no_clip_ec[name]
        fewshot = ranked_paths(clip, "fewshot")
        if set(fewshot) != set(ranked_paths(no_clip, "fewshot")):
            raise ValueError(f"The two ECs for {name} use different few-shot images")
        clip_donors = ranked_paths(clip, "synthesized")
        no_clip_donors = ranked_paths(no_clip, "synthesized")
        k = min(len(clip_donors), len(no_clip_donors))
        folder = test_dir / name
        class_queries = sorted({
            file.resolve() for file in folder.glob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        })
        if not class_queries:
            raise ValueError(f"No test images in {folder}")
        classes[name] = {
            "queries": class_queries,
            "fewshot_paths": fewshot,
            "with_clip_ec": clip[0],
            "without_clip_ec": no_clip[0],
            "donor_count_with_clip": len(clip_donors),
            "donor_count_without_clip": len(no_clip_donors),
            "matched_donors": k,
            "used_donors_with_clip": clip_donors[:k],
            "used_donors_without_clip": no_clip_donors[:k],
        }
        ec_images.update(fewshot + clip_donors + no_clip_donors)
        queries.update(class_queries)
    overlap = ec_images & queries
    if overlap:
        raise ValueError(f"Test image also occurs in an EC: {min(overlap)}")
    return classes


@torch.inference_mode()
def extract_features(paths, model, batch_size):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    features = {}
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        images = []
        for path in batch:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        final, _, _ = model.extract(torch.stack(images), normalize=True)
        if not torch.isfinite(final).all():
            raise ValueError(f"Non-finite features in batch starting at {batch[0]}")
        features.update(zip(batch, final.cpu()))
    return features


def nearest_donors(query_features, donors, features):
    donor_features = torch.stack([features[path] for path in donors])
    distances = torch.cdist(
        query_features, donor_features, p=2, compute_mode="donot_use_mm_for_euclid_dist"
    )
    closest = distances.min(dim=1)
    return closest.values.tolist(), [donors[i] for i in closest.indices.tolist()]


def compare_queries(classes, features):
    rows = []
    for name, data in classes.items():
        queries = data["queries"]
        query_features = torch.stack([features[path] for path in queries])
        d_clip, closest_clip = nearest_donors(query_features, data["used_donors_with_clip"], features)
        d_no_clip, closest_no_clip = nearest_donors(query_features, data["used_donors_without_clip"], features)
        for query, clip, no_clip, p_clip, p_no_clip in zip(
                queries, d_clip, d_no_clip, closest_clip, closest_no_clip):
            delta = no_clip - clip
            if abs(delta) <= TIE_TOLERANCE:
                winner = "tie"
            else:
                winner = "with_clip" if delta > 0 else "without_clip"
            rows.append(dict(class_folder=name, query_path=query, with_clip_donor_path=p_clip,
                             without_clip_donor_path=p_no_clip, distance_with_clip=clip,
                             distance_without_clip=no_clip, delta=delta, winner=winner))
    return rows


def plot_delta(rows, summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor="white", layout="constrained")
    extent = max(max(abs(row["delta"]) for row in rows), 4 * TIE_TOLERANCE)
    edges = np.linspace(0, extent * 1.025, 13)
    handles = []
    for winner, color, label, bins in (
        ("without_clip", "#64748b", "No CLIP closer", -edges[::-1]),
        ("with_clip", "#1f77b4", "CLIP closer", edges),
    ):
        deltas = [row["delta"] for row in rows if row["winner"] == winner]
        ax.hist(deltas, bins=bins, color=color, edgecolor="white", linewidth=.6)
        handles.append(Patch(facecolor=color, label=f"{label} ({len(deltas)})"))
    ax.axvline(0, color="#202020", linestyle="--", linewidth=1.25, zorder=4)
    ax.set_xlim(-edges[-1], edges[-1])
    ax.set_xlabel("Paired distance difference (No CLIP − CLIP)")
    ax.set_ylabel("Novel test images")
    ax.set_title("Nearest-donor coverage on novel classes", pad=12, fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0", linewidth=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, loc="upper right", frameon=False)
    footnote = (f"N = {summary['num_queries']}  |  Median Δ = {summary['median_delta']:+.4f}  |  "
                f"Ties = {summary['ties']} (counted separately)")
    fig.supxlabel(footnote, fontsize=9)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with_clip_dir", required=True, type=Path)
    parser.add_argument("--without_clip_dir", required=True, type=Path)
    parser.add_argument("--test_dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--batch_size", default=4, type=int)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    classes = prepare_classes(args.with_clip_dir.resolve(), args.without_clip_dir.resolve(), args.test_dir.resolve())
    paths = sorted({path for data in classes.values()
                    for key in ("queries", "used_donors_with_clip", "used_donors_without_clip")
                    for path in data[key]})
    torch.set_num_threads(2)
    print(f"Extracting final features for {len(paths)} unique images across {len(classes)} classes.", flush=True)
    model = FuzzyModel.load(args.weights, device=args.device, profile="predict")
    rows = compare_queries(classes, extract_features(paths, model, args.batch_size))
    summary = {
        "num_queries": len(rows),
        "num_classes": len(classes),
        "num_unique_images_encoded": len(paths),
        "with_clip_closer": sum(row["winner"] == "with_clip" for row in rows),
        "without_clip_closer": sum(row["winner"] == "without_clip" for row in rows),
        "ties": sum(row["winner"] == "tie" for row in rows),
        "median_delta": float(np.median([row["delta"] for row in rows])),
        "tie_tolerance": TIE_TOLERANCE,
        "delta_definition": "distance_without_clip - distance_with_clip",
        "distance": "Euclidean distance to the nearest matched donor in the shared L2-normalized final features",
        "matching": "First min donor count in ascending EC rank per class; only source=synthesized",
        "with_clip_dir": args.with_clip_dir.resolve(),
        "without_clip_dir": args.without_clip_dir.resolve(),
        "test_dir": args.test_dir.resolve(),
        "weights": args.weights.resolve(),
        "device": args.device,
        "classes": {
            name: {key: value for key, value in data.items() if key != "queries"}
                  | {"num_queries": len(data["queries"])}
            for name, data in classes.items()
        },
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "donor_distances.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")
    plot_delta(rows, summary, out / "donor_distance_delta.png")
    print(f"{summary['num_queries']} test images, {summary['with_clip_closer']} with CLIP closer, "
          f"{summary['without_clip_closer']} without CLIP closer, {summary['ties']} tied. "
          f"Median delta: {summary['median_delta']:+.6f}. Output: {out.resolve()}")


if __name__ == "__main__":
    main()
