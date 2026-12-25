"""Plot ranked EC and original class images in a shared t-SNE projection."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from sklearn.manifold import TSNE
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel
from train.kan_fusion_ranker import normalize_name

BRANCHES = {"final": 0, "global": 1, "patch": 2}
EC_SIZES = (5, 10, 15, 20)
TOP_EC_MEAN_SIZE = 5
TOP_EC_MEAN_COLOR = "#f97316"
TOP_EC_MEAN_EDGE = "#542400"
SYNTH_COLOR = "#ed791f"
ORIGINAL_COLOR = "#1f77b4"
REGION_COLOR = "#8e769d"


def load_ec_entries(source, *, class_limit=0, images_per_class=0, validate_paths=True):
    """Load individual EC JSON or merged class->Ec files, retaining provenance."""
    source = Path(source).resolve()
    if source.is_dir():
        files = sorted(source.glob("*_Ec.json"))
        if not files:
            files = [source / "Ec_all_classes.json"]
    else:
        files = [source]
    classes = {}
    for file in files:
        payload = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "Ec" in payload:
            documents = [(payload.get("class_folder") or payload.get("class_name") or file.stem,
                          payload["Ec"])]
        elif isinstance(payload, dict):
            documents = [(name, value.get("Ec", []) if isinstance(value, dict) else value)
                         for name, value in payload.items()]
        else:
            raise ValueError(f"Expected EC object in {file}")
        for name, entries in documents:
            if not isinstance(entries, list):
                raise ValueError(f"Expected EC image list for {name} in {file}")
            key = normalize_name(name)
            if key in classes:
                raise ValueError(f"Duplicate EC class {key!r}")
            selected = []
            for rank, item in enumerate(entries, 1):
                row = dict(item) if isinstance(item, dict) else {"path": item}
                if not row.get("path"):
                    raise ValueError(f"Missing EC image path in {file}, class {name}")
                path = Path(row["path"])
                if not path.is_absolute():
                    local = file.parent / path
                    path = local if local.is_file() else ROOT / path
                row.update(path=str(path.resolve()), source=row.get("source", "unspecified"),
                           rank=row.get("rank", rank), source_json=str(file))
                if validate_paths and not path.is_file():
                    raise FileNotFoundError(f"EC image not found: {path}")
                selected.append(row)
            selected.sort(key=lambda row: row["rank"])
            if images_per_class:
                selected = selected[:images_per_class]
            if not selected:
                raise ValueError(f"No EC images in class {name}")
            classes[key] = dict(class_name=name, entries=selected)
    names = sorted(classes)
    if class_limit:
        names = names[:class_limit]
    if not names:
        raise ValueError(f"No EC classes found in {source}")
    return {name: classes[name] for name in names}


def select_comparison_inputs(ec_classes, original_data):
    if len(ec_classes) != 1:
        raise ValueError("--original_data requires one EC class. Pass its per-class EC JSON.")
    key, ec = next(iter(ec_classes.items()))
    entries = [entry for entry in ec["entries"] if entry["source"] == "synthesized"]
    if not entries:
        if any(entry["source"] not in ("unspecified", "", None) for entry in ec["entries"]):
            raise ValueError(f"EC for {ec['class_name']!r} contains no synthesized entries.")
        entries = ec["entries"]

    root = Path(original_data).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Original image directory not found: {root}")
    folders = ([root] if normalize_name(root.name) == key else
               [path for path in root.iterdir() if path.is_dir() and normalize_name(path.name) == key])
    if len(folders) != 1:
        raise ValueError(f"Expected one original image folder for {ec['class_name']!r} in {root}")
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths = sorted(path for path in folders[0].iterdir()
                   if path.is_file() and path.suffix.lower() in extensions)
    if not paths:
        raise ValueError(f"No original images found in {folders[0]}")
    original = dict(class_name=ec["class_name"], entries=[
        dict(path=str(path.resolve()), source="original", rank=None) for path in paths])
    return {key: dict(ec, entries=entries)}, {key: original}


def check_disjoint_images(ec_paths, original_paths):
    fingerprints = set()
    for path in ec_paths:
        with Path(path).open("rb") as stream:
            fingerprints.add(hashlib.file_digest(stream, "sha256").digest())
    for path in original_paths:
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").digest() in fingerprints:
                raise ValueError(f"Image appears in both EC and original inputs: {path}. "
                                 "Use independent original images of the same class.")


def select_fewshot_sources(full_synth_classes, explicit_average=None, *, allow_untagged=False):
    """Select complete few-shot inputs before any limit on plotted EC images.

    An explicit average source declares otherwise untagged entries to be
    few-shot images. A known non-few-shot tag is never accepted in that source.
    A ranked EC with only untagged entries can be plotted without a centroid.
    """
    source = explicit_average if explicit_average is not None else full_synth_classes
    selected = {}
    for key in full_synth_classes:
        if key not in source:
            raise ValueError(f"Few-shot average source is missing class {key!r}")
        group = source[key]
        entries = []
        for entry in group["entries"]:
            tag = entry.get("source", "unspecified")
            if explicit_average is not None:
                if tag not in ("fewshot", "unspecified", "", None):
                    raise ValueError(f"Explicit --average_ec_dir must contain few-shot images only; "
                                     f"class {key!r} has source={tag!r}")
                entries.append(dict(entry, source="fewshot", source_original=tag,
                                    fewshot_declaration="explicit_average_ec_dir"))
            elif tag == "fewshot":
                entries.append(entry)
        if not entries:
            if allow_untagged and explicit_average is None and all(
                entry.get("source", "unspecified") in ("unspecified", "", None)
                for entry in group["entries"]
            ):
                continue
            raise ValueError(f"Class {key!r} has no source='fewshot' entries. Supply tagged synthesizer "
                             "output or declare a few-shot-only input with --average_ec_dir.")
        selected[key] = dict(group, entries=entries)
    return selected


def build_joint_features(synth_classes, average_classes, features, *,
                         allow_missing_average=False, top_ec_entries=None, original_classes=None):
    """Build image vectors and arithmetic means of their normalized features."""
    rows, vectors = [], []
    for key, group in synth_classes.items():
        for position, entry in enumerate(group["entries"], 1):
            vectors.append(features[entry["path"]])
            rows.append(dict(method="synthesizer_ec", class_key=key,
                             class_name=group["class_name"], source=entry["source"],
                             rank=entry.get("rank", position), ec_position=position,
                             image_path=entry["path"], source_paths=[entry["path"]],
                             ec_entry=entry))
    for key, group in (original_classes or {}).items():
        for entry in group["entries"]:
            vectors.append(features[entry["path"]])
            rows.append(dict(method="original_data", class_key=key, class_name=group["class_name"],
                             source=entry["source"], rank=None, ec_position=None, image_path=entry["path"],
                             source_paths=[entry["path"]], ec_entry=entry))
    mean_inputs = [(key, "top5_ec_mean", "top5_ec_arithmetic_mean", entries)
                   for key, entries in (top_ec_entries or {}).items()]
    for key in synth_classes:
        if key not in average_classes:
            if allow_missing_average:
                continue
            raise ValueError(f"Average source is missing class {key!r}")
        group = average_classes[key]
        fewshot_entries = [entry for entry in group["entries"] if entry.get("source") == "fewshot"]
        if not fewshot_entries:
            raise ValueError(f"No declared few-shot feature inputs for class {key!r}")
        mean_inputs.append((key, "average", "fewshot_arithmetic_mean", fewshot_entries))
    for key, method, source, entries in mean_inputs:
        paths = [entry["path"] for entry in entries]
        vectors.append(np.stack([features[path] for path in paths]).mean(axis=0))
        rows.append(dict(method=method, class_key=key,
                         class_name=synth_classes[key]["class_name"], source=source,
                         rank=None, ec_position=None,
                         image_path="", source_paths=paths, ec_entries=entries))
    X = np.stack(vectors).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite input features")
    return X, rows


def record_distances_to_top5_mean(features, rows):
    """Measure distance in the backbone feature space used as input to t-SNE."""
    means = {row["class_key"]: vector for row, vector in zip(rows, features)
             if row["method"] == "top5_ec_mean"}
    for row, vector in zip(rows, features):
        mean = means.get(row["class_key"])
        row["distance_to_top5_mean"] = (
            float(np.linalg.norm(vector - mean))
            if row["method"] == "synthesizer_ec" and mean is not None else None
        )


def project_joint(X, *, perplexity=30., seed=42, max_iter=1000):
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 2:
        raise ValueError("t-SNE requires >= 3 total plotted points with >= 2 feature dimensions")
    if perplexity <= 0 or max_iter < 250:
        raise ValueError("perplexity must be positive and max_iter must be >= 250")
    effective = min(float(perplexity), float(X.shape[0] - 1))
    projection = TSNE(n_components=2, perplexity=effective, init="pca",
                      learning_rate="auto", random_state=seed,
                      max_iter=max_iter).fit_transform(X)
    if not np.isfinite(projection).all():
        raise ValueError("Non-finite t-SNE coordinates")
    return projection, effective


def shared_local_radius(points):
    neighbor = min(3, len(points) - 1)
    # The first neighbor is the point itself.
    distances, _ = cKDTree(points).query(points, k=neighbor + 1)
    return float(np.median(distances[:, -1]))


def draw_shared_local_region(ax, synthetic, original, radius, center, half_span):
    if radius <= 0:
        return False
    x, y = np.meshgrid(*(np.linspace(value - half_span, value + half_span, 350) for value in center))
    grid = np.column_stack((x.ravel(), y.ravel()))
    distances = sum(cKDTree(group).query(grid)[0] for group in (synthetic, original)).reshape(x.shape)
    if distances.min() >= radius:
        return False
    ax.contourf(x, y, distances, levels=[0, radius], colors=[REGION_COLOR], alpha=.16, zorder=1)
    ax.contour(x, y, distances, levels=[radius], colors=[REGION_COLOR], alpha=.75,
               linewidths=1.25, zorder=2)
    return True


def plot_joint(points, rows, output, *, sizes=None, region_radius=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    names = sorted({row["class_key"] for row in rows})
    class_cmap = plt.get_cmap("tab20" if len(names) <= 20 else "turbo")
    colors = {key: class_cmap(i / max(1, len(names) - 1)) for i, key in enumerate(names)}
    by_group = {}
    for index, row in enumerate(rows):
        by_group.setdefault((row["method"], row["class_key"]), []).append(index)
    methods = {method for method, _ in by_group}
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    half_span = max(float(np.ptp(points, axis=0).max()) * .57, 1e-6)
    ink = "#183047"

    for cap in sizes or (None,):
        fig, ax = plt.subplots(figsize=(7.5, 7.4), facecolor="white", layout="constrained")
        ax.set_facecolor("white")
        active_groups = {(method, key): [i for i in indices if cap is None or cap in rows[i]["ec_sizes"]]
                         for (method, key), indices in by_group.items()}
        comparison = region_radius is not None
        has_region = False
        if comparison:
            key = names[0]
            has_region = draw_shared_local_region(
                ax, points[active_groups["synthesizer_ec", key]], points[active_groups["original_data", key]],
                region_radius, center, half_span)
        for (method, key), active in active_groups.items():
            if not active:
                continue
            xy = points[active]
            if comparison:
                synthetic = method == "synthesizer_ec"
                ax.scatter(*xy.T, marker="D" if synthetic else "o", s=118 if synthetic else 102,
                           color=SYNTH_COLOR if synthetic else ORIGINAL_COLOR,
                           edgecolors="white", linewidths=1., zorder=4 if synthetic else 3)
            elif method == "top5_ec_mean":
                ax.scatter(*xy.T, marker="*", s=685, color=TOP_EC_MEAN_COLOR,
                           edgecolors=TOP_EC_MEAN_EDGE, linewidths=1.6, zorder=5)
            elif method == "average":
                ax.scatter(*xy.T, marker="X", s=200, color=colors[key], edgecolors=ink, zorder=4)
            else:
                edge = colors[key] if len(names) > 1 else "#ffffff"
                ax.scatter(*xy.T, s=140, color=ORIGINAL_COLOR, edgecolors=edge, linewidths=.8, zorder=3)

        title = f"Top {cap} EC" if cap is not None else "Ranked EC"
        ax.set_title(title, loc="center", fontsize=22 if comparison else 25, color="black", pad=11)
        handles = []
        if comparison:
            handles = [Line2D([], [], linestyle="none", marker=marker, markersize=11,
                              markerfacecolor=color, markeredgecolor="white", label=label)
                       for marker, color, label in [("D", SYNTH_COLOR, "Synthesized EC"),
                                                    ("o", ORIGINAL_COLOR, "Original images")]]
        if has_region:
            handles.append(Patch(facecolor=REGION_COLOR, edgecolor=REGION_COLOR, alpha=.3,
                                 label="Shared local region"))
        if "top5_ec_mean" in methods:
            handles.append(Line2D([], [], linestyle="none", marker="*", markersize=18,
                                  markerfacecolor=TOP_EC_MEAN_COLOR, markeredgecolor=TOP_EC_MEAN_EDGE,
                                  label="Top 5 feature mean"))
        if "average" in methods:
            handles.append(Line2D([], [], linestyle="none", marker="X", markersize=12,
                                  markerfacecolor="#52667a", markeredgecolor=ink, label="Few-shot mean"))
        if handles:
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.12),
                      ncol=min(3 if comparison else 2, len(handles)), fontsize=13 if comparison else 15,
                      columnspacing=1.3,
                      handletextpad=.55, frameon=False, labelcolor="black")
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_aspect("equal")
        ax.set_xlabel(r"Horizontal embedding coordinate $z_x$ (arbitrary units)", fontsize=15, color="black")
        ax.set_ylabel(r"Vertical embedding coordinate $z_y$ (arbitrary units)", fontsize=15, color="black")
        ax.tick_params(colors="black", labelsize=15, length=0)
        ax.set_axisbelow(True)
        ax.grid(color="#e3ebf2", linewidth=.8)
        for spine in ax.spines.values():
            spine.set_color("#d0dde8")
        target = output.with_stem(f"{output.stem}_top{cap}") if cap is not None else output
        fig.savefig(target, dpi=180)
        plt.close(fig)
    return dict(enumerate(names))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synth_ec_dir", required=True, help="Ranked EC JSON or directory of EC files")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--original_data", default="",
                            help="Original images of the EC class, or their parent dataset folder")
    comparison.add_argument("--average_ec_dir", default="",
                            help="Explicit few-shot-only EC source for the ranked EC visualization")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--feature", choices=BRANCHES, default="final")
    parser.add_argument("--class_limit", type=int, default=0)
    parser.add_argument("--images_per_class", type=int, default=0,
                        help="Show one EC size instead of the default top 5, 10, 15, and 20")
    parser.add_argument("--perplexity", type=float, default=30.)
    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cpu_threads", type=int, default=2)
    parser.add_argument("--output_dir", default="output_json/tsne")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if min(args.class_limit, args.images_per_class) < 0 or args.cpu_threads <= 0:
        raise ValueError("Limits must be nonnegative and cpu_threads positive")
    torch.set_num_threads(args.cpu_threads)
    full_synth = load_ec_entries(args.synth_ec_dir, class_limit=args.class_limit, validate_paths=False)
    original, selected_average, top_ec_entries = {}, {}, {}
    if args.original_data:
        full_synth, original = select_comparison_inputs(full_synth, args.original_data)
    else:
        explicit_average = load_ec_entries(args.average_ec_dir, validate_paths=False) if args.average_ec_dir else None
        selected_average = select_fewshot_sources(full_synth, explicit_average, allow_untagged=True)
        top_ec_entries = {key: group["entries"][:TOP_EC_MEAN_SIZE] for key, group in full_synth.items()
                          if len(group["entries"]) >= TOP_EC_MEAN_SIZE}
    max_available = max(len(group["entries"]) for group in full_synth.values())
    sizes = ([args.images_per_class] if args.images_per_class
             else [size for size in EC_SIZES if size <= max_available] or [max_available])
    synth = {key: dict(group, entries=group["entries"][:sizes[-1]])
             for key, group in full_synth.items()}
    paths = {entry["path"] for groups in (synth, selected_average, original)
             for group in groups.values() for entry in group["entries"]}
    paths.update(entry["path"] for entries in top_ec_entries.values() for entry in entries)
    paths = sorted(paths)
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"EC image not found: {path}")
    if original:
        check_disjoint_images(
            (entry["path"] for group in synth.values() for entry in group["entries"]),
            (entry["path"] for group in original.values() for entry in group["entries"]))
    model = FuzzyModel.load(args.weights, device=args.device, profile="predict")
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    features = {}
    with torch.no_grad():
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0)
            feature = model.extract(tensor, normalize=True)[BRANCHES[args.feature]]
            features[path] = feature[0].cpu().numpy()
    X, rows = build_joint_features(synth, selected_average, features,
                                   allow_missing_average=True, top_ec_entries=top_ec_entries,
                                   original_classes=original)
    record_distances_to_top5_mean(X, rows)
    for row in rows:
        position = row["ec_position"]
        row["ec_sizes"] = [size for size in sizes if position is None or position <= size]
    points, effective = project_joint(X, perplexity=args.perplexity, seed=args.seed, max_iter=args.max_iter)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    radius = shared_local_radius(points) if original else None
    class_indices = plot_joint(points, rows, output / "exemplars_tsne.png", sizes=sizes, region_radius=radius)
    row_fields = ["method", "class_key", "class_name", "source", "image_path", "rank", "ec_position",
                  "distance_to_top5_mean"]
    with (output / "coordinates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row_fields + ["source_paths", "ec_sizes", "x", "y"])
        writer.writeheader()
        for row, point in zip(rows, points):
            writer.writerow({key: row[key] for key in row_fields} | dict(
                source_paths=json.dumps(row["source_paths"]), ec_sizes=json.dumps(row["ec_sizes"]),
                x=float(point[0]), y=float(point[1])))
    if args.average_ec_dir:
        average_input_kind = "explicit declared few-shot-only EC source"
    elif selected_average:
        average_input_kind = "all source='fewshot' entries from the input EC before plot limits"
    else:
        average_input_kind = "unavailable"
    metadata = dict(synth_ec_source=str(Path(args.synth_ec_dir).resolve()),
                    average_ec_source=str(Path(args.average_ec_dir or args.synth_ec_dir).resolve())
                        if selected_average else None,
                    average_input_kind=average_input_kind,
                    average_unavailable_classes=sorted(synth.keys() - selected_average.keys()),
                    plotted_ec_images_per_class_limit=args.images_per_class,
                    ec_sizes=sizes,
                    plot_files=[f"exemplars_tsne_top{size}.png" for size in sizes],
                    ec_image_counts_by_size={size: {key: min(size, len(group["entries"]))
                                                   for key, group in synth.items()} for size in sizes},
                    average_fewshot_counts={key: len(group["entries"]) for key, group in selected_average.items()},
                    average_uses_same_selected_images=len(selected_average) == len(synth) and all(
                        [entry["path"] for entry in synth[key]["entries"]] ==
                        [entry["path"] for entry in selected_average[key]["entries"]]
                        for key in synth),
                    extractor="FuzzyModel.backbone (unchanged HybridResNetBackbone)",
                    weights=str(Path(args.weights).resolve()), profile="predict", feature=args.feature,
                    feature_dimension=int(X.shape[1]),
                    normalization="Each image feature is L2-normalized along feature dimension before projection/averaging.",
                    average_formula="arithmetic_mean(L2(feature(fewshot_image)) for fewshot_image in source_paths)"
                        " without renormalizing the mean" if selected_average else None,
                    top5_ec_mean_formula="arithmetic_mean(L2(feature(image)) for the first five ranked EC entries)"
                        if top_ec_entries else None,
                    distance_to_top5_mean="Euclidean distance to the class top-5 mean before t-SNE"
                        if top_ec_entries else None,
                    projection="One TSNE.fit_transform on the largest ranked EC selection and available "
                        "top-5 EC and few-shot means; each size reuses those coordinates",
                    distance="euclidean", seed=args.seed, perplexity_requested=args.perplexity,
                    perplexity_effective=effective, max_iter=args.max_iter, class_indices=class_indices,
                    counts={method: sum(row["method"] == method for row in rows)
                            for method in ("synthesizer_ec", "top5_ec_mean", "average")}, points=rows)
    if original:
        original_points = points[[row["method"] == "original_data" for row in rows]]
        ec_points = points[[row["method"] == "synthesizer_ec" for row in rows]]
        distances, _ = cKDTree(original_points).query(ec_points)
        metadata.update(
            original_data_source=str(Path(args.original_data).resolve()),
            projection="One TSNE.fit_transform on the largest EC selection and all original images; "
                       "each view reuses those coordinates.",
            local_region=dict(radius=radius,
                              radius_rule="Median pooled distance to the third non-self nearest point "
                                          "(or the last available neighbor for fewer than four points).",
                              rule="Shade positions where the sum of distances to the nearest synthetic "
                                   "and original points is at most the radius.",
                              synthetic_points_within_radius_by_size={
                                  size: int(np.count_nonzero(distances[:size] <= radius)) for size in sizes}),
            axes=dict(x="Horizontal embedding coordinate z_x (arbitrary units)",
                      y="Vertical embedding coordinate z_y (arbitrary units)"))
        metadata["counts"]["original_data"] = len(original_points)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output_dir": str(output.resolve()), "ec_sizes": sizes,
                      "points": len(rows), "perplexity": effective}))


if __name__ == "__main__":
    main()
