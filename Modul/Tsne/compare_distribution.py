"""Compare a ranked EC with the original class in a frozen DINOv2 feature space."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import torch

from Modul.Tsne.plot_exemplars import (
    EC_SIZES, ORIGINAL_COLOR, SYNTH_COLOR, check_disjoint_images, load_ec_entries,
    select_comparison_inputs,
)

MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
IMAGE_SIZE = 224
RESAMPLES = 500
REFERENCE_FRACTION = .90


def extract_features(paths, device):
    import timm
    from timm.data import create_transform, resolve_model_data_config

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0,
                              img_size=IMAGE_SIZE).to(device).eval()
    config = resolve_model_data_config(model, args={"input_size": (3, IMAGE_SIZE, IMAGE_SIZE)})
    transform = create_transform(**config, is_training=False)
    features = []
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            tensors = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    tensors.append(transform(image.convert("RGB")))
            embedding = model(torch.stack(tensors).to(device))
            features.append(torch.nn.functional.normalize(embedding, dim=1).cpu().numpy())
    return np.concatenate(features), config


def energy_statistic(distances, first, second):
    """Empirical energy difference using ordinary Euclidean distances."""
    cross = distances[np.ix_(first, second)].mean()
    within_first = distances[np.ix_(first, first)].mean()
    within_second = distances[np.ix_(second, second)].mean()
    return max(0., float(2 * cross - within_first - within_second))


def balanced_energy(synthetic, original, sizes, seed):
    """Compare EC--real and real--real against a common real subset at each K."""
    features = np.concatenate((original, synthetic))
    distances = cdist(features, features)
    rng = np.random.default_rng(seed)
    n_original = len(original)
    results = {}
    for k in sizes:
        sample_size = min(k, n_original // 2)
        if sample_size < 2:
            raise ValueError("Comparison needs at least four original and two EC images.")
        ec_real, real_real = [], []
        for _ in range(RESAMPLES):
            reference, other_real = rng.choice(n_original, size=2 * sample_size, replace=False).reshape(2, -1)
            ec = n_original + rng.choice(k, size=sample_size, replace=False)
            ec_real.append(energy_statistic(distances, ec, reference))
            real_real.append(energy_statistic(distances, other_real, reference))
        results[k] = dict(
            sample_size=sample_size,
            ec_real_median=float(np.median(ec_real)),
            real_real_median=float(np.median(real_real)),
            real_real_p95=float(np.quantile(real_real, .95)),
            paired_excess_median=float(np.median(np.subtract(ec_real, real_real))),
        )
    return results


def plot_distribution(synthetic, original, sizes, explained_ratio, ellipse_radii, title, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    all_points = np.concatenate((synthetic, original, [-ellipse_radii, ellipse_radii]))
    lower, upper = all_points.min(axis=0), all_points.max(axis=0)
    padding = (upper - lower).max() * .07
    for k in sizes:
        fig, ax = plt.subplots(figsize=(7.8, 7.4), facecolor="white", layout="constrained")
        ax.add_patch(Ellipse((0, 0), *(2 * ellipse_radii), facecolor="#e9f3fa", edgecolor="#5f95b7",
                             linewidth=1.5, label="90% original reference", zorder=1))
        ax.scatter(*original.T, s=65, color=ORIGINAL_COLOR, alpha=.8, edgecolors="white",
                   linewidths=.65, label="Original images", zorder=3)
        ax.scatter(*synthetic[:k].T, s=115, marker="D", color=SYNTH_COLOR, edgecolors="white",
                   linewidths=1., label="Synthesized EC", zorder=4)
        ax.set_title(f"{title} · Top {k} EC", fontsize=21, pad=12)
        ax.set_xlabel(f"PC1 ({explained_ratio[0]:.1%} of original variance)", fontsize=15)
        ax.set_ylabel(f"PC2 ({explained_ratio[1]:.1%} of original variance)", fontsize=15)
        ax.set_xlim(lower[0] - padding, upper[0] + padding)
        ax.set_ylim(lower[1] - padding, upper[1] + padding)
        ax.set_aspect("equal")
        ax.grid(color="#e3ebf2", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=13, length=0)
        for spine in ax.spines.values():
            spine.set_color("#d0dde8")
        handles, labels = ax.get_legend_handles_labels()
        order = (2, 1, 0)
        ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
                  bbox_to_anchor=(.5, -.12), ncol=3, fontsize=11, frameon=False)
        fig.savefig(output / f"dinov2_pca_top{k}.png", dpi=180)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synth_ec_dir", required=True, help="Single-class ranked EC JSON")
    parser.add_argument("--original_data", required=True, help="Original class images or their parent directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)

    ec = load_ec_entries(args.synth_ec_dir, validate_paths=False)
    selected, reference = select_comparison_inputs(ec, args.original_data)
    key, group = next(iter(selected.items()))
    entries = group["entries"][:max(EC_SIZES)]
    original_entries = reference[key]["entries"]
    if len(entries) < 2 or len(original_entries) < 4:
        raise ValueError("Comparison needs at least four original and two EC images.")
    sizes = [k for k in EC_SIZES if k <= len(entries)] or [len(entries)]
    entries = entries[:sizes[-1]]
    synth_paths = [entry["path"] for entry in entries]
    original_paths = [entry["path"] for entry in original_entries]
    check_disjoint_images(synth_paths, original_paths)
    X, preprocess = extract_features(synth_paths + original_paths, args.device)
    synthetic, original = X[:len(synth_paths)], X[len(synth_paths):]
    pca = PCA(n_components=2, svd_solver="full").fit(original)
    original_xy = pca.transform(original)
    synth_xy = pca.transform(synthetic)
    scale = np.sqrt(pca.explained_variance_)
    if not np.all(scale > 0):
        raise ValueError("Original features need nonzero variance along both PCA axes.")
    original_radius_squared = np.sum((original_xy / scale) ** 2, axis=1)
    coverage_rank = int(np.ceil(REFERENCE_FRACTION * len(original)))
    ellipse_limit = float(np.sort(original_radius_squared)[coverage_rank - 1])
    ellipse_radii = scale * np.sqrt(ellipse_limit)
    in_reference = np.sum((synth_xy / scale) ** 2, axis=1) <= ellipse_limit
    results = balanced_energy(synthetic, original, sizes, args.seed)
    for k, report in results.items():
        report["ec_points_inside_pca_reference"] = int(np.count_nonzero(in_reference[:k]))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plot_distribution(synth_xy, original_xy, sizes, pca.explained_variance_ratio_,
                      ellipse_radii, key.replace("_", " ").title(), output)
    with (output / "coordinates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "source", "rank", "image_path", "pc1", "pc2"])
        for name, points, group_entries in (("synthesizer_ec", synth_xy, entries),
                                           ("original_data", original_xy, original_entries)):
            writer.writerows([name, entry["source"], entry["rank"], entry["path"], *point]
                             for entry, point in zip(group_entries, points))
    metadata = dict(
        class_key=key, class_name=group["class_name"], model=MODEL_NAME, pretrained=True,
        model_input=preprocess, feature="L2-normalized DINOv2 class-token embedding",
        feature_dimension=X.shape[1], synth_ec_source=str(Path(args.synth_ec_dir).resolve()),
        original_data_source=str(Path(args.original_data).resolve()), originals=len(original),
        pca_fit="original images only; same axes and limits across EC sizes",
        pca_explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        pca_reference_fraction=REFERENCE_FRACTION, pca_reference_radii=ellipse_radii.tolist(),
        energy_formula="2 * mean cross Euclidean distance - mean within A - mean within B",
        energy_space="full normalized DINOv2 features before PCA",
        reference="Each draw uses equally sized EC, original A and original B subsets, with A and B disjoint.",
        resamples=RESAMPLES, seed=args.seed, top_k=results,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output_dir": str(output.resolve()), "originals": len(original), "top_k": results}))


if __name__ == "__main__":
    main()
