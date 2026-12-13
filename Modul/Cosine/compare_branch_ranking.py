"""Compare Fuzzy and Cosine rankings of held-out CUB query triplets."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
import torch
from torch.nn.functional import cosine_similarity
from torchvision import transforms
from torchvision.datasets.folder import IMG_EXTENSIONS

from backbone.calculate_score import cosine_triplet
from Model.FuzzyModel import FuzzyModel


BRANCHES = ("final", "global", "patch")
GROUPS = ("agreement", "disagreement", "tie")
TIE_TOLERANCE = 1e-7


@dataclass(frozen=True)
class Triplet:
    query: Path
    positive: Path
    negative: Path
    positive_class: str
    negative_class: str


def list_images(folder):
    return sorted(path.resolve() for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS)


def sample_triplets(train_dir, test_dir, class_limit, queries_per_class, triplets_per_query, seed):
    train_dir, test_dir = Path(train_dir).resolve(), Path(test_dir).resolve()
    if train_dir == test_dir or not train_dir.is_dir() or not test_dir.is_dir():
        raise ValueError("Provide separate existing train and test directories.")
    classes = sorted(folder.name for folder in train_dir.iterdir() if folder.is_dir())[:class_limit]
    if len(classes) < class_limit:
        raise ValueError(f"Requested {class_limit} base classes, found {len(classes)} in {train_dir}.")
    train_images = {name: list_images(train_dir / name) for name in classes}
    test_images = {name: list_images(test_dir / name) for name in classes}
    missing = [name for name in classes if not train_images[name] or not test_images[name]]
    if missing:
        raise ValueError(f"Missing train or test images for base classes: {', '.join(missing)}")
    overlapping = set(path for paths in train_images.values() for path in paths).intersection(
        path for paths in test_images.values() for path in paths)
    if overlapping:
        raise ValueError(f"Train and test share an image path: {min(overlapping)}")

    rng = random.Random(seed)
    result = []
    for label in classes:
        positives = train_images[label]
        negatives = [(path, other) for other in classes if other != label for path in train_images[other]]
        combinations = len(positives) * len(negatives)
        queries = rng.sample(test_images[label], min(queries_per_class, len(test_images[label])))
        for query in queries:
            for index in rng.sample(range(combinations), min(triplets_per_query, combinations)):
                positive_index, negative_index = divmod(index, len(negatives))
                negative, negative_label = negatives[negative_index]
                result.append(Triplet(query, positives[positive_index], negative, label, negative_label))
    return result, classes


@torch.inference_mode()
def extract_features(triplets, model, batch_size):
    paths = dict.fromkeys(path for triplet in triplets for path in
                          (triplet.query, triplet.positive, triplet.negative))
    paths = list(paths)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    features = {}
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        images = []
        for path in batch:
            with Image.open(path) as image:
                images.append(preprocess(image.convert("RGB")))
        branches = tuple(branch.cpu() for branch in model.extract(torch.stack(images)))
        features.update(zip(batch, zip(*branches)))
    return features


def branch_group(deltas):
    positive = sum(delta > TIE_TOLERANCE for delta in deltas)
    negative = sum(delta < -TIE_TOLERANCE for delta in deltas)
    if positive and negative:
        return "disagreement"
    if positive == len(BRANCHES) or negative == len(BRANCHES):
        return "agreement"
    return "tie"


@torch.inference_mode()
def score_triplets(triplets, features, model):
    rows = []
    for start in range(0, len(triplets), 256):
        batch = triplets[start:start + 256]
        query, positive, negative = (
            tuple(torch.stack(branch).to(model.device)
                  for branch in zip(*(features[getattr(triplet, role)] for triplet in batch)))
            for role in ("query", "positive", "negative")
        )
        positive_branches, negative_branches = (
            torch.stack([(cosine_similarity(q, s, dim=1) + 1) / 2 for q, s in zip(query, support)], dim=1)
            for support in (positive, negative)
        )
        scores = torch.cat((positive_branches, negative_branches, torch.stack((
            cosine_triplet(query, positive), cosine_triplet(query, negative),
            model.score_features(query, positive), model.score_features(query, negative),
        ), dim=1)), dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError("The scorer produced non-finite triplet scores.")
        for triplet, values in zip(batch, scores.cpu().tolist()):
            p_branches, n_branches = values[:3], values[3:6]
            cosine_positive, cosine_negative, fuzzy_positive, fuzzy_negative = values[6:]
            row = dict(query_path=str(triplet.query), positive_path=str(triplet.positive),
                       negative_path=str(triplet.negative), positive_class=triplet.positive_class,
                       negative_class=triplet.negative_class,
                       group=branch_group([p - n for p, n in zip(p_branches, n_branches)]))
            for branch, p_score, n_score in zip(BRANCHES, p_branches, n_branches):
                row.update({f"{branch}_positive": p_score, f"{branch}_negative": n_score})
            row.update(cosine_positive=cosine_positive, cosine_negative=cosine_negative,
                       fuzzy_positive=fuzzy_positive, fuzzy_negative=fuzzy_negative,
                       cosine_correct=cosine_positive - cosine_negative > TIE_TOLERANCE,
                       fuzzy_correct=fuzzy_positive - fuzzy_negative > TIE_TOLERANCE)
            rows.append(row)
    return rows


def summarize(rows):
    summary = {}
    for group in ("overall", *GROUPS):
        selected = rows if group == "overall" else [row for row in rows if row["group"] == group]
        count = len(selected)
        stats = dict(count=count, queries=len({row["query_path"] for row in selected}))
        for scorer in ("cosine", "fuzzy"):
            correct = sum(row[f"{scorer}_correct"] for row in selected)
            stats[f"{scorer}_correct"] = correct
            stats[f"{scorer}_accuracy"] = correct / count if count else None
        summary[group] = stats
    return summary


def preference(row, scorer):
    difference = row[f"{scorer}_positive"] - row[f"{scorer}_negative"]
    if difference > TIE_TOLERANCE:
        return "same class"
    if difference < -TIE_TOLERANCE:
        return "different class"
    return "tie"


def choose_case(rows):
    disagreement = [row for row in rows if row["group"] == "disagreement"]
    return next((row for row in disagreement if preference(row, "cosine") != preference(row, "fuzzy")),
                disagreement[0] if disagreement else None)


def plot_ranking(groups, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"overall": "Overall", "agreement": "Branches agree",
              "disagreement": "Branches disagree", "tie": "Branch tie"}
    included = [group for group, stats in groups.items() if stats["count"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    for scorer, offset, color in (("cosine", -.19, "#6b7f93"), ("fuzzy", .19, "#1778b5")):
        heights = [groups[group][f"{scorer}_accuracy"] * 100 for group in included]
        bars = ax.bar([idx + offset for idx in range(len(included))], heights,
                      width=.36, label=scorer.capitalize(), color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    ax.set(xticks=range(len(included)),
           xticklabels=[f"{labels[group]}\n(n={groups[group]['count']})" for group in included],
           ylabel="Same-class image ranked first (%)", ylim=(0, 112))
    ax.set_title("Fuzzy vs. Cosine on the same test triplets", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_case(row, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.6, 5.5), layout="constrained")
    if row is None:
        fig.text(.5, .5, "No branch-disagreement triplet in this sample", ha="center", va="center")
    else:
        layout = fig.add_gridspec(2, 3, height_ratios=[3, 2])
        for index, (role, title, label) in enumerate((
            ("query", "Query", row["positive_class"]),
            ("positive", "Same class", row["positive_class"]),
            ("negative", "Different class", row["negative_class"]),
        )):
            axis = fig.add_subplot(layout[0, index])
            with Image.open(row[f"{role}_path"]) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"{title}\n{label.split('.', 1)[-1].replace('_', ' ')}")
            axis.axis("off")
        axis = fig.add_subplot(layout[1, :])
        axis.axis("off")
        body, colors = [], []
        for name in (*BRANCHES, "cosine", "fuzzy"):
            positive, negative = row[f"{name}_positive"], row[f"{name}_negative"]
            chosen = preference(row, name)
            body.append([name.capitalize(), f"{positive:.6f}", f"{negative:.6f}", chosen])
            colors.append(["white", "#dbeafe" if chosen == "same class" else "white",
                           "#dbeafe" if chosen == "different class" else "white", "white"])
        table = axis.table(cellText=body, cellColours=colors, cellLoc="center",
                           colLabels=["Score", "Same class", "Different class", "Ranks first"],
                           colColours=["#edf2f7"] * 4, bbox=[.015, .02, .97, .96])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        fig.suptitle("A test triplet where the cosine branches disagree")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--base_class_limit", type=int, default=100)
    parser.add_argument("--queries_per_class", type=int, default=10)
    parser.add_argument("--triplets_per_query", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    if args.base_class_limit < 2 or min(args.queries_per_class, args.triplets_per_query, args.batch_size) < 1:
        parser.error("Use at least two base classes and positive query, triplet and batch counts.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    triplets, classes = sample_triplets(args.train_dir, args.test_dir, args.base_class_limit,
                                        args.queries_per_class, args.triplets_per_query, args.seed)
    model = FuzzyModel.load(args.weights, device=args.device, profile="ec_generate")
    features = extract_features(triplets, model, args.batch_size)
    rows = score_triplets(triplets, features, model)
    groups = summarize(rows)
    case = choose_case(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "triplets.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        groups=groups, case=case, base_classes=classes, seed=args.seed, image_count=len(features),
        train_dir=str(args.train_dir.resolve()), test_dir=str(args.test_dir.resolve()),
        weights=str(args.weights.resolve()), fuzzy_profile="ec_generate",
        queries_per_class=args.queries_per_class, triplets_per_query=args.triplets_per_query,
        sampling="Seeded test queries and distinct train positive/negative combinations per query, sampled without using scores.",
        protocol="Cosine averages three shifted cosine branch scores. Fuzzy uses the same features with the EC generation scorer.",
        tie_tolerance=TIE_TOLERANCE,
        group_rule="Disagreement: at least one branch prefers each candidate. Agreement: all three strictly prefer the same candidate. Other cases are branch ties.",
        accuracy_rule="Same-class score must exceed different-class score by more than tie_tolerance. Scorer ties count as incorrect.",
        case_rule="First disagreement with different scorer preferences, otherwise first disagreement. If none exist, case is null.",
    )
    (args.output_dir / "ranking_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_ranking(groups, args.output_dir / "branch_ranking.png")
    plot_case(case, args.output_dir / "branch_case.png")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
