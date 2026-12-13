"""Classify plant photos with the local BioCLIP checkpoint."""

import argparse
import json
import re
from itertools import accumulate
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CLASS_ID_PATTERN = re.compile(r"[0-9]{5}")
CLASS_FOLDER_PATTERN = re.compile(r"([0-9]{4,5})(?:[\s:._-].*)?")
UPPER_TAXONOMIC_RANKS = ("kingdom", "phylum", "class", "order", "family")


def class_id_from_folder(folder_name):
    match = CLASS_FOLDER_PATTERN.fullmatch(folder_name)
    return match[1].zfill(5) if match else None


def read_split_classes(directory):
    classes = {}
    for path in sorted(directory.glob("*.json")):
        with path.open(encoding="utf-8") as stream:
            entry = json.load(stream)
        if not isinstance(entry, dict) or entry.get("class_id") != path.stem:
            raise ValueError(f"Expected class_id to match the filename in {path}")
        class_record = {
            "scientific_name": entry.get("scientific_name", entry.get("class_name")),
            "family": entry.get("family"),
            "prompts": [entry.get("clip_prompt")],
        }
        if "taxonomy" in entry:
            class_record["taxonomy"] = entry["taxonomy"]
            class_record["bioclip_name"] = entry.get("clip_prompt")
        classes[path.stem] = class_record
    return classes


def read_classes(path):
    if path.is_dir():
        classes = read_split_classes(path)
        name_field = "scientific_name"
    else:
        with path.open(encoding="utf-8") as stream:
            classes = json.load(stream)
        name_field = "english_name"
    if not isinstance(classes, dict) or not classes:
        raise ValueError(f"Expected a nonempty class-ID mapping in {path}")
    for class_id, entry in classes.items():
        if not CLASS_ID_PATTERN.fullmatch(class_id):
            raise ValueError(f"Invalid five-digit class ID: {class_id!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"Expected an object for class {class_id}")
        name = entry.get(name_field)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing {name_field} for class {class_id}")
        if "bioclip_name" in entry:
            taxonomic_name = entry["bioclip_name"]
            if not isinstance(taxonomic_name, str) or not taxonomic_name.strip():
                raise ValueError(f"Missing BioCLIP taxonomy label for class {class_id}")
        prompts = entry.get("prompts")
        if not isinstance(prompts, list) or not prompts or any(
            not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
        ):
            raise ValueError(f"Expected a nonempty list of prompts for class {class_id}")
    return classes


def text_prompts(entry, templates):
    if "bioclip_name" in entry:
        return [template(entry["bioclip_name"]) for template in templates]
    return entry["prompts"]


def exemplar_taxonomy_prompt(entry):
    taxonomy = entry["taxonomy"]
    ranks = [taxonomy[rank] for rank in UPPER_TAXONOMIC_RANKS]
    name = taxonomy["family"]
    if genus := taxonomy.get("genus"):
        name = genus
        ranks.append(name)
    if species := taxonomy.get("species"):
        separator = " × " if "×" in entry["scientific_name"] else " "
        name = f"{genus}{separator}{species}"
        ranks.append(name)
    return " ".join(ranks) + f" ({name.lower()})"


def find_images(path):
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path], path.parent
    if path.is_dir():
        images = sorted(
            image for image in path.rglob("*")
            if image.suffix.lower() in IMAGE_SUFFIXES and image.is_file()
        )
        if images:
            return images, path
    raise ValueError(f"No supported images found at {path}")


def infer_expected_id(image, image_root, classes):
    for parent in image.parents:
        class_id = class_id_from_folder(parent.name)
        if class_id in classes:
            return class_id
        if parent == image_root:
            break
    return None


def load_bioclip(model_dir, device_name):
    import open_clip
    import torch

    for filename in ("open_clip_config.json", "open_clip_pytorch_model.bin"):
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(f"Missing BioCLIP file: {model_dir / filename}")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )
    model_id = f"local-dir:{model_dir}"
    model, _, preprocess = open_clip.create_model_and_transforms(model_id, device=device)
    tokenizer = open_clip.get_tokenizer(model_id)
    model.eval()
    return model, preprocess, tokenizer, device


def encode_class_text(classes, model, tokenizer, device, batch_size):
    import open_clip
    import torch
    from torch.nn.functional import normalize

    class_ids = sorted(classes)
    class_prompts = [
        text_prompts(classes[class_id], open_clip.OPENAI_IMAGENET_TEMPLATES)
        for class_id in class_ids
    ]
    prompt_offsets = [0, *accumulate(len(prompts) for prompts in class_prompts)]
    prompts = [prompt for group in class_prompts for prompt in group]
    with torch.inference_mode():
        encoded_prompts = torch.cat([
            normalize(model.encode_text(tokenizer(prompts[start:start + batch_size]).to(device)))
            for start in range(0, len(prompts), batch_size)
        ])
        text_features = normalize(torch.stack([
            encoded_prompts[start:end].mean(dim=0)
            for start, end in zip(prompt_offsets, prompt_offsets[1:])
        ]))
    return class_ids, text_features


def encode_image_batch(images, model, preprocess, device):
    import torch
    from PIL import Image, ImageOps
    from torch.nn.functional import normalize

    pixels = []
    for image in images:
        try:
            with Image.open(image) as photo:
                pixels.append(preprocess(ImageOps.exif_transpose(photo).convert("RGB")))
        except OSError as error:
            raise ValueError(f"Could not decode image {image}: {error}") from error
    with torch.inference_mode():
        return normalize(model.encode_image(torch.stack(pixels).to(device)))


def classify(classes, images, image_root, model_dir, device_name, batch_size, top_k):
    import torch

    model, preprocess, tokenizer, device = load_bioclip(model_dir, device_name)
    class_ids, text_features = encode_class_text(classes, model, tokenizer, device, batch_size)
    top_k = min(top_k, len(class_ids))
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            image_features = encode_image_batch(batch, model, preprocess, device)
            scores, indices = (image_features @ text_features.T).topk(top_k, dim=1)
            for image, image_scores, image_indices in zip(batch, scores.tolist(), indices.tolist()):
                ranked = []
                for score, index in zip(image_scores, image_indices):
                    class_id = class_ids[index]
                    candidate = {
                        "class_id": class_id,
                        "scientific_name": classes[class_id].get("scientific_name"),
                        "family": classes[class_id].get("family"),
                        "cosine_similarity": score,
                    }
                    if "english_name" in classes[class_id]:
                        candidate["english_name"] = classes[class_id]["english_name"]
                    if "bioclip_name" in classes[class_id]:
                        candidate["bioclip_name"] = classes[class_id]["bioclip_name"]
                    ranked.append(candidate)
                predictions.append({
                    "image": image.relative_to(image_root).as_posix(),
                    "expected_id": infer_expected_id(image, image_root, classes),
                    "predicted_id": ranked[0]["class_id"],
                    "top_k": ranked,
                })

    labeled = [row for row in predictions if row["expected_id"] is not None]
    top_1_correct = sum(row["predicted_id"] == row["expected_id"] for row in labeled)
    top_k_correct = sum(
        any(candidate["class_id"] == row["expected_id"] for candidate in row["top_k"])
        for row in labeled
    )
    summary = {
        "image_count": len(predictions),
        "class_count": len(class_ids),
        "labeled_image_count": len(labeled),
        "top_k": top_k,
        "top_1_accuracy": top_1_correct / len(labeled) if labeled else None,
        "top_k_accuracy": top_k_correct / len(labeled) if labeled else None,
    }
    return {"summary": summary, "predictions": predictions}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Image file or directory, including a mounted Drive path")
    parser.add_argument(
        "--classes", type=Path, default=PROJECT_ROOT / "LLM-description" / "plants.json",
        help="Aggregate JSON or directory of per-class JSON files",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=PROJECT_ROOT / "weights" / "bioclip",
        help="Directory containing the BioCLIP OpenCLIP config and checkpoint",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--top-k", type=positive_int, default=5)
    parser.add_argument("--output", type=Path, help="Write predictions to a JSON file")
    args = parser.parse_args()

    try:
        classes = read_classes(args.classes)
        images, image_root = find_images(args.images.resolve())
        result = classify(
            classes, images, image_root, args.model_dir.resolve(),
            args.device, args.batch_size, args.top_k,
        )
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            print(json.dumps(result["summary"], indent=2))
        else:
            print(json.dumps(result, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
