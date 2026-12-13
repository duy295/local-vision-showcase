"""Export the BioCLIP text vectors used by the VietForest fuzzy loss."""

import argparse
import hashlib
import json
from pathlib import Path

from src.bioclip_plants import PROJECT_ROOT, encode_class_text, load_bioclip, positive_int, read_classes


CHECKPOINT = "open_clip_pytorch_model.bin"
CONFIG = "open_clip_config.json"
MODEL_REVISION = "ce901ab3c6a913f9e9ef94ce6d27761069f4f01c"
MODEL_SHA256 = "e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4"
DEFAULT_EMBEDDINGS = PROJECT_ROOT / "artifacts" / "vietforest" / "clip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=Path, default=PROJECT_ROOT / "LLM-description" / "plants_by_class")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "weights" / "bioclip")
    parser.add_argument("--output", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--download", action="store_true", help="Fetch any missing official checkpoint files.")
    args = parser.parse_args()

    classes = read_classes(args.classes)
    labels = {class_id: entry["bioclip_name"] for class_id, entry in sorted(classes.items())}
    if args.download:
        from huggingface_hub import hf_hub_download

        for filename in (CONFIG, CHECKPOINT):
            if not (args.model_dir / filename).is_file():
                hf_hub_download("imageomics/bioclip", filename, revision=MODEL_REVISION, local_dir=args.model_dir)
    with (args.model_dir / CHECKPOINT).open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        parser.error("The BioCLIP checkpoint does not match the official SHA-256.")

    model, _, tokenizer, device = load_bioclip(args.model_dir.resolve(), args.device)
    class_ids, vectors = encode_class_text(classes, model, tokenizer, device, args.batch_size)
    if vectors.shape != (len(class_ids), 512) or not vectors.isfinite().all():
        raise ValueError("Unexpected BioCLIP text features.")
    directory = args.output / "VietForest"
    directory.mkdir(parents=True, exist_ok=True)
    for class_id, vector in zip(class_ids, vectors.cpu().tolist()):
        (directory / f"{class_id}_final.json").write_text(json.dumps(vector) + "\n", encoding="utf-8")
    metadata = {
        "model": "imageomics/bioclip",
        "checkpoint_sha256": digest,
        "templates": "OPENAI_IMAGENET_TEMPLATES",
        "dimensions": 512,
        "labels": labels,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(class_ids)} normalized text vectors to {directory}")


if __name__ == "__main__":
    main()
