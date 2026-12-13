"""Load a trained KAN, train only MLP, and compare on shared CLIP/fuzzy signals."""
import argparse
import hashlib
import json
import pickle
import shutil
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from Model.kan_model import (
    KANRanker, PipelineConfig, ImageScorePipeline, collect_samples,
    train_ranker, predict_group, save_checkpoint, load_checkpoint,
    sample_lineage, ensure_disjoint, write_json, canonical_path, image_identity,
    validate_reference_protocol,
)
from train.kan_fusion_ranker import ModalityEncoder, CrossModalAttention, _split_train_val


class FusionBackbone(nn.Module):
    """Same front-end math as the canonical KAN and revised MLP."""
    def __init__(self, in_dim, hidden_dim=64, modality_embed_dim=32,
                 attention_heads=4, dropout=.1):
        super().__init__()
        self.ecf_enc = ModalityEncoder(6, modality_embed_dim, dropout * .5)
        self.ecg_enc = ModalityEncoder(6, modality_embed_dim, dropout * .5)
        self.cf_enc = ModalityEncoder(6, modality_embed_dim, dropout * .5)
        self.cg_enc = ModalityEncoder(6, modality_embed_dim, dropout * .5)
        self.cross = CrossModalAttention(modality_embed_dim, attention_heads,
                                         dropout * .5, in_dim - 24)
        self.fusion = nn.Linear(modality_embed_dim, hidden_dim)

    def forward(self, x, return_embeddings=False):
        encodings = (self.ecf_enc(x[:, :6]), self.ecg_enc(x[:, 6:12]),
                     self.cf_enc(x[:, 12:18]), self.cg_enc(x[:, 18:24]))
        fused = self.cross(*encodings, x[:, 24:])
        h = self.fusion(fused)
        embeddings = dict(zip(("ecf", "ecg", "cf", "cg"), encodings))
        embeddings["fused"] = fused
        return (h, embeddings) if return_embeddings else h


class MLPRanker(nn.Module):
    """Revised MLP: identical optional front-end, Linear/SiLU/Dropout head."""
    def __init__(self, in_dim, hidden_dim=64, dropout=.1,
                 use_feature_encoder=True, modality_embed_dim=32,
                 attention_heads=4, grid_size=None):
        super().__init__()
        self.use_feature_encoder = use_feature_encoder
        if use_feature_encoder:
            self.backbone = FusionBackbone(in_dim, hidden_dim, modality_embed_dim,
                                            attention_heads, dropout)
            head_dim = hidden_dim
        else:
            head_dim = in_dim
        self.net = nn.Sequential(
            nn.Linear(head_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
        )
        self.out = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x, return_embeddings=False):
        embeddings = {}
        if self.use_feature_encoder:
            x, embeddings = self.backbone(x, return_embeddings=True)
        logits = self.out(self.net(x)).squeeze(-1)
        return (logits, embeddings) if return_embeddings else logits


def build_model(model_type="kan", **config):
    if model_type == "kan":
        return KANRanker(**config)
    if model_type == "mlp":
        return MLPRanker(**config)
    raise ValueError(f"Expected kan or mlp, got {model_type!r}")


BUDGET_OPTIONS = {"epochs", "lr", "weight_decay", "patience"}


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}:".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_reference_kan(path, device="cpu", legacy_context=None):
    """Load trusted local legacy or Model KAN weights; never train KAN."""
    path = Path(path).resolve()
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError:
        # The explicitly supplied local legacy checkpoint contains NumPy stats,
        # as in the original ranker loader. Never use this for an untrusted file.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a KAN checkpoint object")
    if checkpoint.get("format_version") == 1:
        if not all(key in checkpoint for key in ("metadata", "pipeline_config", "lineage", "X_mean", "X_std")):
            raise ValueError("Model KAN checkpoint lacks pipeline, lineage or normalization")
        if checkpoint["metadata"].get("model_type") != "kan":
            raise ValueError("--kan_checkpoint must contain a trained KAN, not MLP")
        lineage = checkpoint["lineage"]
        for kind in ("query", "support"):
            if not all(isinstance(lineage.get(f"{kind}_{field}"), list) for field in ("paths", "sha256")):
                raise ValueError("Reference lineage lacks query/support paths or hashes")
            if len(lineage[f"{kind}_paths"]) != len(lineage[f"{kind}_sha256"]):
                raise ValueError("Reference lineage path/hash lengths differ")
        validate_reference_protocol(checkpoint, len(lineage["query_paths"]), checkpoint["metadata"]["model_config"]["in_dim"])
        kind = "model"
    elif "format_version" not in checkpoint:
        if not all(key in checkpoint for key in ("config", "model_state", "X_mean", "X_std")):
            raise ValueError("Legacy KAN needs config, model_state, X_mean and X_std")
        raw_config = dict(checkpoint["config"])
        required = ("in_dim", "hidden_dim", "grid_size", "dropout", "candidate_pool_k")
        if any(key not in raw_config for key in required):
            raise ValueError("Legacy KAN configuration lacks architecture or candidate_pool_k")
        model_config = {key: raw_config[key] for key in ("in_dim", "hidden_dim", "grid_size", "dropout")}
        model_config["use_feature_encoder"] = raw_config.get("use_feature_encoder", True)
        for key in ("modality_embed_dim", "attention_heads"):
            if key in raw_config:
                model_config[key] = raw_config[key]
        mean = torch.as_tensor(checkpoint["X_mean"], device=device)
        std = torch.as_tensor(checkpoint["X_std"], device=device)
        dim = model_config["in_dim"]
        if mean.shape != (1, dim) or std.shape != (1, dim) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError("Legacy normalization must be finite (1,in_dim) with strictly positive std")
        checkpoint = dict(format_version=0, model_state=checkpoint["model_state"], X_mean=mean, X_std=std,
                          metadata=dict(model_type="kan", model_config=model_config,
                                        raw_legacy_config=raw_config, training_provenance_verified=False))
        kind = "legacy"
    else:
        raise ValueError("Unsupported KAN checkpoint format_version")
    model = build_model("kan", **checkpoint["metadata"]["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    marker = dict(source_path=str(path), checkpoint_sha256=image_identity(path),
                  model_state_sha256=state_fingerprint(checkpoint["model_state"]),
                  checkpoint_format=kind, kan_frozen=True, kan_trained_in_this_run=False)
    if legacy_context is not None:
        if kind != "legacy" or legacy_context.get("format_version") != 1:
            raise ValueError("Invalid legacy KAN context")
        if any(legacy_context["reference_kan"].get(key) != marker[key]
               for key in ("checkpoint_sha256", "model_state_sha256")):
            raise ValueError("Legacy context does not match KAN checkpoint bytes/weights")
        if legacy_context.get("kan_training_provenance_verified") is not False:
            raise ValueError("Legacy context must not claim verified historical KAN provenance")
        checkpoint.update(pipeline_config=legacy_context["pipeline_config"],
                          lineage=legacy_context["evaluation_exclusion_lineage"], legacy_context=legacy_context)
    return model, checkpoint, marker


def legacy_pipeline_config(reference, declared):
    """Pipeline is explicitly supplied for legacy weights, never inferred history."""
    for key in ("weights", "ec_json_dir", "embeddings_dir"):
        if not declared.get(key):
            raise ValueError(f"Legacy KAN requires explicit --{key}")
    raw = reference["metadata"]["raw_legacy_config"]
    pool = int(raw["candidate_pool_k"])
    if declared.get("candidate_pool_k") not in (None, pool):
        raise ValueError("candidate_pool_k must match the legacy KAN checkpoint")
    values = {key: value for key, value in declared.items() if value is not None}
    values["candidate_pool_k"] = pool
    if values.get("top_k") is None:
        values["top_k"] = pool
    return PipelineConfig(**values)


def legacy_mlp_protocol(reference, sample_count, *, seed=42, val_ratio=.2):
    """A NEW MLP split with legacy normalization; not KAN training history."""
    raw = reference["metadata"]["raw_legacy_config"]
    if sample_count < 5 or type(seed) is not int or not 0 <= seed < 2**32 or not 0 < val_ratio < 1:
        raise ValueError("Legacy MLP needs >=5 queries, a valid seed and 0 < val_ratio < 1")
    train_indices, val_indices = _split_train_val(sample_count, val_ratio, seed)
    config = dict(epochs=50, val_ratio=val_ratio, lr=1e-3, weight_decay=1e-4,
                  patience=10, lambda_aux=raw.get("lambda_aux", .1),
                  loss_alpha=raw.get("loss_alpha", .15), loss_beta=raw.get("loss_beta", .15),
                  loss_gamma=raw.get("loss_gamma", .25), loss_rank_power=raw.get("loss_rank_power", 1.))
    return dict(X_mean=reference["X_mean"], X_std=reference["X_std"], metadata=dict(
        model_config=reference["metadata"]["model_config"], seed=seed,
        train_indices=train_indices, val_indices=val_indices, training_config=config))


def order_reference_samples(samples, lineage):
    paths, hashes = lineage["query_paths"], lineage["query_sha256"]
    if len(samples) != len(paths) or len(paths) != len(hashes):
        raise ValueError("Training queries must match every reference KAN query exactly")
    paths = [canonical_path(path) for path in paths]
    if len(set(paths)) != len(paths) or len(set(hashes)) != len(hashes):
        raise ValueError("Reference query lineage contains duplicate paths/content")
    indexed, by_hash = {}, {}
    for row in samples:
        path = canonical_path(row["image_path"])
        identity = image_identity(path)
        if path in indexed or identity in by_hash:
            raise ValueError("Provided training queries contain duplicate paths/content")
        indexed[path] = (row, identity)
        by_hash[identity] = (row, path)
    ordered, mapping = [], []
    for path, identity in zip(paths, hashes):
        if path in indexed:
            row, actual_hash = indexed[path]
            if actual_hash != identity:
                raise ValueError(f"Training query content differs from reference: {path}")
        elif identity in by_hash:
            row, _ = by_hash[identity]
        else:
            raise ValueError(f"Missing reference training query/content: {path}")
        ordered.append(row)
        mapping.append(dict(reference_path=path, supplied_path=canonical_path(row["image_path"]), sha256=identity))
    return ordered, mapping


def validate_reference_support(support_paths, lineage):
    recorded = dict(zip((canonical_path(p) for p in lineage["support_paths"]), lineage["support_sha256"]))
    current = {canonical_path(p): image_identity(p) for p in support_paths}
    if len(recorded) != len(lineage["support_paths"]) or current != recorded:
        raise ValueError("Current EC support paths/content differ from the reference KAN checkpoint")


def validate_group_lineage(groups, lineage, query_mapping=None):
    if len(groups) != len(lineage["query_paths"]) or len(groups) != len(lineage["query_sha256"]):
        raise ValueError("Training group count differs from query lineage")
    if query_mapping is not None and len(query_mapping) != len(groups):
        raise ValueError("Query mapping must cover every training query")
    for i, group in enumerate(groups):
        expected_path = canonical_path(lineage["query_paths"][i])
        expected_hash = lineage["query_sha256"][i]
        if query_mapping is not None:
            mapping = query_mapping[i]
            if canonical_path(mapping["reference_path"]) != expected_path or mapping["sha256"] != expected_hash:
                raise ValueError("Query mapping differs from saved reference order/content")
            expected_path = canonical_path(mapping["supplied_path"])
        if canonical_path(group.image_path) != expected_path or image_identity(group.image_path) != expected_hash:
            raise ValueError("Training groups must follow verified reference query order/content")
    sample_lineage([{"image_path": group.image_path} for group in groups], lineage["support_paths"])
    validate_reference_support(lineage["support_paths"], lineage)


def guard_output_paths(reference_path, output_dir):
    source = Path(reference_path).resolve()
    output = Path(output_dir).resolve()
    if source == output or source.is_relative_to(output):
        raise ValueError("Output directory must not contain the reference checkpoint; choose a separate output directory")
    destinations = [output / name for name in ("kan.pth", "mlp.pth", "train_comparison.json", "kan_context.json")]
    for destination in destinations:
        if destination.resolve() == source or (destination.exists() and destination.samefile(source)):
            raise ValueError(f"Output aliases reference KAN input: {destination}")
        if destination.exists():
            raise ValueError(f"Output already exists; use a fresh output directory: {destination}")
    return output


def assert_shared_protocol(checkpoints, kan_checkpoint_path=None):
    kan, mlp = checkpoints["kan"], checkpoints["mlp"]
    if kan["metadata"].get("model_type") != "kan" or mlp["metadata"].get("model_type") != "mlp":
        raise ValueError("Comparison needs one KAN and one MLP checkpoint")
    for key in ("pipeline_config", "lineage"):
        if kan[key] != mlp[key]:
            raise ValueError(f"KAN/MLP {key} differs; use checkpoints from one comparison run")
    if kan["metadata"]["model_config"] != mlp["metadata"]["model_config"]:
        raise ValueError("KAN/MLP model front-end configuration differs")
    marker = mlp["metadata"].get("reference_kan")
    legacy_mode = kan.get("format_version") == 0
    if marker:
        if marker.get("kan_frozen") is not True or marker.get("kan_trained_in_this_run") is not False:
            raise ValueError("Invalid frozen KAN reference marker")
        if state_fingerprint(kan["model_state"]) != marker.get("model_state_sha256"):
            raise ValueError("KAN weights do not match the MLP's frozen reference")
        if kan_checkpoint_path is not None and image_identity(kan_checkpoint_path) != marker.get("checkpoint_sha256"):
            raise ValueError("KAN checkpoint bytes do not match the copied reference")
        if legacy_mode:
            if marker.get("checkpoint_format") != "legacy" or "legacy_context" not in kan:
                raise ValueError("Legacy KAN comparison requires explicit matching context")
            context = kan["legacy_context"]
            if context.get("kan_training_provenance_verified") is not False or context.get("shared_protocol_verified") is not False:
                raise ValueError("Legacy context must not claim known historical KAN training protocol")
            if marker.get("context_sha256") != kan.get("context_file_sha256"):
                raise ValueError("Legacy context bytes do not match the MLP checkpoint")
            for key in ("checkpoint_sha256", "model_state_sha256"):
                if context["reference_kan"].get(key) != marker.get(key):
                    raise ValueError("Legacy KAN context/reference fingerprint mismatch")
        elif marker.get("checkpoint_format") != "model":
            raise ValueError("Reference checkpoint format marker differs")
    elif legacy_mode:
        raise ValueError("Legacy comparison needs a frozen-reference link")
    if not legacy_mode:
        for key in ("train_indices", "val_indices", "seed"):
            if kan["metadata"][key] != mlp["metadata"][key]:
                raise ValueError(f"KAN/MLP training protocol differs: {key}")
        kan_options, mlp_options = kan["metadata"]["training_config"], mlp["metadata"]["training_config"]
        if marker:
            if {k: v for k, v in kan_options.items() if k not in BUDGET_OPTIONS} != {
                    k: v for k, v in mlp_options.items() if k not in BUDGET_OPTIONS}:
                raise ValueError("KAN/MLP loss or immutable training protocol differs")
            differences = {key: dict(reference=kan_options.get(key), mlp=mlp_options.get(key))
                           for key in BUDGET_OPTIONS if kan_options.get(key) != mlp_options.get(key)}
            if marker.get("training_budget_overrides") != differences:
                raise ValueError("MLP training budget overrides are not recorded accurately")
        elif kan_options != mlp_options:
            raise ValueError("KAN/MLP training budgets differ without a frozen reference link")
    for key in ("X_mean", "X_std"):
        if not torch.equal(kan[key], mlp[key]):
            raise ValueError(f"KAN/MLP normalization differs: {key}")


def load_comparison_pair(checkpoint_dir, device="cpu"):
    root = Path(checkpoint_dir)
    context_path = root / "kan_context.json"
    context = json.loads(context_path.read_text(encoding="utf-8")) if context_path.is_file() else None
    kan, reference, _ = load_reference_kan(root / "kan.pth", device, context)
    if reference.get("format_version") == 0 and context is None:
        raise ValueError("Raw legacy KAN requires the comparison run's kan_context.json")
    if context is not None:
        reference["context_file_sha256"] = image_identity(context_path)
    mlp, mlp_checkpoint = load_checkpoint(root / "mlp.pth", device, build_model)
    checkpoints = dict(kan=reference, mlp=mlp_checkpoint)
    assert_shared_protocol(checkpoints, root / "kan.pth")
    return dict(kan=kan, mlp=mlp), checkpoints


def train_comparison(groups, pipeline_config, lineage, output_dir, *, kan_checkpoint,
                     query_mapping=None, device="cpu", **options):
    output_dir = guard_output_paths(kan_checkpoint, output_dir)
    kan, reference, marker = load_reference_kan(kan_checkpoint, device)
    legacy_mode = marker["checkpoint_format"] == "legacy"
    allowed = BUDGET_OPTIONS | ({"seed", "val_ratio"} if legacy_mode else set())
    if set(options).difference(allowed):
        raise ValueError("Only MLP budget overrides are allowed; seed/val_ratio apply only to legacy mode")
    if legacy_mode:
        if pipeline_config.candidate_pool_k != int(reference["metadata"]["raw_legacy_config"]["candidate_pool_k"]):
            raise ValueError("Candidate pool must match the legacy KAN checkpoint")
        protocol = legacy_mlp_protocol(reference, len(groups), seed=options.pop("seed", 42),
                                       val_ratio=options.pop("val_ratio", .2))
    else:
        if asdict(pipeline_config) != reference["pipeline_config"] or lineage != reference["lineage"]:
            raise ValueError("Comparison pipeline/lineage must match the reference KAN checkpoint")
        protocol = reference
    validate_group_lineage(groups, lineage, query_mapping)
    mlp, mean, std, metadata = train_ranker(
        groups, model_type="mlp", model_factory=build_model, device=device,
        reference_protocol=protocol, **options)
    metadata["reference_kan"] = marker
    metadata["query_input_mapping"] = query_mapping or []
    metadata["label_provenance"] = "Labels supplied for MLP training; KAN checkpoint has no per-query labels to verify their historical values"
    if legacy_mode:
        metadata["training_protocol_scope"] = "New MLP split/seed using provided training queries; historical KAN split/seed unknown"
        context = dict(format_version=1, reference_kan=dict(marker),
                       pipeline_config=asdict(pipeline_config), evaluation_exclusion_lineage=lineage,
                       evaluation_exclusions_scope="MLP training queries and configured EC supports only; historical KAN training data unknown",
                       pipeline_provenance="Explicitly user-declared inputs for legacy KAN; not recovered historical pipeline",
                       shared_protocol_verified=False, shared_inputs_verified=True,
                       kan_training_provenance_verified=False)
    else:
        marker["training_budget_overrides"] = {
            key: dict(reference=reference["metadata"]["training_config"].get(key), mlp=metadata["training_config"].get(key))
            for key in BUDGET_OPTIONS if reference["metadata"]["training_config"].get(key) != metadata["training_config"].get(key)}
    if image_identity(kan_checkpoint) != marker["checkpoint_sha256"]:
        raise ValueError("Reference KAN checkpoint changed during MLP training")
    guard_output_paths(kan_checkpoint, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kan_checkpoint, output_dir / "kan.pth")
    if legacy_mode:
        context_path = output_dir / "kan_context.json"
        write_json(context_path, context)
        marker["context_sha256"] = image_identity(context_path)
    save_checkpoint(output_dir / "mlp.pth", mlp, mean, std, metadata, pipeline_config, lineage)
    _, checkpoints = load_comparison_pair(output_dir, device)
    report = dict(kan_implementation="Model.kan_model.KANRanker (loaded, frozen, never trained)",
                  mlp_implementation="Revised MLP head with canonical modality/attention front-end math",
                  reference_kan=marker, pipeline_config=asdict(pipeline_config),
                  shared_protocol_verified=not legacy_mode, shared_inputs_verified=True,
                  kan_training_provenance_verified=not legacy_mode, results={
                      "kan": dict(checkpoint=str((output_dir / "kan.pth").resolve()),
                                  parameters=sum(p.numel() for p in kan.parameters()), metadata=reference["metadata"], trained=False),
                      "mlp": dict(checkpoint=str((output_dir / "mlp.pth").resolve()),
                                  parameters=sum(p.numel() for p in mlp.parameters()), metadata=metadata, trained=True)})
    write_json(output_dir / "train_comparison.json", report)
    return report


def evaluate_groups(models, checkpoints, groups, signals, *, device="cpu", top_k_out=5):
    assert_shared_protocol(checkpoints)
    legacy_mode = checkpoints["kan"].get("format_version") == 0
    report = dict(shared_protocol_verified=not legacy_mode, shared_inputs_verified=True,
                  kan_training_provenance_verified=not legacy_mode, results={})
    for name, model in models.items():
        checkpoint = checkpoints[name]
        mean = checkpoint["X_mean"].cpu().numpy()
        std = checkpoint["X_std"].cpu().numpy()
        outputs, correct, total, misses = [], 0, 0, 0
        for group, signal in zip(groups, signals):
            row = predict_group(model, group, mean, std, device=device, top_k_out=top_k_out)
            row["signals"] = signal
            if group.true_key:
                row.update(true_class=group.true_class_raw,
                           target_in_candidates=group.y_idx >= 0,
                           is_correct=row["pred_key"] == group.true_key)
                total += 1
                correct += int(row["is_correct"])
                misses += int(group.y_idx < 0)
            outputs.append(row)
        report["results"][name] = dict(total_images=len(outputs), labeled_images=total,
                                       correct=correct, accuracy=100 * correct / total if total else None,
                                       candidate_misses=misses,
                                       parameters=sum(p.numel() for p in model.parameters()), results=outputs)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--train_dir")
    source.add_argument("--train_manifest")
    train.add_argument("--kan_checkpoint", required=True, help="Existing trained legacy or Model KAN checkpoint; KAN is never trained")
    for name in ("epochs", "patience", "seed"):
        train.add_argument(f"--{name}", type=int, default=None)
    for name in ("lr", "weight_decay", "val_ratio"):
        train.add_argument(f"--{name}", type=float, default=None)
    for name, kind in PipelineConfig.__annotations__.items():
        train.add_argument(f"--{name}", type=kind, default=None,
                           help="Declared pipeline input for legacy KAN; Model-format values must match saved config")
    train.add_argument("--output_dir", required=True)
    train.add_argument("--skip_missing_train_targets", action="store_true",
                       help="For legacy KAN, train MLP only on queries whose label is already in the fixed candidate pool")
    test = commands.add_parser("test")
    source = test.add_mutually_exclusive_group(required=True)
    source.add_argument("--test_image")
    source.add_argument("--test_dir")
    source.add_argument("--test_manifest")
    test.add_argument("--checkpoint_dir", required=True, help="Directory containing kan.pth and mlp.pth")
    test.add_argument("--labeled", action="store_true")
    test.add_argument("--top_k_out", type=int, default=5)
    test.add_argument("--output_json", default="output_json/kan_vs_mlp_test.json")
    for command in (train, test):
        command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        command.add_argument("--cpu_threads", type=int, default=2)
    test.add_argument("--class_limit", type=int, default=0)
    test.add_argument("--images_per_class", type=int, default=0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cpu_threads <= 0:
        raise ValueError("cpu_threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(args.cpu_threads)
    if args.command == "train":
        guard_output_paths(args.kan_checkpoint, args.output_dir)
        _, reference, marker = load_reference_kan(args.kan_checkpoint, args.device)
        samples = collect_samples(directory=args.train_dir, manifest=args.train_manifest, labeled=True)
        declared = {key: getattr(args, key) for key in PipelineConfig.__dataclass_fields__}
        options = {key: getattr(args, key) for key in BUDGET_OPTIONS if getattr(args, key) is not None}
        legacy_mode = marker["checkpoint_format"] == "legacy"
        if legacy_mode:
            config = legacy_pipeline_config(reference, declared)
            query_mapping = None
            for key in ("seed", "val_ratio"):
                if getattr(args, key) is not None:
                    options[key] = getattr(args, key)
        else:
            proposed = dict(reference["pipeline_config"], **{k: v for k, v in declared.items() if v is not None})
            if asdict(PipelineConfig(**proposed)) != reference["pipeline_config"]:
                raise ValueError("Model-format pipeline settings must match the reference KAN")
            for key in ("seed", "val_ratio"):
                expected = reference["metadata"].get(key, reference["metadata"]["training_config"].get(key))
                if getattr(args, key) not in (None, expected):
                    raise ValueError(f"Cannot change Model-format reference {key}")
            samples, query_mapping = order_reference_samples(samples, reference["lineage"])
            config = PipelineConfig(**reference["pipeline_config"])
        pipeline = ImageScorePipeline(config, args.device)
        current_lineage = sample_lineage(samples, pipeline.support_paths)
        if legacy_mode:
            lineage = current_lineage
        else:
            validate_reference_support(pipeline.support_paths, reference["lineage"])
            lineage = reference["lineage"]
        if args.skip_missing_train_targets and not legacy_mode:
            raise ValueError("Filtering training queries is supported only for legacy KAN checkpoints")
        groups, _ = pipeline.groups(samples, require_targets=not args.skip_missing_train_targets)
        selected_count = len(groups)
        if args.skip_missing_train_targets:
            retained = [(sample, group) for sample, group in zip(samples, groups) if group.y_idx >= 0]
            groups = [group for _, group in retained]
            lineage = sample_lineage([sample for sample, _ in retained], pipeline.support_paths)
            print(f"Fixed KAN candidate pool contains the target for {len(groups)}/{selected_count} training queries.")
        report = train_comparison(groups, config, lineage, args.output_dir,
                                  kan_checkpoint=args.kan_checkpoint, query_mapping=query_mapping,
                                  device=args.device, **options)
        if args.skip_missing_train_targets:
            report["training_candidate_coverage"] = dict(
                supplied_queries=selected_count, retained_queries=len(groups), excluded_queries=selected_count-len(groups))
            write_json(Path(args.output_dir) / "train_comparison.json", report)
        print({name: {"parameters": result["parameters"], "best_val_acc": result["metadata"].get("best_val_acc")}
               for name, result in report["results"].items()})
    else:
        if args.top_k_out <= 0:
            raise ValueError("top_k_out must be positive")
        destination = Path(args.output_json).resolve()
        for filename in ("kan.pth", "mlp.pth", "kan_context.json"):
            source_path = Path(args.checkpoint_dir) / filename
            if source_path.exists() and (destination == source_path.resolve() or
                    destination.exists() and destination.samefile(source_path)):
                raise ValueError("Prediction output must not overwrite or alias comparison checkpoint/context inputs")
        samples = collect_samples(directory=args.test_dir, manifest=args.test_manifest, image=args.test_image,
                                  labeled=args.labeled, class_limit=args.class_limit,
                                  images_per_class=args.images_per_class)
        models, checkpoints = load_comparison_pair(args.checkpoint_dir, args.device)
        for checkpoint in checkpoints.values():
            ensure_disjoint(samples, checkpoint["lineage"])
        pipeline = ImageScorePipeline(PipelineConfig(**checkpoints["kan"]["pipeline_config"]), args.device)
        validate_reference_support(pipeline.support_paths, checkpoints["mlp"]["lineage"])
        ensure_disjoint(samples, checkpoints["mlp"]["lineage"], pipeline.support_paths)
        groups, signals = pipeline.groups(samples)
        report = evaluate_groups(models, checkpoints, groups, signals,
                                  device=args.device, top_k_out=args.top_k_out)
        write_json(args.output_json, report)
        print({name: {key: value for key, value in result.items() if key != "results"}
               for name, result in report["results"].items()})


if __name__ == "__main__":
    main()
