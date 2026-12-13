"""Sequential real-data smoke validation; this is not a benchmark runner."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_logged(output, name, arguments, env=None):
    """Record a real subprocess invocation, also usable for staged validation."""
    command = [sys.executable, "-X", "utf8", *map(str, arguments)]
    start = time.monotonic()
    with (output / "logs" / f"{name}.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    row = dict(name=name, command=command, exit_code=result.returncode,
               seconds=round(time.monotonic() - start, 2), log=str(output / "logs" / f"{name}.log"))
    commands = read(output / "commands.json") if (output / "commands.json").is_file() else []
    commands.append(row)
    write(output / "commands.json", commands)
    print(json.dumps(row), flush=True)
    if result.returncode:
        raise RuntimeError(f"{name} failed: see {row['log']}")
    return row


def prepare(data, output):
    fixture = output / "fixtures"
    folders = sorted(p for p in (data / "train").iterdir() if p.is_dir())[:4]
    assert len(folders) == 4
    train, test, novel, novel_test = [], [], [], []
    for i, folder in enumerate(folders):
        images = sorted(folder.glob("*.jpg"))
        queries = sorted((data / "test" / folder.name).glob("*.jpg"))
        assert len(images) >= 6 and len(queries) >= 2
        if i < 2:
            for subset, count in (("kan_ec", 1), ("base_ec", 3)):
                ec = dict(class_name=folder.name, class_idx=i + 1, Ec=[
                    dict(path=str(p.resolve()), rank=k + 1, source="base_training")
                    for k, p in enumerate(images[:count])])
                write(fixture / subset / f"{folder.name}_Ec.json", ec)
            train.extend(dict(image_path=str(p.resolve()), true_class=folder.name) for p in images[1:6])
            test.extend(dict(image_path=str(p.resolve()), true_class=folder.name) for p in queries[:2])
        else:
            novel.extend(dict(image_path=str(p.resolve()), true_class=folder.name) for p in images[:2])
            novel_test.extend(dict(image_path=str(p.resolve()), true_class=folder.name) for p in queries[:2])
    for name, rows in (("train", train), ("test", test), ("novel", novel), ("novel_test", novel_test)):
        write(fixture / f"{name}.json", rows)
    write(fixture / "test_unlabeled.json", [dict(image_path=p["image_path"]) for p in test])
    return fixture


def fuzzy_stage(output, device):
    import torch
    from train.Ec_synthesizer import ECSynthesizer
    torch.set_num_threads(2)
    fixture = output / "fixtures"
    classes = [p.stem[:-3] for p in sorted((fixture / "base_ec").glob("*_Ec.json"))]
    model = ECSynthesizer(str(fixture / "base_ec"), classes, device=device,
        no_clip=True, ec_weights_dir=str(ROOT / "weights"), n_segments=1,
        n_repr_per_seg=3, top_n_classes=2, top_k_per_img=2,
        consensus_threshold=1, max_exemplars=2, top_exemplars_per_seg=2)
    grouped = {}
    for row in read(fixture / "novel.json"):
        grouped.setdefault(row["true_class"], []).append(row["image_path"])
    counts = {}
    for name, paths in grouped.items():
        payload = model.synthesize(name, int(name.split(".")[0]), paths, 4, str(output / "fuzzy_ec"))
        assert payload["num_fewshot"] == 2 and payload["num_synthesized"] > 0
        assert all(Path(e["path"]).is_file() for e in payload["Ec"])
        counts[name] = dict(fewshot=payload["num_fewshot"], synthesized=payload["num_synthesized"])
    write(output / "fuzzy_synthesis_counts.json", counts)
    print(json.dumps(counts))


def preservation(baseline):
    baseline = Path(baseline)
    def baseline_bytes(name):
        if baseline.is_file():
            with zipfile.ZipFile(baseline) as archive:
                return archive.read(name)
        return (baseline / name).read_bytes()
    hashes = json.loads(baseline_bytes("backbone_hashes.json").decode("utf-8-sig"))
    for row in hashes:
        assert hashlib.sha256(Path(row["Path"]).read_bytes()).hexdigest().upper() == row["Hash"]
    originals = ["train/clip_topk_from_json_fixed.py", "train/kan_fusion_ranker.py"]
    for name in originals:
        assert (ROOT / name).read_bytes() == baseline_bytes(name)
    return dict(backbone_files=len(hashes), original_scripts=originals)


def validate_outputs(output):
    import numpy as np
    import torch
    from Model.kan_model import build_group_sample, ensure_disjoint, load_checkpoint, predict_group
    from Modul.KAN_vs_MLP.compare import assert_shared_protocol, build_model
    checkpoint = output / "kan" / "kan.pth"
    model, state = load_checkpoint(checkpoint)
    labeled, unlabeled = read(output / "kan/test.json"), read(output / "kan/unlabeled.json")
    assert labeled["total_images"] == unlabeled["total_images"] == 4
    assert unlabeled["labeled_images"] == 0 and unlabeled["accuracy"] is None
    for a, b in zip(labeled["results"], unlabeled["results"]):
        assert a["candidate_keys"] == b["candidate_keys"]
        np.testing.assert_allclose(a["probabilities"], b["probabilities"], rtol=1e-6, atol=1e-7)
        assert abs(sum(a["probabilities"]) - 1) < 1e-6
        group = build_group_sample(a["signals"], state["pipeline_config"]["candidate_pool_k"])
        repeat = predict_group(model, group, state["X_mean"], state["X_std"])
        np.testing.assert_allclose(a["probabilities"], repeat["probabilities"], rtol=1e-5, atol=1e-6)
    try:
        ensure_disjoint([{"image_path": state["lineage"]["query_paths"][0]}], state["lineage"])
    except ValueError:
        pass
    else:
        raise AssertionError("Training query accepted for evaluation")
    states = {name: load_checkpoint(output / "comparison" / f"{name}.pth", model_factory=build_model)[1]
              for name in ("kan", "mlp")}
    assert_shared_protocol(states)
    reference_hash = read(output / "kan/reuse_reference.json")["sha256"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == reference_hash
    assert hashlib.sha256((output / "comparison/kan.pth").read_bytes()).hexdigest() == reference_hash
    comparison = read(output / "comparison/test.json")
    for result in comparison["results"].values():
        assert result["total_images"] == 4
        for row in result["results"]:
            assert abs(sum(row["probabilities"]) - 1) < 1e-6
    metadata = read(output / "tsne/metadata.json")
    ec_points = [p for p in metadata["points"] if p["method"] == "synthesizer_ec"]
    assert {p["source"] for p in ec_points} == {"fewshot", "synthesized"}
    assert metadata["counts"]["average"] == 2
    assert all(Path(p["image_path"]).exists() for p in ec_points)
    averages = [p for p in metadata["points"] if p["method"] == "average"]
    for average in averages:
        expected_paths = {p["image_path"] for p in ec_points
                          if p["class_key"] == average["class_key"] and p["source"] == "fewshot"}
        assert set(average["source_paths"]) == expected_paths
        assert len(expected_paths) == 2
        assert all(entry["source"] == "fewshot" for entry in average["ec_entries"])
    assert "no donor/synthesized images" in metadata["average_formula"]
    with (output / "tsne/coordinates.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(metadata["points"])
    assert all(np.isfinite([float(r["x"]), float(r["y"])]).all() for r in rows)
    cosine = read(output / "cosine/test.json")
    assert cosine["total_images"] == 4
    ec_counts = []
    for file in sorted((output / "cosine/ec").glob("*_Ec.json")):
        ec = read(file)
        assert ec["selection"] == "cosine" and not ec["construction_clip"]
        assert {e["source"] for e in ec["Ec"]} == {"fewshot", "synthesized"}
        ec_counts.append(ec["ec_size_actual"])
    assert len(ec_counts) == 2
    return dict(kan=dict(images=4, accuracy=labeled["accuracy"], label_invariance=True,
                         normalized_probabilities=True, checkpoint_reload=True),
                comparison=dict(kan_reused_unchanged=True, only_mlp_trained=True,
                    results={n: dict(images=v["total_images"], accuracy=v["accuracy"], parameters=v["parameters"])
                             for n, v in comparison["results"].items()}),
                tsne=dict(counts=metadata["counts"], feature_dimension=metadata["feature_dimension"],
                          genuine_fewshot_and_donors=True, average_inputs="fewshot_only",
                          average_fewshot_counts=metadata["average_fewshot_counts"]),
                cosine=dict(images=4, accuracy=cosine["accuracy"], synthesized_ec_sizes=ec_counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default="E:/DATASET-FSCIL/CUB_200_2011/building model")
    parser.add_argument("--output_dir", default=str(ROOT / "artifacts/model_modul_validation"))
    archived_baseline = ROOT / "artifacts/model_modul_baseline_20261119.zip"
    parser.add_argument("--baseline_dir", default=str(archived_baseline if archived_baseline.is_file()
                        else Path(os.environ["TEMP"]) / "fscil-model-modul-before-20261119"),
                        help="Original baseline directory or archived ZIP")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--stage", choices=("all", "fuzzy"), default="all")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if args.stage == "fuzzy":
        fuzzy_stage(output, args.device)
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    fixture = prepare(Path(args.data_root), output)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               FSCIL_BASELINE_DIR=str(Path(args.baseline_dir).resolve()))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    commands = []
    def run(name, arguments):
        commands.append(run_logged(output, name, arguments, env))
    run("unit_tests", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_model_modul_*.py", "-v"])
    for script in ("Model/Kan-model.py", "Modul/KAN_vs_MLP/compare.py", "Modul/Tsne/plot_exemplars.py",
                   "Modul/Cosine/Ec_synthesizer_cosine.py", "Modul/Cosine/test_cosine.py",
                   "train/predict_all.py", "train/Ec_generate.py"):
        run("help_" + Path(script).stem, [script, "--help"])
    shared = ["--train_manifest", fixture / "train.json", "--weights", ROOT / "weights",
              "--ec_json_dir", fixture / "kan_ec", "--embeddings_dir", ROOT / "my_fscil_data/output_json/output_json/CUB200",
              "--top_k", 2, "--candidate_pool_k", 2, "--num_segments", 0, "--epochs", 1,
              "--hidden_dim", 8, "--grid_size", 4, "--device", args.device]
    run("kan_train", ["Model/Kan-model.py", "train", *shared, "--checkpoint", output / "kan/kan.pth", "--report", output / "kan/train.json"])
    for kind, manifest in (("test", "test.json"), ("unlabeled", "test_unlabeled.json")):
        run("kan_" + kind, ["Model/Kan-model.py", "test", "--test_manifest", fixture / manifest,
             "--checkpoint", output / "kan/kan.pth", "--device", args.device, "--output_json", output / f"kan/{kind}.json"])
    write(output / "kan/reuse_reference.json", dict(
        sha256=hashlib.sha256((output / "kan/kan.pth").read_bytes()).hexdigest()))
    run("comparison_train_mlp_only", ["Modul/KAN_vs_MLP/compare.py", "train",
         "--kan_checkpoint", output / "kan/kan.pth", "--train_manifest", fixture / "train.json",
         "--device", args.device, "--output_dir", output / "comparison"])
    run("comparison_test", ["Modul/KAN_vs_MLP/compare.py", "test", "--test_manifest", fixture / "test.json",
         "--checkpoint_dir", output / "comparison", "--device", args.device, "--output_json", output / "comparison/test.json"])
    run("fuzzy_synthesis", [Path(__file__).resolve(), "--stage", "fuzzy", "--output_dir", output, "--device", args.device])
    run("tsne", ["Modul/Tsne/plot_exemplars.py", "--synth_ec_dir", output / "fuzzy_ec", "--weights", ROOT / "weights",
         "--feature", "final", "--max_iter", 500, "--device", args.device, "--output_dir", output / "tsne"])
    run("cosine_synthesis", ["Modul/Cosine/Ec_synthesizer_cosine.py", "--base_ec_dir", fixture / "base_ec",
         "--base_class_limit", 2, "--fewshot_manifest", fixture / "novel.json", "--n_shots", 2,
         "--backbone_pth", ROOT / "weights/backbone_full.pth", "--n_segments", 1, "--n_repr_per_seg", 3,
         "--max_exemplars", 2, "--top_per_seg", 2, "--consensus_t", 1, "--top_n_classes", 2,
         "--top_k_per_img", 2, "--device", args.device, "--output_dir", output / "cosine/ec"])
    run("cosine_test", ["Modul/Cosine/test_cosine.py", "--ec_json_dir", fixture / "base_ec",
         "--novel_ec_dir", output / "cosine/ec", "--test_manifest", fixture / "novel_test.json",
         "--backbone_pth", ROOT / "weights/backbone_full.pth", "--num_segments", 0,
         "--device", args.device, "--output_json", output / "cosine/test.json"])
    summary = dict(status="PASS", smoke_only=True, full_benchmark=False, device=args.device,
                   preservation=preservation(Path(args.baseline_dir)), outputs=validate_outputs(output), commands=len(commands))
    write(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
