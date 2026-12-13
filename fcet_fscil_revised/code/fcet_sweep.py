"""Create a one-parameter-at-a-time sweep manifest without launching training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from fcet_runner import BUNDLE


DEPENDENCIES = {
    "base_ec_size": "base_memory,novel_memory,matching,candidate_inputs,refiner",
    "novel_total_cap": "novel_memory,matching,candidate_inputs,refiner",
    "related_k": "novel_memory,matching,candidate_inputs,refiner",
    "candidate_k": "candidate_inputs,refiner",
    "consensus_threshold": "novel_memory,matching,candidate_inputs,refiner",
    "alpha": "scorer,memory,matching,candidate_inputs,refiner",
    "alpha_soft": "scorer,memory,matching,candidate_inputs,refiner",
    "beta": "scorer,memory,matching,candidate_inputs,refiner",
}


def build(defaults, dataset, seed, parent_run):
    variants = {
        "base_ec_size": [1, max(1, defaults["base_ec_size"] // 2), defaults["base_ec_size"],
                         defaults["base_ec_size"] * 2],
        "novel_total_cap": [defaults["novel_total_cap"] // 2,
                            defaults["novel_total_cap"], defaults["novel_total_cap"] * 2],
        "related_k": [max(1, defaults["related_k"] // 2), defaults["related_k"],
                      defaults["related_k"] * 2],
        "candidate_k": [1, defaults["candidate_k"], defaults["candidate_k"] * 2],
        "consensus_threshold": [max(1, defaults["consensus_threshold"] - 1),
                                defaults["consensus_threshold"], defaults["consensus_threshold"] + 1],
        "alpha": [max(0, defaults["alpha"] / 2), defaults["alpha"],
                  min(1, defaults["alpha"] * 2)],
        "alpha_soft": [max(0, defaults["alpha_soft"] / 2), defaults["alpha_soft"],
                       min(1, defaults["alpha_soft"] * 2)],
        "beta": [max(0, defaults["beta"] - 0.1), defaults["beta"],
                 min(1, defaults["beta"] + 0.1)],
    }
    seen = set()
    rows = []
    for parameter, values in variants.items():
        for value in values:
            if value == defaults[parameter]:
                continue
            resolved = dict(defaults)
            resolved[parameter] = value
            key = json.dumps(resolved, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            tag = hashlib.sha256(key.encode()).hexdigest()[:10]
            rows.append({"dataset": dataset, "seed": seed, "parent_full_run_id": parent_run,
                         "parameter": parameter, "value": value,
                         "resolved_config_json": key,
                         "rebuild_stages": DEPENDENCIES[parameter],
                         "output_directory": str(BUNDLE / "runs" / f"sweep_{tag}"),
                         "status": "todo"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["cifar100", "cub200", "imagenetr"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--parent-full-run", required=True)
    parser.add_argument("--base-ec-size", type=int, required=True,
                        help="Actual M_c used in the parent Full run; no repository default exists")
    parser.add_argument("--novel-total-cap", type=int, default=30)
    parser.add_argument("--related-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=12)
    parser.add_argument("--consensus-threshold", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--alpha-soft", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--output", type=Path, default=BUNDLE / "results" / "sweep_manifest.csv")
    args = parser.parse_args()
    defaults = {"base_ec_size": args.base_ec_size, "novel_total_cap": args.novel_total_cap,
                "related_k": args.related_k, "candidate_k": args.candidate_k,
                "consensus_threshold": args.consensus_threshold,
                "alpha": args.alpha, "alpha_soft": args.alpha_soft, "beta": args.beta}
    if min(defaults[key] for key in ("base_ec_size", "novel_total_cap", "related_k",
                                     "candidate_k", "consensus_threshold")) < 1:
        raise ValueError("Memory and K defaults must be positive")
    if not (0 <= args.alpha <= 1 and 0 <= args.alpha_soft <= 1 and 0 <= args.beta <= 1):
        raise ValueError("Target parameters must be in [0,1]")
    rows = build(defaults, args.dataset, args.seed, args.parent_full_run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Dry run: {len(rows)} unique rows; manifest {args.output}; no training launched")


if __name__ == "__main__":
    main()
