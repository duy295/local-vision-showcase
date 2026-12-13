"""Aggregate accuracy from historical FSCIL runs."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from fcet_runner import BUNDLE, write_csv


def read_run(run_id):
    folder = BUNDLE / "runs" / run_id
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    with (folder / "predictions.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != meta["n_predictions"]:
        raise ValueError(f"Prediction count mismatch: {run_id}")
    return meta, rows


def summarize(ids, output, allow_smoke=False):
    loaded = [read_run(run_id) for run_id in ids]
    if not allow_smoke and any(meta["purpose"] != "benchmark" or meta["status"] != "measured"
                               for meta, _ in loaded):
        raise ValueError("Summary accepts measured benchmark runs only")
    by_seed = defaultdict(list)
    for meta, rows in loaded:
        by_seed[(meta["dataset"], meta["experiment_id"], meta["seed"],
                 meta.get("protocol_hash"))].append((meta, rows))
    per_seed = []
    per_seed_fscil = []
    for key, runs in by_seed.items():
        sessions = [meta["session_id"] for meta, _ in runs]
        if None in sessions or len(sessions) != len(set(sessions)):
            raise ValueError(f"Missing or duplicate session in {key}")
        runs.sort(key=lambda pair: pair[0]["session_id"])
        if not allow_smoke and sorted(sessions) != list(range(max(sessions) + 1)):
            raise ValueError(f"Missing intermediate session in {key}")
        values = []
        base_values = []
        for meta, rows in runs:
            correct = sum(row["correct"] for row in rows)
            value = 100 * correct / len(rows)
            values.append(value)
            with (BUNDLE / "runs" / meta["run_id"] / "metrics_session.csv").open(
                    newline="", encoding="utf-8") as stream:
                metric_row = next(csv.DictReader(stream))
            base_values.append(float(metric_row["accuracy_base_pct"])
                               if metric_row["accuracy_base_pct"] else None)
            per_seed.append({"dataset": key[0], "experiment_id": key[1],
                             "seed": key[2], "protocol_hash": key[3],
                             "session_id": meta["session_id"], "run_id": meta["run_id"],
                             "query_count": len(rows), "correct_count": correct,
                             "accuracy_all_pct": value})
        per_seed.append({"dataset": key[0], "experiment_id": key[1],
                         "seed": key[2], "protocol_hash": key[3], "session_id": "summary",
                         "run_id": ";".join(meta["run_id"] for meta, _ in runs),
                         "query_count": "", "correct_count": "",
                         "accuracy_all_pct": mean(values)})
        complete = sorted(sessions) == list(range(max(sessions) + 1))
        per_seed_fscil.append({"dataset": key[0], "experiment_id": key[1],
                               "seed": key[2], "protocol_hash": key[3],
                               "n_sessions": len(sessions),
                               "average_session_accuracy_pct": mean(values) if complete else None,
                               "final_accuracy_pct": values[-1],
                               "PD_pp": values[0] - values[-1] if complete else None,
                               "base_decline_pp": (base_values[0] - base_values[-1]
                                                   if complete and base_values[0] is not None and
                                                   base_values[-1] is not None else None),
                               "parent_run_ids": ";".join(meta["run_id"] for meta, _ in runs)})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics_by_seed.csv", per_seed, list(per_seed[0]))
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[(row["dataset"], row["experiment_id"], row["protocol_hash"],
                 row["session_id"])].append(row)
    summary = []
    for key, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        scores = [row["accuracy_all_pct"] for row in rows]
        summary.append({"dataset": key[0], "experiment_id": key[1],
                        "protocol_hash": key[2], "session_id": key[3],
                        "n_seeds": len(scores), "mean_accuracy_pct": mean(scores),
                        "std_accuracy_pct": stdev(scores) if len(scores) > 1 else None,
                        "parent_run_ids": ";".join(row["run_id"] for row in rows)})
    write_csv(output / "metrics_summary.csv", summary, list(summary[0]))
    write_csv(output / "fscil_summary_by_seed.csv", per_seed_fscil, list(per_seed_fscil[0]))
    pooled = defaultdict(list)
    for row in per_seed_fscil:
        pooled[(row["dataset"], row["experiment_id"], row["protocol_hash"])].append(row)
    fscil_summary = []
    for key, rows in sorted(pooled.items(), key=lambda item: str(item[0])):
        if len({row["n_sessions"] for row in rows}) != 1:
            raise ValueError(f"Seed session counts differ in {key}")
        result = {"dataset": key[0], "experiment_id": key[1],
                  "protocol_hash": key[2], "n_seeds": len(rows),
                  "parent_run_ids": ";".join(row["parent_run_ids"] for row in rows)}
        for field in ("average_session_accuracy_pct", "final_accuracy_pct",
                      "PD_pp", "base_decline_pp"):
            values = [row[field] for row in rows if row[field] is not None]
            result[f"mean_{field}"] = mean(values) if len(values) == len(rows) else None
            result[f"std_{field}"] = (stdev(values) if len(values) == len(rows) and
                                     len(values) > 1 else None)
        fscil_summary.append(result)
    write_csv(output / "fscil_summary.csv", fscil_summary, list(fscil_summary[0]))
    print(output / "metrics_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    agg = subs.add_parser("summarize")
    agg.add_argument("--run-id", action="append", required=True)
    agg.add_argument("--output", type=Path, default=BUNDLE / "results")
    agg.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    summarize(args.run_id, args.output, args.allow_smoke)


if __name__ == "__main__":
    main()
