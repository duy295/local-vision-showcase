"""Check that literature and controlled comparison tables have attributable rows."""
import csv
from pathlib import Path

from fcet_runner import BUNDLE


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    results = BUNDLE / "results"
    literature = read(results / "literature_comparison.csv")
    controlled = read(results / "controlled_comparison.csv")
    issues = []
    for row in literature:
        if not all(row.get(field) for field in ("method", "dataset", "accuracy_pct",
                                                 "source_url_or_file", "source_table",
                                                 "reported_or_reproduced")):
            issues.append(f"Incomplete literature row: {row.get('method')}")
    for row in controlled:
        if not all(row.get(field) for field in ("run_id", "dataset", "seed",
                                                 "protocol_hash", "accuracy_all_pct",
                                                 "actual_image_memory_bytes",
                                                 "actual_feature_memory_bytes")):
            issues.append(f"Incomplete controlled row: {row.get('run_id')}")
    if not literature:
        issues.append("No attributable literature measurements supplied")
    if not controlled:
        issues.append("No controlled measured runs supplied")
    for issue in issues:
        print(issue)
    print(f"Checked {len(literature)} literature and {len(controlled)} controlled rows")
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
