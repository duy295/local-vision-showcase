"""Resolve this repository's CUB class-session map from numbered EC files."""
import json
import re
from pathlib import Path

from fcet_runner import CODE, REPO, legacy


def main():
    folder = REPO / "Ec_result"
    mapping = {}
    for path in folder.glob("*_Ec.json"):
        match = re.match(r"^(\d+)\.(.*)_Ec\.json$", path.name, re.I)
        if not match:
            continue
        class_id = int(match.group(1))
        session = 0 if class_id <= 100 else (class_id - 101) // 10 + 1
        mapping[legacy.normalize_name(match.group(2))] = session
    if len(mapping) != 200:
        raise ValueError(f"Expected 200 numbered CUB EC files; found {len(mapping)}")
    output = CODE / "protocols" / "cub200_repo_class_sessions.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(mapping, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
