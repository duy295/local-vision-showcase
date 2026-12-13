"""Hash stage artifacts into a candidate upstream lineage manifest."""
import argparse
import json
from pathlib import Path

from fcet_runner import resolve, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol-file", required=True)
    parser.add_argument("--support-manifest", required=True)
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--scorer-checkpoint", required=True)
    parser.add_argument("--combiner-checkpoint", required=True)
    parser.add_argument("--memory-manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = {"dataset": args.dataset,
             "protocol_hash": sha256(resolve(args.protocol_file)),
             "support_hash": sha256(resolve(args.support_manifest)),
             "eval_json_hash": sha256(resolve(args.eval_json)),
             "backbone_checkpoint_hash": sha256(resolve(args.backbone_checkpoint)),
             "scorer_checkpoint_hash": sha256(resolve(args.scorer_checkpoint)),
             "combiner_checkpoint_hash": sha256(resolve(args.combiner_checkpoint)),
             "memory_hash": sha256(resolve(args.memory_manifest)),
             "status": "hashed_not_protocol_verified"}
    output = args.output if args.output.is_absolute() else resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
