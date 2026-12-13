"""Create tiny synthetic JSON files for runner smoke tests only."""
import json
from pathlib import Path


def make_item(index, label):
    names = ["101.Class_A", "203.Class_B", "902.Class_C"]
    scores = [0.2, 0.3, 0.4]
    scores[label] = 0.8 + index * 0.002
    ranked = sorted(range(3), key=lambda i: -scores[i])
    rows = [{"class_raw": names[i], "mean_score": scores[i], "rank": rank}
            for rank, i in enumerate(ranked, 1)]
    return {"image_path": f"synthetic_sample_{index}.jpg", "true_class_raw": names[label],
            "final_topk": {"top_k": rows}, "global_topk": {"top_k": rows}}


def main():
    folder = Path(__file__).resolve().parent / "fixtures"
    folder.mkdir(exist_ok=True)
    train = [make_item(i, i % 3) for i in range(12)]
    evaluation = [make_item(i, i % 3) for i in range(12, 18)]
    (folder / "train_synthetic.json").write_text(json.dumps({"results": train}, indent=2), encoding="utf-8")
    (folder / "eval_synthetic.json").write_text(json.dumps({"results": evaluation}, indent=2), encoding="utf-8")
    print(folder)


if __name__ == "__main__":
    main()
