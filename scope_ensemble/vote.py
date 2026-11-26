"""Select soft-vote weights/threshold on validation only, then evaluate frozen test."""
import argparse
import json
from pathlib import Path

from .core import LABELS, MODEL_KEYS, align, digest, evaluate, read_jsonl, save, select_vote, verify


def run_vote(run):
    cfg = verify(run)
    val = read_jsonl(run / "val.jsonl")
    val_columns = []
    for key in MODEL_KEYS:
        done = json.loads((run / key / "completed.json").read_text())
        for path, expected in done["hashes"].items():
            if digest(path) != expected:
                raise ValueError(f"Completed artifact modified: {path}")
        val_columns.append(align(val, read_jsonl(run / key / "val_predictions.jsonl")))
    selected = select_vote(val, val_columns, cfg["weight_grid_steps"], cfg["thresholds"])
    selected["selection_split"] = "val"
    selected["objective"] = cfg["objective"]
    selected["grid_candidates"] = ((cfg["weight_grid_steps"]+1)*(cfg["weight_grid_steps"]+2)//2)*len(cfg["thresholds"])
    selected["validation_prediction_hashes"] = {key: digest(run / key / "val_predictions.jsonl") for key in MODEL_KEYS}
    out = run / "ensemble"
    save(out / "selection.json", selected)  # lock choice before opening test predictions
    test = read_jsonl(run / "test.jsonl")
    columns = [align(test, read_jsonl(run / key / "test_predictions.jsonl")) for key in MODEL_KEYS]
    weights = [selected["weights"][key] for key in MODEL_KEYS]
    probs = [sum(w*c[i] for w, c in zip(weights, columns)) for i in range(len(test))]
    equal = [sum(c[i] for c in columns)/3 for i in range(len(test))]
    hard = [sum(c[i] >= .5 for c in columns)/3 for i in range(len(test))]
    train = read_jsonl(run / "train.jsonl")
    majority = int(sum(r["label"] for r in train) >= len(train)/2)
    report = {"individual_models": {key: evaluate(test, c) for key, c in zip(MODEL_KEYS, columns)},
              "train_majority_baseline": evaluate(test, [majority]*len(test)),
              "hard_majority_vote": evaluate(test, hard), "equal_soft_vote": evaluate(test, equal),
              "optimized_soft_vote": evaluate(test, probs, selected["threshold"]), "selection": selected,
              "note": "Supervised scope-only task; not full target exact match. No test optimization."}
    save(out / "metrics.json", report)
    from .train import write_predictions
    predictions = [{"id": row["id"], "language": row["language"], "gold_label": LABELS[row["label"]],
                    "p_group": p, "p_individual": 1-p, "predicted_label": LABELS[int(p >= selected["threshold"])],
                    "threshold": selected["threshold"], "model_p_group": {key: c[i] for key, c in zip(MODEL_KEYS, columns)}}
                   for i, (row, p) in enumerate(zip(test, probs))]
    write_predictions(out / "test_predictions.jsonl", predictions)
    import csv
    with (out / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    run_vote(parser.parse_args().run)
