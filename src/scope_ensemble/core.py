"""CPU-only data preparation, metrics, frozen manifests and ensemble selection."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

LANGUAGES = ("en", "it", "nl")
LABELS = ("individual", "group")  # probability column 1 is ALWAYS group
MODEL_KEYS = ("deberta", "roberta", "modernbert")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def normalize(text):
    return " ".join(text.casefold().split())


def load_data(root):
    splits = {s: [] for s in ("train", "val", "test")}
    hashes, contexts, comments, ids = {}, {}, {}, set()
    for split in splits:
        for lang in LANGUAGES:
            path = Path(root) / f"StereoQueerEval_{lang.upper()}_{split}.tsv"
            hashes[str(path)] = digest(path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                required = {"StereoQueerEval_id", "yt_title", "yt_description", "yt_comment", "stereotype", "hate_speech", "target"}
                if not required <= set(reader.fieldnames or []):
                    raise ValueError(f"Missing columns: {path}")
                for row in reader:
                    sid = row["StereoQueerEval_id"].strip()
                    key = (lang, sid)
                    if not sid or key in ids:
                        raise ValueError(f"Empty/duplicate ID: {key}")
                    ids.add(key)
                    # Check all rows for leakage before selecting stereotype=yes.
                    context = (lang, normalize(row["yt_title"]), normalize(row["yt_description"]))
                    comment = (lang, normalize(row["yt_comment"]))
                    for mapping, value in ((contexts, context), (comments, comment)):
                        if value in mapping and mapping[value] != split:
                            raise ValueError(f"Cross-split context/comment overlap: {sid}")
                        mapping[value] = split
                    if row["stereotype"].strip().lower() != "yes":
                        continue
                    if row["hate_speech"] not in ("yes_explicit", "yes_implicit"):
                        raise ValueError(f"Selected non-hate row: {sid}")
                    target = row["target"].strip()
                    parts = target.split("_", 1)
                    if len(parts) != 2 or parts[0] not in LABELS or not parts[1]:
                        raise ValueError(f"Invalid target: {sid} {target}")
                    splits[split].append({"id": sid, "language": lang, "label": LABELS.index(parts[0]),
                                          "title": row["yt_title"], "description": row["yt_description"],
                                          "comment": row["yt_comment"]})
    for split, rows in splits.items():
        for lang in LANGUAGES:
            if {r["label"] for r in rows if r["language"] == lang} != {0, 1}:
                raise ValueError(f"Both scope labels required: {split} {lang}")
    return splits, hashes


def score(rows, probabilities, threshold=0.5):
    if len(rows) != len(probabilities) or not rows:
        raise ValueError("Nonempty aligned rows/probabilities required")
    matrix = [[0, 0], [0, 0]]
    for row, prob in zip(rows, probabilities):
        if not math.isfinite(prob) or not 0 <= prob <= 1:
            raise ValueError("Invalid group probability")
        matrix[row["label"]][int(prob >= threshold)] += 1
    classes = {}
    for k, name in enumerate(LABELS):
        tp, fp, fn = matrix[k][k], matrix[1-k][k], matrix[k][1-k]
        classes[name] = {"precision": tp / (tp + fp) if tp + fp else 0,
                         "recall": tp / (tp + fn) if tp + fn else 0,
                         "f1": 2*tp / (2*tp + fp + fn) if 2*tp + fp + fn else 0,
                         "support": tp + fn}
    return {"n": len(rows), "accuracy": (matrix[0][0]+matrix[1][1])/len(rows),
            "macro_f1": sum(v["f1"] for v in classes.values())/2,
            "classes": classes, "confusion_matrix_gold_rows": matrix,
            "label_order": list(LABELS)}


def evaluate(rows, probabilities, threshold=0.5):
    result = {"pooled": score(rows, probabilities, threshold), "per_language": {}}
    for lang in LANGUAGES:
        indices = [i for i, row in enumerate(rows) if row["language"] == lang]
        if indices:
            result["per_language"][lang] = score([rows[i] for i in indices], [probabilities[i] for i in indices], threshold)
    result["mean_language_macro_f1"] = sum(v["macro_f1"] for v in result["per_language"].values())/len(result["per_language"])
    return result


def align(rows, predictions):
    lookup = {}
    for pred in predictions:
        key = (pred["language"], pred["id"])
        if key in lookup:
            raise ValueError(f"Duplicate prediction: {key}")
        lookup[key] = pred
    if set(lookup) != {(r["language"], r["id"]) for r in rows}:
        raise ValueError("Prediction IDs do not exactly match split")
    probs = []
    for row in rows:
        pred = lookup[row["language"], row["id"]]
        if pred["gold_label"] != LABELS[row["label"]]:
            raise ValueError("Gold label mismatch")
        prob = pred["p_group"]
        if not isinstance(prob, (int, float)) or not math.isfinite(prob) or not 0 <= prob <= 1:
            raise ValueError("Invalid probability")
        probs.append(prob)
    return probs


def select_vote(rows, columns, steps=10, thresholds=(0.5,)):
    if len(columns) != 3 or steps < 1:
        raise ValueError("Three aligned models and a positive grid required")
    if any(len(c) != len(rows) for c in columns):
        raise ValueError("Probability length mismatch")
    best = None
    for a in range(steps+1):
        for b in range(steps-a+1):
            weights = [a/steps, b/steps, (steps-a-b)/steps]
            probs = [sum(w*c[i] for w, c in zip(weights, columns)) for i in range(len(rows))]
            for threshold in thresholds:
                metrics = evaluate(rows, probs, threshold)
                # Deterministic ties: pooled F1, near 0.5 threshold, then balanced weights.
                key = (metrics["mean_language_macro_f1"], metrics["pooled"]["macro_f1"], -abs(threshold-0.5), -sum((w-1/3)**2 for w in weights))
                if best is None or key > best[0]:
                    best = (key, {"weights": dict(zip(MODEL_KEYS, weights)), "threshold": threshold,
                                  "validation_metrics": metrics})
    return best[1]


def source_files():
    return sorted(list(Path("src/scope_ensemble").glob("*.py")) + [Path("src/scope_ensemble/config.json"), Path("src/scope_ensemble/requirements-extra.txt"), Path("scripts/run_scope_ensemble.sh"), Path("scripts/submit_scope_ensemble.sh")])


def prepare(run, data, config):
    if run.exists():
        raise ValueError(f"Run already exists; check job_id.txt before resubmission: {run}")
    splits, hashes = load_data(data)
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    run.mkdir(parents=True)
    for split, rows in splits.items():
        with (run / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    save(run / "config.json", cfg)
    save(run / "manifest.json", {"data_hashes": hashes, "source_hashes": {str(p): digest(p) for p in source_files()},
                                 "run_hashes": {str(p): digest(p) for p in sorted(run.glob("*")) if p.is_file()},
                                 "counts": {s: {lang: dict(Counter(LABELS[r["label"]] for r in rows if r["language"] == lang)) for lang in LANGUAGES} for s, rows in splits.items()}})


def verify(run):
    manifest = json.loads((run / "manifest.json").read_text())
    for kind in ("data_hashes", "source_hashes", "run_hashes"):
        for path, expected in manifest[kind].items():
            if digest(path) != expected:
                raise ValueError(f"Frozen run changed: {path}")
    return json.loads((run / "config.json").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", default="archive")
    parser.add_argument("--config", default="src/scope_ensemble/config.json")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.run, args.data, args.config)
    else:
        verify(args.run)
    print(f"[scope] {args.action} PASS: {args.run}")


if __name__ == "__main__":
    main()
