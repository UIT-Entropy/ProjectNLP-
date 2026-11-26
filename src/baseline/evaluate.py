"""Evaluate the full selected test set, including missing and failed predictions."""
import argparse
import csv
import json
from pathlib import Path

from .graph_builder import GRAPH_TYPE
from .metrics import evaluate_targets, parse_target
from .runtime import dataset_language, output_paths, clean_cell, filter_stereotype_yes, load_table
from .artifacts import fingerprint


def read_records(path):
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("graph_type") != GRAPH_TYPE:
                raise ValueError("Historical hypergraphs cannot be evaluated as ordinary baseline graphs")
            sid = str(record["id"])
            if sid not in records or record.get("status") == "ok" or records[sid].get("status") != "ok":
                records[sid] = record
    return records


def evaluate(data, graphs, predictions):
    rows = []
    for _, row in data.iterrows():
        sid, gold = clean_cell(row["StereoQueerEval_id"]), clean_cell(row["target"])
        graph, pred = graphs.get(sid, {}), predictions.get(sid, {})
        target = pred.get("predicted_target") if pred.get("status") == "ok" else None
        if target is not None:
            parse_target(target)  # Do not silently accept malformed successful predictions.
        rows.append({"id": sid, "gold": gold, "pred_target": target,
                     "graph_status": graph.get("status", "missing"),
                     "prediction_status": pred.get("status", "missing"),
                     "correct": target is not None and parse_target(gold) == parse_target(target)})
    if not rows:
        raise ValueError("No selected test samples")
    summary = {"graph_type": GRAPH_TYPE, "n_selected": len(rows),
               "n_graph_ok": sum(r["graph_status"] == "ok" for r in rows),
               "n_prediction_ok": sum(r["prediction_status"] == "ok" for r in rows),
               "n_correct": sum(r["correct"] for r in rows),
               "metrics_full_test": evaluate_targets([r["gold"] for r in rows], [r["pred_target"] for r in rows])}
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=["en", "it", "nl"], help="Test language; inferred from an explicit test filename, otherwise en")
    parser.add_argument("--data", default="archive")
    parser.add_argument("--graphs", default=None)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    args.language = dataset_language(args.data, args.language)
    graph_path, prediction_path, evaluation_path = output_paths("baseline", args.language)
    args.graphs = args.graphs or graph_path
    args.predictions = args.predictions or prediction_path
    args.output_dir = args.output_dir or evaluation_path
    data = filter_stereotype_yes(load_table(args.data, args.language))
    if data["StereoQueerEval_id"].map(clean_cell).duplicated().any():
        raise ValueError("Duplicate selected test IDs")
    graphs, predictions = read_records(args.graphs), read_records(args.predictions)
    ids = set(data["StereoQueerEval_id"].map(clean_cell))
    if (set(graphs) | set(predictions)) - ids:
        raise ValueError("Artifacts contain IDs outside the selected-language test subset")
    for _, row in data.iterrows():
        sid = clean_cell(row["StereoQueerEval_id"])
        graph, prediction = graphs.get(sid), predictions.get(sid)
        if graph:
            fields = graph.get("input_fields", {})
            if graph.get("language") != args.language or any(clean_cell(row.get(k)) != v for k, v in fields.items()):
                raise ValueError("Graph artifact does not match current language/text")
            if graph.get("input_hash") != fingerprint(fields):
                raise ValueError("Graph input fingerprint is missing or invalid")
        if prediction:
            if prediction.get("language") != args.language or not graph or prediction.get("input_hash") != graph.get("input_hash"):
                raise ValueError("Prediction does not match current graph inputs")
            if prediction.get("graph") != graph.get("graph"):
                raise ValueError("Prediction used a different graph; do not mix artifacts")
    summary, rows = evaluate(data, graphs, predictions)
    summary["language"] = args.language
    summary["sources"] = vars(args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
