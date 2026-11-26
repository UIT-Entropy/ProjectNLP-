"""Score all selected test comments and disclose raw-context fallback usage."""
from baseline.runtime import dataset_language, output_paths
import argparse
import csv
import json
import hashlib
from pathlib import Path
from baseline.evaluate import evaluate as score_samples
from baseline.runtime import clean_cell
from .schema import SCHEMA, context_fields, video_key, selected_data, read_records
from .Reasoning import input_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["en", "it", "nl"], help="Test language; inferred from an explicit test filename, otherwise en")
    p.add_argument("--data", default="archive")
    p.add_argument("--graphs", default=None)
    p.add_argument("--predictions", default=None)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()
    args.language = dataset_language(args.data, args.language)
    graph_path, prediction_path, evaluation_path = output_paths("baseline_context", args.language)
    args.graphs = args.graphs or graph_path
    args.predictions = args.predictions or prediction_path
    args.output_dir = args.output_dir or evaluation_path
    data = selected_data(args.data, args.language)
    graphs = read_records(Path(args.graphs), "video_key")
    predictions = read_records(Path(args.predictions), "id")
    graph_digest = hashlib.sha256(Path(args.graphs).read_bytes()).hexdigest()
    if any(r.get("run_config", {}).get("graphs_sha256") != graph_digest for r in predictions.values()):
        raise ValueError("Predictions refer to a different graph artifact")
    graph_samples = {}
    selected_ids = set(data["StereoQueerEval_id"].map(clean_cell))
    if set(predictions) - selected_ids:
        raise ValueError("Unexpected prediction IDs")
    for _, row in data.iterrows():
        sid = clean_cell(row["StereoQueerEval_id"])
        graph_samples[sid] = graphs.get(video_key(context_fields(row)), {})
        if sid in predictions and predictions[sid].get("input_hash") != input_hash(row):
            raise ValueError("Predictions do not match the current comment/context")
    summary, rows = score_samples(data, graph_samples, predictions)
    summary["graph_type"] = SCHEMA
    summary["language"] = args.language
    summary.update(n_unique_contexts=len({video_key(context_fields(row)) for _, row in data.iterrows()}),
                   n_unique_graph_ok=sum(r.get("status") == "ok" for r in graphs.values()),
                   n_raw_fallback=sum(r.get("context_mode") == "raw_fallback" for r in predictions.values()),
                   n_raw_fallback_ok=sum(r.get("context_mode") == "raw_fallback" and r.get("status") == "ok" for r in predictions.values()),
                   sources=vars(args))
    for row in rows:
        prediction = predictions.get(row["id"], {})
        row.update(context_mode=prediction.get("context_mode", "missing"),
                   context_error=prediction.get("context_error"), error=prediction.get("error"))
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
