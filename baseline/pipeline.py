"""Run a schema smoke check and a full baseline with one loaded Qwen instance."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from .runtime import model_session
from .artifacts import indexed_records


def call_stage(module, args):
    print(f"[stage] START {module.__name__} {' '.join(args)}", flush=True)
    start = time.monotonic()
    previous = sys.argv
    try:
        sys.argv = [module.__name__, *args]
        module.main()
    finally:
        sys.argv = previous
    print(f"[stage] END {module.__name__} elapsed={time.monotonic() - start:.1f}s", flush=True)


def check_smoke(package, graphs, predictions):
    key = "video_key" if package == "baseline_context" else "id"
    graph_records = indexed_records(graphs, key=key)
    pred_records = indexed_records(predictions)
    n_graphs = sum(r.get("status") == "ok" for r in graph_records.values())
    n_predictions = sum(r.get("status") == "ok" for r in pred_records.values())
    # Technical gate only: never inspect correctness against held-out gold labels.
    # A single difficult sample does not invalidate an entire baseline experiment.
    state = {"n_graph_ok": n_graphs, "n_prediction_ok": n_predictions,
             "pass": n_graphs > 0 and n_predictions > 0}
    Path(predictions).with_suffix(".smoke_check.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"[smoke] {state}", flush=True)
    if not state["pass"]:
        raise RuntimeError("Smoke produced no usable graphs/predictions. Full inference was not started; inspect attempts/errors.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", choices=["baseline", "baseline_context"], required=True)
    p.add_argument("--language", choices=["en", "it", "nl"], required=True)
    p.add_argument("--data", default="archive")
    p.add_argument("--graphs", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--graph-tokens", type=int, default=4096)
    p.add_argument("--reason-tokens", type=int, default=512)
    p.add_argument("--smoke-first", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--failure-policy", choices=["raw", "error"], default="error")
    args = p.parse_args()
    if min(args.graph_tokens, args.reason_tokens) < 1 or args.smoke_first < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Invalid token/sample budgets")
    builder = importlib.import_module(args.package + ".graph_builder")
    classifier = importlib.import_module(args.package + ".Reasoning")
    evaluator = importlib.import_module(args.package + ".evaluate")
    common = ["--language", args.language, "--model", args.model]
    graph_args = ["--input", args.data, "--max-new-tokens", str(args.graph_tokens), *common]
    reason_args = ["--data", args.data, "--max-new-tokens", str(args.reason_tokens), *common]
    if args.package == "baseline_context":
        reason_args += ["--failure-policy", args.failure_policy]
    with model_session():
        has_full_artifacts = Path(args.graphs).exists() or Path(args.predictions).exists()
        if args.smoke_first and not has_full_artifacts:
            smoke_dir = Path(args.graphs).parent / "_smoke"
            smoke_graphs, smoke_preds = smoke_dir / "graphs.jsonl", smoke_dir / "predictions.jsonl"
            call_stage(builder, [*graph_args, "--output", str(smoke_graphs), "--limit", str(args.smoke_first)])
            call_stage(classifier, [*reason_args, "--input", str(smoke_graphs), "--output", str(smoke_preds), "--limit", str(args.smoke_first)])
            check_smoke(args.package, smoke_graphs, smoke_preds)
        if args.limit:
            graph_args += ["--limit", str(args.limit)]
            reason_args += ["--limit", str(args.limit)]
        predictions_started = Path(args.predictions).exists() and Path(args.predictions).stat().st_size > 0
        if predictions_started:
            if not Path(args.graphs).is_file():
                raise ValueError("Prediction checkpoint exists but its graph artifact is missing")
            print("[resume] Predictions already started; keeping their graph artifact frozen", flush=True)
        else:
            call_stage(builder, [*graph_args, "--output", args.graphs])
        call_stage(classifier, [*reason_args, "--input", args.graphs, "--output", args.predictions])
        call_stage(evaluator, ["--language", args.language, "--data", args.data, "--graphs", args.graphs,
                              "--predictions", args.predictions, "--output-dir", str(Path(args.predictions).with_suffix("")) + "_evaluation"])


if __name__ == "__main__":
    main()
