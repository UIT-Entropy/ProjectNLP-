#!/usr/bin/env python3
"""Graph-only, zero-shot target classification with Qwen2.5-14B-Instruct."""
import argparse
import json
from pathlib import Path
from itertools import combinations

from tqdm import tqdm

try:
    from .runtime import dataset_language, output_paths, sample_seed, clean_cell, existing_ids, extract_json, filter_stereotype_yes, generate_text, load_model, load_table, seed_model
    from .graph_builder import GRAPH_TYPE, validate_graph, check_output_schema
except ImportError:
    from runtime import dataset_language, output_paths, sample_seed, clean_cell, existing_ids, extract_json, filter_stereotype_yes, generate_text, load_model, load_table, seed_model
    from graph_builder import GRAPH_TYPE, validate_graph, check_output_schema


from baseline.artifacts import fingerprint, indexed_records
from baseline.metrics import parse_target
from baseline.labels import LABEL_DEFINITIONS, target_vocabulary, IDENTITY_CODES

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/graph/entity_relation_reasoning.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").replace("{{LABEL_DEFINITIONS}}", LABEL_DEFINITIONS)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["en", "it", "nl"], help="Test language; inferred from an explicit test filename, otherwise en")
    p.add_argument("--input", default=None, help="Saved graph JSONL")
    p.add_argument("--data", default="archive", help="Archive folder/ZIP containing selected-language test, or its file path; gold targets optional")
    p.add_argument("--output", default=None, help="Prediction JSONL, including each input graph")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--id-col", default="StereoQueerEval_id")
    p.add_argument("--target-col", default="target")
    p.add_argument("--stereotype-col", default="stereotype")
    p.add_argument("--quantization", choices=["4bit", "8bit", "bf16"], default="4bit")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    args = p.parse_args()
    args.language = dataset_language(args.data, args.language)
    graph_path, prediction_path, evaluation_path = output_paths("baseline", args.language)
    args.input = args.input or graph_path
    args.output = args.output or prediction_path
    return args



def build_user_prompt(graph, allowed_labels=None):
    # Never include row labels, raw text fields, or graph-record metadata here.
    labels = ("ALLOWED_TARGET_LABELS:\n" + json.dumps([label for label in allowed_labels if label != "none"]) if allowed_labels is not None else
              "LABEL FORMAT: individual_<codes> OR group_<codes>. "
              "Choose one or more supported codes, separated by commas without spaces, "
              "in this order: l,g,b,t,q,i,a,nb,lgbtqia+. No repeated codes.")
    return labels + "\nGRAPH:\n" + json.dumps(
        {"nodes": graph["nodes"], "edges": graph["edges"]}, ensure_ascii=False
    ) + "\nThis is a hateful comment. Predict its attacked target; none is forbidden. Return JSON only."


def validate_prediction(prediction, graph, allowed_labels):
    if set(prediction) != {"target", "evidence_edge_ids", "explanation"}:
        raise ValueError("Return exactly target, evidence_edge_ids and explanation")
    if not isinstance(prediction["target"], str) or prediction["target"] not in allowed_labels:
        raise ValueError("Hate-only target classification requires individual_<codes> or group_<codes>; none is forbidden")
    ids = prediction["evidence_edge_ids"]
    edge_ids = {edge["id"] for edge in graph["edges"]}
    if not isinstance(ids, list) or any(not isinstance(i, str) or i not in edge_ids for i in ids):
        raise ValueError("Invalid evidence_edge_ids")
    if not ids:
        raise ValueError("An attacked target needs at least one supporting edge")
    if not isinstance(prediction["explanation"], str) or not prediction["explanation"].strip():
        raise ValueError("Missing short explanation")
    return prediction


def main():
    args = parse_args()
    output = Path(args.output)
    if output.resolve() in {Path(args.input).resolve(), Path(args.data).resolve()}:
        raise ValueError("Output must differ from graph and dataset paths")
    if args.retries < 0 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Use positive token/limit budgets and nonnegative retries")
    df = load_table(args.data, args.language)
    if args.id_col not in df:
        raise ValueError("Test dataset must contain the configured ID column")
    # The vocabulary comes from the task schema, never from test gold labels.
    allowed_labels = target_vocabulary()
    selected = filter_stereotype_yes(df, args.stereotype_col)
    ids = selected[args.id_col].map(clean_cell)
    if selected.empty or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Selected dataset must have nonempty, unique sample IDs")
    gold = {clean_cell(row[args.id_col]): clean_cell(row.get(args.target_col)) or None
            for _, row in selected.iterrows()}
    records = []
    config = {"model": args.model, "language": args.language, "seed": args.seed,
              "seed_policy": "per_sample_attempt_v1", "quantization": args.quantization,
              "max_new_tokens": args.max_new_tokens, "retries": args.retries,
              "prompt_sha256": fingerprint(SYSTEM_PROMPT),
              "graphs_sha256": fingerprint(Path(args.input).read_text(encoding="utf-8"))}
    previous = check_output_schema(output, config, repair_tail=True) if args.resume else {}
    done = {sid for sid, r in previous.items() if r.get("status") == "ok"}
    seen = set()
    graph_records = indexed_records(Path(args.input), schema_field="graph_type", schema=GRAPH_TYPE)
    for record in graph_records.values():
        if record.get("graph_type") != GRAPH_TYPE:
            raise ValueError("Expected ordinary baseline graphs; do not reuse historical hypergraphs")
        if record.get("language", args.language) != args.language:
            raise ValueError("Graph artifact belongs to another language")
        sid = str(record["id"])
        if sid not in gold or record.get("status") != "ok":
            continue
        if sid in seen:
            raise ValueError(f"Duplicate successful graph ID: {sid}")
        row = selected.loc[ids.eq(sid)].iloc[0]
        fields = record.get("input_fields", {})
        if any(clean_cell(row.get(field)) != value for field, value in fields.items()):
            raise ValueError("Saved graph was built from different input text")
        if sid in previous and previous[sid].get("input_hash") != fingerprint(fields):
            raise ValueError("Prediction input changed; choose a fresh output")
        seen.add(sid)
        if sid not in done:
            records.append(record)
    if args.limit is not None:
        records = records[:args.limit]
    print(f"[reasoning] {len(records)} pending stereotype=yes graphs; {len(allowed_labels)} labels")
    if not records:
        output.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume or not output.exists():
            output.write_text("", encoding="utf-8")
        print("No pending successful graphs to predict.")
        return
    seed_model(args.seed)
    tokenizer, model = load_model(args.model, args.quantization)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if args.resume else "w", encoding="utf-8") as fout:
        for record in tqdm(records, desc="Predicting targets"):
            graph = record["graph"]
            result = {"id": str(record["id"]), "model": args.model, "language": args.language,
                      "graph_model": record.get("model"), "graph": graph,
                      "gold_target": gold[str(record["id"])], "predicted_target": None,
                      "status": "error", "graph_type": GRAPH_TYPE,
                      "prompt_version": "target_from_triples_v2",
                      "input_hash": fingerprint(record.get("input_fields", {})),
                      "run_config": config,
                      "attempts": []}
            raw = ""
            prompt = ""
            for attempt in range(args.retries + 1):
                try:
                    validate_graph(graph, record.get("input_fields", {}))
                    if not prompt:
                        prompt = build_user_prompt(graph)
                    if not graph.get("edges"):
                        raise ValueError("Graph has no edges; rebuild this sample")
                    seed_model(sample_seed(args.seed, str(record["id"]), attempt))
                    raw = generate_text(tokenizer, model, prompt, args.max_new_tokens,
                                        system_prompt=SYSTEM_PROMPT)
                    prediction = validate_prediction(extract_json(raw), graph, allowed_labels)
                    result["attempts"].append({"raw_output": raw, "error": None})
                    result.update(status="ok", predicted_target=prediction["target"],
                                  prediction=prediction)
                    if result["gold_target"] is not None:
                        result["correct"] = parse_target(prediction["target"]) == parse_target(result["gold_target"])
                    result.pop("error", None)
                    break
                except Exception as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                    result["attempts"].append({"raw_output": raw, "error": result["error"]})
                    prompt += "\nValidation error: " + str(exc) + ". Return the required JSON schema."
            result["raw_model_output"] = raw
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            fout.flush()
    print(f"Done -> {output}")


if __name__ == "__main__":
    main()
