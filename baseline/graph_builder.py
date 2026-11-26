#!/usr/bin/env python3
"""Generic entity-relation graph extraction, without task-specific hypergraph rules."""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from tqdm import tqdm

try:
    from .runtime import dataset_language, output_paths, sample_seed, clean_cell, existing_ids, extract_json, filter_stereotype_yes, generate_text, load_model, load_table, seed_model
except ImportError:
    from runtime import dataset_language, output_paths, sample_seed, clean_cell, existing_ids, extract_json, filter_stereotype_yes, generate_text, load_model, load_table, seed_model

from baseline.artifacts import fingerprint, indexed_records

GRAPH_TYPE = "entity_relation_graph_v1"
PROMPT_VERSION = "generic_triples_v2"

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts/graph/entity_relation_builder.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")


def build_user_prompt(sample_id: str, row: pd.Series, fields: List[str]) -> str:
    # Expose text fields only; task labels and even dataset IDs are unnecessary.
    data = {field: clean_cell(row[field]) for field in fields
            if field in row.index and clean_cell(row[field])}
    return "TEXT_FIELDS:\n" + json.dumps(data, ensure_ascii=False) + "\nReturn graph JSON only."


def validate_graph(graph: Dict[str, Any], source_fields: Dict[str, str]) -> Dict[str, Any]:
    """Validate the ordinary graph schema without silently discarding content.

    This checks structure and provenance field names, not semantic faithfulness.
    Unlike the historical hypergraph, there are no roles or exact-span filters.
    """
    if not isinstance(graph, dict) or set(graph) != {"nodes", "edges"}:
        raise ValueError("Expected exactly nodes and edges")
    if not isinstance(graph["nodes"], list) or not isinstance(graph["edges"], list):
        raise ValueError("nodes and edges must be lists")
    node_ids, edge_ids = set(), set()
    for node in graph["nodes"]:
        if not isinstance(node, dict) or set(node) != {"id", "text"}:
            raise ValueError("Each node needs exactly id and text")
        if any(not isinstance(node[k], str) or not node[k].strip() for k in node):
            raise ValueError("Node ID and text must be nonempty strings")
        if node["id"] in node_ids:
            raise ValueError("Duplicate node ID")
        node_ids.add(node["id"])
    for edge in graph["edges"]:
        if not isinstance(edge, dict) or set(edge) != {"id", "source", "target", "relation", "field"}:
            raise ValueError("Each edge needs id, source, relation, target and field")
        if any(not isinstance(edge[k], str) or not edge[k].strip() for k in edge):
            raise ValueError("Edge values must be nonempty strings")
        if edge["id"] in edge_ids:
            raise ValueError("Duplicate edge ID")
        if edge["source"] not in node_ids or edge["target"] not in node_ids:
            raise ValueError("Dangling edge endpoint")
        if edge["field"] not in source_fields:
            raise ValueError("Edge field must name a supplied input field")
        edge_ids.add(edge["id"])
    if not graph["nodes"] or not graph["edges"]:
        raise ValueError("Graph needs at least one node and one edge")
    return graph


def check_output_schema(path: Path, expected_config=None, repair_tail=False):
    return indexed_records(path, schema_field="graph_type", schema=GRAPH_TYPE,
                           expected_config=expected_config, repair_tail=repair_tail)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--language", choices=["en", "it", "nl"], help="Test language; inferred from an explicit test filename, otherwise en")
    p.add_argument("--input", default="archive", help="Archive folder/ZIP containing selected-language test, or its file path")
    p.add_argument("--output", default=None, help="Output JSONL")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct", help="Hugging Face model ID or local model path")
    p.add_argument("--id-col", default="StereoQueerEval_id")
    p.add_argument(
        "--fields",
        nargs="+",
        choices=["title", "description", "comment"],
        default=["title", "description", "comment"],
        help="Text fields to expose to the graph builder",
    )
    p.add_argument("--quantization", choices=["4bit", "8bit", "bf16"], default="4bit")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--stereotype-col", default="stereotype")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    args = p.parse_args()
    args.language = dataset_language(args.input, args.language)
    graph_path, prediction_path, evaluation_path = output_paths("baseline", args.language)
    args.output = args.output or graph_path
    return args

def main():
    args = parse_args()
    if Path(args.input).resolve() == Path(args.output).resolve():
        raise ValueError("Input and output paths must differ")
    if args.retries < 0 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Use positive token/limit budgets and nonnegative retries")
    df = load_table(args.input, args.language)
    total = len(df)
    df = filter_stereotype_yes(df, args.stereotype_col)
    print(f"[filter] stereotype=yes: {len(df)}/{total} rows")
    if args.limit is not None:
        df = df.head(args.limit)

    if args.id_col not in df.columns:
        raise ValueError("Dataset must contain the configured ID column")
    ids = df[args.id_col].map(clean_cell)
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Selected sample IDs must be nonempty and unique")

    available_fields = [f for f in args.fields if f in df.columns]
    label_fields = {args.stereotype_col, "stereotype", "hate_speech", "target"}
    if label_fields.intersection(available_fields):
        raise ValueError("Task-label columns cannot be exposed to the graph builder")
    if not available_fields:
        raise ValueError(
            f"None of requested text fields exist. Requested={args.fields}; "
            f"columns={list(df.columns)}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config = {"model": args.model, "language": args.language, "fields": available_fields,
              "seed": args.seed, "seed_policy": "per_sample_attempt_v1",
              "quantization": args.quantization, "max_new_tokens": args.max_new_tokens,
              "retries": args.retries, "prompt_sha256": fingerprint(SYSTEM_PROMPT)}
    previous = check_output_schema(output_path, config, repair_tail=True) if args.resume else {}
    for _, row in df.iterrows():
        sid = clean_cell(row[args.id_col])
        fields = {f: clean_cell(row[f]) for f in available_fields if clean_cell(row[f])}
        if sid in previous and previous[sid].get("input_hash") != fingerprint(fields):
            raise ValueError("Input text changed under the same sample ID; choose a fresh output path")
    done = {sid for sid, record in previous.items() if record.get("status") == "ok"}

    print(f"[model] {args.model}")
    print(f"[quantization] {args.quantization}")
    print(f"[fields] {available_fields}")
    print(f"[resume] {len(done)} existing samples")

    if df.empty:
        raise ValueError("No stereotype=yes samples selected")
    if all(sid in done for sid in ids):
        print("No pending graphs.")
        return
    seed_model(args.seed)
    tokenizer, model = load_model(args.model, args.quantization)

    mode = "a" if args.resume else "w"
    with output_path.open(mode, encoding="utf-8") as fout:
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Building graphs"):
            sample_id = (
                clean_cell(row[args.id_col])
                if args.id_col in df.columns
                else str(idx)
            )
            if not sample_id:
                sample_id = str(idx)
            if sample_id in done:
                continue

            source_fields = {
                field: clean_cell(row[field])
                for field in available_fields
                if clean_cell(row[field])
            }

            user_prompt = build_user_prompt(sample_id, row, available_fields)

            parsed: Optional[Dict[str, Any]] = None
            raw_output = ""
            attempts = []
            error = None

            for attempt in range(args.retries + 1):
                try:
                    seed_model(sample_seed(args.seed, sample_id, attempt))
                    raw_output = generate_text(
                        tokenizer, model, user_prompt, args.max_new_tokens, system_prompt=SYSTEM_PROMPT
                    )
                    candidate = extract_json(raw_output)
                    graph = validate_graph(candidate, source_fields)
                    if not graph["edges"]:
                        raise ValueError("Graph must contain at least one entity-relation edge")
                    attempts.append({"raw_output": raw_output, "error": None})
                    parsed = candidate
                    break
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
                    attempts.append({"raw_output": raw_output, "error": error})
                    if attempt < args.retries:
                        user_prompt += (
                            "\nPrevious output failed JSON/schema validation. "
                            "Return ONLY one valid JSON object matching the schema."
                        )

            if parsed is None:
                record = {
                    "id": sample_id,
                    "status": "error",
                    "error": error,
                    "raw_model_output": raw_output,
                }
            else:
                graph = validate_graph(parsed, source_fields)
                record = {
                    "id": sample_id,
                    "status": "ok",
                    "model": args.model,
                    "graph_type": GRAPH_TYPE,
                    "source_fields": list(source_fields.keys()),
                    "graph": graph,
                    "input_fields": source_fields,
                    "selection": {"stereotype": "yes"},
                    "raw_model_output": raw_output,
                }

            record.update(language=args.language, graph_type=GRAPH_TYPE, prompt_version=PROMPT_VERSION,
                          model=args.model, attempts=attempts, input_hash=fingerprint(source_fields),
                          input_fields=source_fields, run_config=config)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            if record["status"] == "ok":
                done.add(sample_id)

    print(f"\nDone -> {output_path}")

if __name__ == "__main__":
    main()
