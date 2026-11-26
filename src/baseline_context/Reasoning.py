"""Classify the original comment using its shared video-context graph."""
from baseline.runtime import dataset_language, output_paths, sample_seed
from baseline.artifacts import fingerprint
import argparse
import hashlib
import json
from pathlib import Path
from tqdm import tqdm
from baseline.runtime import clean_cell, generate_text, extract_json, load_model, seed_model
from baseline.labels import target_vocabulary, LABEL_DEFINITIONS
from baseline.metrics import parse_target
from .schema import SCHEMA, selected_data, context_fields, raw_cell, video_key, validate_graph, read_records

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/graph/video_context_reasoning.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").replace("{{LABEL_DEFINITIONS}}", LABEL_DEFINITIONS)


def input_hash(row):
    payload = json.dumps([video_key(context_fields(row)), raw_cell(row["comment"])], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prepare_context(record, fields, failure_policy):
    error = None
    if record and record.get("status") == "ok":
        try:
            if record.get("source_fields") != fields or record.get("video_key") != video_key(fields):
                raise ValueError("Graph source fields do not match the current context")
            graph, diagnostics = validate_graph({k: record[k] for k in ("objects", "facts", "alias_edges")}, fields)
            return "graph", graph, None
        except Exception as exc:
            error = f"Invalid stored graph: {exc}"
    else:
        error = record.get("error", "Context graph unavailable") if record else "Context graph missing"
    if failure_policy == "error":
        raise ValueError(error)
    return "raw_fallback", None, error


def build_user_prompt(comment, graph, fields, mode):
    context = graph if mode == "graph" else {"title": fields["title"], "description": fields["description"]}
    return "INPUT_DATA:\n" + json.dumps({"context_mode": mode, "video_context": context,
                                         "original_comment": comment}, ensure_ascii=False) + "\nReturn target JSON only."


def validate_prediction(prediction, graph):
    if set(prediction) != {"target", "evidence_fact_ids", "explanation"}:
        raise ValueError("Expected exactly target, evidence_fact_ids and explanation")
    if not isinstance(prediction["target"], str) or prediction["target"] not in target_vocabulary():
        raise ValueError("Target needs individual_/group_ and valid identity codes; none is forbidden")
    ids = prediction["evidence_fact_ids"]
    valid = {f["id"] for f in graph["facts"]} if graph is not None else set()
    if not isinstance(ids, list) or any(not isinstance(fid, str) or fid not in valid for fid in ids):
        raise ValueError("Evidence IDs must reference supplied video facts")
    if not isinstance(prediction["explanation"], str) or not prediction["explanation"].strip():
        raise ValueError("Missing short explanation")
    return prediction


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["en", "it", "nl"], help="Test language; inferred from an explicit test filename, otherwise en")
    p.add_argument("--input", default=None)
    p.add_argument("--data", default="archive")
    p.add_argument("--output", default=None)
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--quantization", choices=["4bit", "8bit", "bf16"], default="4bit")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="Limit comments")
    p.add_argument("--retries", type=int, choices=[0, 1], default=1)
    p.add_argument("--failure-policy", choices=["raw", "error"], default="error")
    p.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    args = p.parse_args()
    args.language = dataset_language(args.data, args.language)
    graph_path, prediction_path, evaluation_path = output_paths("baseline_context", args.language)
    args.input = args.input or graph_path
    args.output = args.output or prediction_path
    return args


def main():
    args = parse_args()
    output, graph_path = Path(args.output), Path(args.input)
    if output.resolve() in {graph_path.resolve(), Path(args.data).resolve()}:
        raise ValueError("Output must differ from graph and data paths")
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Budgets must be positive")
    if not graph_path.is_file():
        raise FileNotFoundError("Run context graph builder first")
    data = selected_data(args.data, args.language)
    graphs = read_records(graph_path, "video_key")
    if any(r.get("language", args.language) != args.language for r in graphs.values()):
        raise ValueError("Context graph artifact belongs to another language")
    config = {"language": args.language, "model": args.model, "quantization": args.quantization, "seed": args.seed,
              "max_new_tokens": args.max_new_tokens, "retries": args.retries,
              "failure_policy": args.failure_policy, "prompt_version": "comment_context_v2", "prompt_sha256": fingerprint(SYSTEM_PROMPT), "seed_policy": "per_sample_attempt_v1",
              "graphs_sha256": hashlib.sha256(graph_path.read_bytes()).hexdigest()}
    previous = read_records(output, "id", config, repair_tail=True) if args.resume else {}
    for _, row in data.iterrows():
        saved = previous.get(clean_cell(row["StereoQueerEval_id"]))
        if saved and saved.get("input_hash") != input_hash(row):
            raise ValueError("Comment/context changed; choose a fresh prediction output")
    pending = [row for _, row in data.iterrows()
               if previous.get(clean_cell(row["StereoQueerEval_id"]), {}).get("status") != "ok"]
    if args.limit:
        pending = pending[:args.limit]
    output.parent.mkdir(parents=True, exist_ok=True)
    if not pending:
        if not output.exists() or not args.resume:
            output.write_text("", encoding="utf-8")
        return
    seed_model(args.seed)
    tokenizer, model = load_model(args.model, args.quantization)
    with output.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for row in tqdm(pending, desc="Comment + video graph targets"):
            fields, comment = context_fields(row), raw_cell(row["comment"])
            key, sid = video_key(fields), clean_cell(row["StereoQueerEval_id"])
            result = {"id": sid, "video_key": key, "schema_version": SCHEMA, "language": args.language, "status": "failed",
                      "model": args.model, "run_config": config, "input_hash": input_hash(row),
                      "original_comment": comment, "graph": None, "predicted_target": None, "attempts": [],
                      "context_graph_status": graphs.get(key, {}).get("status", "missing")}
            try:
                mode, graph, context_error = prepare_context(graphs.get(key), fields, args.failure_policy)
                result.update(context_mode=mode, graph=graph, context_error=context_error)
                if mode == "raw_fallback":
                    result["raw_context"] = fields
                prompt = build_user_prompt(comment, graph, fields, mode)
                for attempt in range(args.retries + 1):
                    raw = ""
                    try:
                        seed_model(sample_seed(args.seed, sid, attempt))
                        raw = generate_text(tokenizer, model, prompt, args.max_new_tokens, system_prompt=SYSTEM_PROMPT)
                        prediction = validate_prediction(extract_json(raw), graph)
                        result["attempts"].append({"raw_output": raw, "error": None})
                        result.update(status="ok", predicted_target=prediction["target"], prediction=prediction)
                        result.pop("error", None)
                        break
                    except Exception as exc:
                        result["error"] = f"{type(exc).__name__}: {exc}"
                        result["attempts"].append({"raw_output": raw, "error": result["error"]})
                        prompt += "\nOutput validation failed: " + str(exc) + ". Return corrected JSON."
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            # Evaluation metadata is appended only after constructing model input.
            result["gold_target"] = clean_cell(row.get("target")) or None
            if result["status"] == "ok" and result["gold_target"] is not None:
                result["correct"] = parse_target(result["gold_target"]) == parse_target(result["predicted_target"])
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"Done -> {output}")


if __name__ == "__main__":
    main()
