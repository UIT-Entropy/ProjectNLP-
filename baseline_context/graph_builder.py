"""Build one observed video graph per exact title/description pair."""
from baseline.runtime import dataset_language, output_paths, sample_seed
from baseline.artifacts import fingerprint
import argparse
import json
from pathlib import Path
from tqdm import tqdm
from baseline.runtime import generate_text, load_model, seed_model
from .schema import SCHEMA, context_fields, video_key, selected_data, validate_graph, read_records
from baseline.runtime import extract_json

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts/graph/video_context_builder.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")


def build_user_prompt(fields):
    # No comment, dataset ID or gold label is ever exposed here.
    return ("VIDEO_TITLE (source=title):\n" + json.dumps(fields["title"], ensure_ascii=False)
            + "\nVIDEO_DESCRIPTION (source=description):\n"
            + json.dumps(fields["description"], ensure_ascii=False) + "\nReturn graph JSON only.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["en", "it", "nl"], help="Test language; inferred from an explicit test filename, otherwise en")
    p.add_argument("--input", default="archive")
    p.add_argument("--output", default=None)
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--quantization", choices=["4bit", "8bit", "bf16"], default="4bit")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="Limit unique video contexts, not comments")
    p.add_argument("--retries", type=int, choices=[0, 1], default=1)
    p.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    args = p.parse_args()
    args.language = dataset_language(args.input, args.language)
    graph_path, prediction_path, evaluation_path = output_paths("baseline_context", args.language)
    args.output = args.output or graph_path
    return args


def main():
    args = parse_args()
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():
        raise ValueError("Input and output must differ")
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Budgets must be positive")
    data = selected_data(args.input, args.language)
    contexts = {}
    for _, row in data.iterrows():
        fields = context_fields(row)
        contexts.setdefault(video_key(fields), fields)
    if args.limit:
        contexts = dict(list(contexts.items())[:args.limit])
    config = {"language": args.language, "model": args.model, "quantization": args.quantization, "seed": args.seed,
              "max_new_tokens": args.max_new_tokens, "retries": args.retries,
              "prompt_version": "observed_video_v2", "prompt_sha256": fingerprint(SYSTEM_PROMPT), "seed_policy": "per_sample_attempt_v1"}
    previous = read_records(output, "video_key", config, repair_tail=True) if args.resume else {}
    pending = {key: fields for key, fields in contexts.items() if previous.get(key, {}).get("status") != "ok"}
    print(f"[context] {len(data)} selected comments; {len(contexts)} contexts; {len(pending)} pending")
    if not pending:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    seed_model(args.seed)
    tokenizer, model = load_model(args.model, args.quantization)
    with output.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for key, fields in tqdm(pending.items(), desc="Video context graphs"):
            record = {"schema_version": SCHEMA, "language": args.language, "video_key": key, "status": "failed",
                      "source_fields": fields, "run_config": config, "attempts": [],
                      "coverage": {"input_truncated": False, "chunking": False,
                                   "title_chars": len(fields["title"]), "description_chars": len(fields["description"])}}
            prompt = build_user_prompt(fields)
            for attempt in range(args.retries + 1):
                raw = ""
                try:
                    seed_model(sample_seed(args.seed, key, attempt))
                    raw = generate_text(tokenizer, model, prompt, args.max_new_tokens, system_prompt=SYSTEM_PROMPT)
                    graph, diagnostics = validate_graph(extract_json(raw), fields)
                    record["attempts"].append({"raw_output": raw, "error": None})
                    record.update(status="ok", **graph, diagnostics=diagnostics)
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    record["attempts"].append({"raw_output": raw, "error": error})
                    record["error"] = error
                    prompt = build_user_prompt(fields) + "\nSchema/span validation failed: " + str(exc) + ". Return corrected JSON."
            if record["status"] == "ok":
                record.pop("error", None)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"Done -> {output}")


if __name__ == "__main__":
    main()
