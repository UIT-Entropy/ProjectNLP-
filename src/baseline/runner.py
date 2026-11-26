"""Run the frozen prompt baseline matrix and refresh a single results.csv."""
import argparse
import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path

from data_curation.rationale_protocol import read_json, sha256
from .artifacts import jsonl_records
from .hf import HuggingFace
from .metrics import evaluate_targets
from .prediction import parse_prediction
from .prompting import CONDITIONS, LANGUAGES, MODES, PromptSet

SCORE_KEYS = ("scope_macro_f1", "identity_macro_f1_fixed_9", "identity_micro_f1",
              "target_exact_match", "invalid_rate", "composite")
RESULT_FIELDS = ("experiment", "model", "revision", "mode", "context", "split", "language",
                 "status", "expected_n", "completed_n", "input_tokens", "output_tokens", *SCORE_KEYS)


@contextmanager
def run_lock(path):
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\n")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is writing this run: {path.parent}") from exc
        yield


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def evaluate(rows, predictions):
    gold = [row["scope"] + "_" + ",".join(row["identities"]) for row in rows]
    guess = [predictions.get(row["id"], {}).get("target") for row in rows]
    result = evaluate_targets(gold, guess)
    result["composite"] = (result["scope_macro_f1"] + result["identity_macro_f1_fixed_9"]) / 2
    result["completed_n"] = sum(row["id"] in predictions for row in rows)
    for key in ("input_tokens", "output_tokens"):
        result[key] = sum(predictions.get(row["id"], {}).get(key, 0) for row in rows)
    return result


def refresh_results(folder, plan, revision, rows, records):
    report = {}
    table = []
    for condition in plan["conditions"]:
        mode, context = CONDITIONS[condition]
        preds = records[condition]
        metrics = {lang: evaluate([row for row in rows if row["language"] == lang], preds) for lang in LANGUAGES}
        pooled = evaluate(rows, preds)
        language_mean = {key: sum(metrics[lang][key] for lang in LANGUAGES) / len(LANGUAGES) for key in SCORE_KEYS}
        language_mean.update({key: pooled[key] for key in ("n", "completed_n", "input_tokens", "output_tokens")})
        metrics.update(pooled=pooled, language_mean=language_mean)
        report[condition] = metrics
        for language, result in metrics.items():
            table.append(dict(experiment=condition, model=plan["model"], revision=revision, mode=mode,
                              context=context, split=plan["split"], language=language,
                              status="complete" if result["completed_n"] == result["n"] else "provisional",
                              expected_n=result["n"], completed_n=result["completed_n"],
                              input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
                              **{key: result[key] for key in SCORE_KEYS}))
    write_json(folder / "metrics.json", report)
    temp = folder / "results.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(table)
    temp.replace(folder / "results.csv")


def run(args, backend_factory=HuggingFace):
    prompts = PromptSet(args.data)
    rows = prompts.evaluation_rows(args.split, args.limit_per_language)
    conditions = args.conditions or list(CONDITIONS)[:4]
    if len(set(conditions)) != len(conditions):
        raise ValueError("Duplicate experiment conditions")
    instructions = {condition: prompts.instruction(*CONDITIONS[condition]) for condition in conditions}
    expected_ids = {row["id"] for row in rows}
    plan = dict(model=args.model, requested_revision=args.revision, quantization=args.quantization,
                split=args.split, limit_per_language=args.limit_per_language, conditions=conditions,
                max_new_tokens=args.max_new_tokens, ids=[row["id"] for row in rows], instructions=instructions,
                input_hashes={name: sha256(args.data / name) for name in ("teacher_input_all.json", "split_manifest.json")},
                source_hashes={name: sha256(Path(__file__).with_name(name)) for name in
                               ("runner.py", "prompting.py", "prediction.py", "metrics.py", "hf.py")})
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out / ".write.lock"):
        plan_path = args.out / "plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("Run inputs or configuration changed. Use a fresh output directory.")
        else:
            if any(args.out.glob("*/predictions.jsonl")) or (args.out / "backend.json").exists():
                raise ValueError("Existing outputs are missing their frozen plan")
            write_json(plan_path, plan)

        records, paths = {}, {}
        for condition in conditions:
            path = args.out / condition / "predictions.jsonl"
            paths[condition] = path
            saved = jsonl_records(path, repair_tail=True)
            indexed = {record["id"]: record for record in saved}
            if len(indexed) != len(saved) or not indexed.keys() <= expected_ids:
                raise ValueError(f"Duplicate or unexpected prediction IDs in {path}")
            records[condition] = indexed

        backend_path = args.out / "backend.json"
        previous = read_json(backend_path) if backend_path.exists() else None
        if previous is None and any(records.values()):
            raise ValueError("Existing predictions are missing backend provenance")
        if all(len(records[condition]) == len(rows) for condition in conditions):
            refresh_results(args.out, plan, previous["revision"], rows, records)
            return
        backend = backend_factory(args.model, previous["revision"] if previous else args.revision, args.quantization)
        if previous is not None and previous != backend.metadata:
            raise ValueError("Backend revision, environment or GPU differs. Use the original environment or a fresh run.")
        if previous is None:
            write_json(backend_path, backend.metadata)
        revision = backend.metadata["revision"]
        refresh_results(args.out, plan, revision, rows, records)
        for condition in conditions:
            mode, context = CONDITIONS[condition]
            path = paths[condition]
            path.parent.mkdir(exist_ok=True)
            with path.open("ab") as stream:
                try:
                    for row in rows:
                        sid = row["id"]
                        if sid in records[condition]:
                            continue
                        generated = backend.generate(instructions[condition], prompts.query(sid, context), args.max_new_tokens)
                        record = dict(id=sid, language=row["language"], raw=generated.text, target=None,
                                      input_tokens=generated.input_tokens, output_tokens=generated.output_tokens)
                        if generated.context_overflow:
                            record["status"] = "context_overflow"
                        else:
                            try:
                                record["target"] = parse_prediction(generated.text, mode)
                                record["status"] = "ok"
                            except ValueError as exc:
                                record.update(status="invalid_output", error=str(exc))
                        stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                        stream.flush()
                        records[condition][sid] = record
                        n = len(records[condition])
                        if n % 25 == 0:
                            refresh_results(args.out, plan, revision, rows, records)
                            print(f"[{condition}] {n}/{len(rows)} attempted", flush=True)
                finally:
                    refresh_results(args.out, plan, revision, rows, records)
            print(f"[{condition}] {len(records[condition])}/{len(rows)} attempted", flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/task_c_data_v2"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--quantization", choices=("4bit", "none"), default="4bit")
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+")
    parser.add_argument("--max-new-tokens", type=positive, default=512)
    parser.add_argument("--limit-per-language", type=positive)
    parser.add_argument("--preview-id", help="Print the rendered prompt offline for a val/test ID")
    parser.add_argument("--mode", choices=MODES, default="zero_direct")
    parser.add_argument("--context", choices=("full", "comment_only"), default="full")
    args = parser.parse_args()
    if args.preview_id:
        prompts = PromptSet(args.data)
        print(prompts.instruction(args.mode, args.context) + "\n\n" + prompts.query(args.preview_id, args.context))
    elif args.out:
        run(args)
    else:
        parser.error("--out is required for inference, or pass --preview-id for offline rendering")


if __name__ == "__main__":
    main()
