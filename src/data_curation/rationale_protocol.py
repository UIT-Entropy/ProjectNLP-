"""Prepare label-blind generation packages and validate returned summaries offline."""
import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from baseline.metrics import IDENTITIES, SCOPES

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts/task_c"
TEXT_FIELDS = ("title", "description", "comment")
EXPLANATION_FIELDS = {
    "free": ("rationale",),
    "structured": ("what_i_know", "what_evidence_i_have", "what_i_do"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def template(name):
    return (PROMPT_DIR / name).read_text(encoding="utf8").strip()


def prepare(data, out, condition, split, model, interface, effort, pilot_per_language=None, seed=42):
    if condition not in EXPLANATION_FIELDS or split not in ("train", "val", "test", "all"):
        raise ValueError("Unsupported condition or split")
    if not all(isinstance(v, str) and v.strip() for v in (model, interface, effort)):
        raise ValueError("Record model, interface and effort explicitly")
    inputs = read_json(data / "teacher_input_all.json")
    manifest = read_json(data / "split_manifest.json")
    rows = manifest["rows"]
    ids = [row["id"] for row in inputs]
    label_ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or len(set(label_ids)) != len(label_ids) or set(ids) != set(label_ids):
        raise ValueError("Duplicate IDs or input/manifest mismatch")
    if any(row["split"] not in ("train", "val", "test") for row in rows):
        raise ValueError("Unknown split in source manifest")
    selected = {row["id"] for row in rows if split == "all" or row["split"] == split}
    if pilot_per_language is not None:
        if split != "train" or pilot_per_language < 1:
            raise ValueError("Pilot sampling requires train and a positive per-language count")
        rng = random.Random(seed)
        selected = set()
        for language in ("EN", "IT", "NL"):
            pool = sorted(row["id"] for row in rows if row["split"] == "train" and row["language"] == language)
            if len(pool) < pilot_per_language:
                raise ValueError(f"Not enough train rows for pilot language {language}")
            selected.update(rng.sample(pool, pilot_per_language))
    payload = [{key: row[key] for key in ("id", *TEXT_FIELDS)} for row in inputs if row["id"] in selected]
    if not payload or any(not isinstance(row[key], str) for row in payload for key in ("id", *TEXT_FIELDS)):
        raise ValueError("Empty selection or non-text fields")
    if any(not row["id"].strip() or not row["comment"].strip() for row in payload):
        raise ValueError("Empty ID or comment")
    names = ["guideline_v1.txt", "generate_common_v2.txt", "rationale_content_v2.txt",
             f"generate_{condition}_v2.txt"]
    prompt = "\n\n".join(template(name) for name in names) + "\n"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "input.json", payload)
    (out / "prompt.txt").write_text(prompt, encoding="utf8")
    metadata = dict(protocol="rationale_v2", condition=condition, split=split, count=len(payload),
                    ids=[row["id"] for row in payload], model=model, interface=interface, effort=effort,
                    selection=dict(pilot_per_language=pilot_per_language, seed=seed if pilot_per_language else None),
                    prepared_utc=datetime.now(timezone.utc).isoformat(),
                    source_input_sha256=sha256(data / "teacher_input_all.json"),
                    source_manifest_sha256=sha256(data / "split_manifest.json"),
                    input_sha256=sha256(out / "input.json"), prompt_sha256=sha256(out / "prompt.txt"),
                    prompt_files={name: sha256(PROMPT_DIR / name) for name in names},
                    status="prepared_not_generated", training_use="join source manifest; train IDs only")
    write_json(out / "manifest.json", metadata)
    return metadata


def check_record(record, source, condition):
    if not isinstance(record, dict):
        raise ValueError("Record must be a JSON object")
    fields = EXPLANATION_FIELDS[condition]
    if set(record) != {"id", "scope", "identities", "evidence", "review_reason", *fields}:
        raise ValueError("Unexpected or missing keys")
    if record["scope"] not in SCOPES:
        raise ValueError("Invalid scope")
    codes = record["identities"]
    if (not isinstance(codes, list) or not codes or any(not isinstance(c, str) for c in codes)
            or not set(codes) <= set(IDENTITIES) or len(set(codes)) != len(codes)):
        raise ValueError("Invalid identity set")
    if any(not isinstance(record[f], str) or not record[f].strip() for f in fields):
        raise ValueError("Explanation fields must be nonempty strings")
    if sum(len(record[f].split()) for f in fields) > 90:
        raise ValueError("Explanation exceeds 90 whitespace-separated words")
    reason = record["review_reason"]
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("review_reason must be null or nonempty text")
    evidence = record["evidence"]
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("Evidence must be a nonempty list")
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"field", "quote"}:
            raise ValueError("Invalid evidence schema")
        field, quote = item["field"], item["quote"]
        if (field not in TEXT_FIELDS or not isinstance(quote, str) or not quote.strip()
                or quote not in source[field]):
            raise ValueError("Evidence quote is not an exact substring of its source")
    if not any(item["field"] == "comment" for item in evidence):
        raise ValueError("Missing comment evidence")


def validate(package, predictions):
    metadata = read_json(package / "manifest.json")
    if metadata["protocol"] != "rationale_v2" or metadata["condition"] not in EXPLANATION_FIELDS:
        raise ValueError("Unknown package protocol")
    for filename, key in (("input.json", "input_sha256"), ("prompt.txt", "prompt_sha256")):
        if sha256(package / filename) != metadata[key]:
            raise ValueError(f"Package changed: {filename}")
    inputs = read_json(package / "input.json")
    sources = {row["id"]: row for row in inputs}
    if (len(sources) != len(inputs) or list(sources) != metadata["ids"]
            or len(inputs) != metadata["count"]):
        raise ValueError("Package ID/count mismatch")
    errors, seen, valid, review_ids = [], set(), set(), []
    for line_number, line in enumerate(predictions.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        sid = None
        try:
            record = json.loads(line, object_pairs_hook=unique_keys)
            if not isinstance(record, dict):
                raise ValueError("Record must be a JSON object")
            sid = record.get("id")
            if not isinstance(sid, str) or sid not in sources:
                raise ValueError("Unknown or missing ID")
            if sid in seen:
                raise ValueError("Duplicate prediction ID")
            seen.add(sid)
            check_record(record, sources[sid], metadata["condition"])
            valid.add(sid)
            if record["review_reason"] is not None:
                review_ids.append(sid)
        except (ValueError, TypeError) as exc:
            errors.append(dict(line=line_number, id=sid if isinstance(sid, str) else None, error=str(exc)))
    missing = sorted(set(sources) - seen)
    return dict(protocol=metadata["protocol"], condition=metadata["condition"], split=metadata["split"],
                expected=len(sources), valid=len(valid), missing_ids=missing, errors=errors,
                review_ids=review_ids, complete=not missing and not errors,
                semantic_verification=False, predictions_sha256=sha256(predictions),
                note="Schema and quote occurrence only. No gold comparison or semantic certification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("runs/task_c_data_v2"))
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--condition", choices=EXPLANATION_FIELDS, required=True)
    prep.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    prep.add_argument("--model", required=True)
    prep.add_argument("--interface", required=True)
    prep.add_argument("--effort", required=True)
    prep.add_argument("--pilot-per-language", type=int)
    prep.add_argument("--seed", type=int, default=42)
    check = commands.add_parser("validate")
    check.add_argument("--package", type=Path, required=True)
    check.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        meta = prepare(args.data, args.out, args.condition, args.split, args.model, args.interface,
                       args.effort, args.pilot_per_language, args.seed)
        print(f"Prepared {meta['count']} {meta['split']} rows for {meta['condition']} at {args.out}")
    else:
        predictions = args.predictions or args.package / "predictions.jsonl"
        report_path = args.package / "validation.json"
        if predictions.resolve() == report_path.resolve():
            raise ValueError("Prediction file cannot be the generated validation report")
        report = validate(args.package, predictions)
        write_json(report_path, report)
        print(json.dumps(report, ensure_ascii=True, indent=2))
        if not report["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
