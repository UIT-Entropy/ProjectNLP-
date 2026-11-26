"""Strict artifact reading and fingerprints for resumable experiments."""
import hashlib
import json
from pathlib import Path
import time


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def jsonl_records(path, repair_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    payload = path.read_bytes()
    lines = payload.splitlines(keepends=True)
    records, offset = [], 0
    for index, line in enumerate(lines):
        if not line.strip():
            offset += len(line)
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, UnicodeDecodeError) as exc:
            if not (repair_tail and index == len(lines) - 1 and not line.endswith(b"\n")):
                raise ValueError(f"Invalid JSONL: {path}, line {index + 1}") from exc
            backup = path.with_name(path.name + f".torn-tail-{time.time_ns()}.bin")
            backup.write_bytes(line)
            with path.open("r+b") as stream:
                stream.truncate(offset)
            print(f"[resume] Recovered interrupted last write; saved tail to {backup}", flush=True)
            return records
        records.append(record)
        offset += len(line)
    if repair_tail and payload and not payload.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return records


def indexed_records(path, key="id", schema_field=None, schema=None,
                    expected_config=None, repair_tail=False):
    records = {}
    for record in jsonl_records(path, repair_tail):
        if schema_field and record.get(schema_field) != schema:
            raise ValueError("Artifact schema changed; choose a fresh output path")
        if expected_config is not None and record.get("run_config") != expected_config:
            raise ValueError("Resume configuration changed; choose a fresh output path")
        sid = str(record[key])
        if sid not in records or record.get("status") == "ok" or records[sid].get("status") != "ok":
            records[sid] = record
    return records
