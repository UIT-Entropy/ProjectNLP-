"""Validate pinned test data and frozen run inputs before GPU inference."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import zipfile
from .artifacts import fingerprint
from .runtime import load_table, filter_stereotype_yes, clean_cell
from .metrics import parse_target

ROOT = Path(__file__).resolve().parents[2]


def verify_data(source="archive", languages=("en", "it", "nl")):
    spec = json.loads(Path(__file__).with_name("data_spec_v8.json").read_text(encoding="utf-8"))
    source = Path(source)
    result = {}
    for language in languages:
        expected = spec[language]
        name = expected["filename"]
        if source.is_dir():
            matches = [p for p in source.rglob("*") if p.is_file() and p.name.casefold() == name.casefold()]
            if len(matches) != 1:
                raise ValueError(f"Need exactly one {name}; found {len(matches)}")
            payload = matches[0].read_bytes()
        elif source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as archive:
                matches = [n for n in archive.namelist() if Path(n).name.casefold() == name.casefold()]
                if len(matches) != 1:
                    raise ValueError(f"Need exactly one {name} in ZIP")
                payload = archive.read(matches[0])
        elif source.name.casefold() == name.casefold():
            payload = source.read_bytes()
        else:
            raise ValueError(f"Expected archive folder/ZIP containing {name}")
        if hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            raise ValueError(f"{name}: data differs from pinned Kaggle v8. Sync archive again; GPU inference was not started.")
        data = load_table(str(source), language)
        selected = filter_stereotype_yes(data)
        if len(data) != expected["rows"] or len(selected) != expected["selected"]:
            raise ValueError(f"Unexpected {language} test/selected counts")
        if not {"title", "description", "comment", "StereoQueerEval_id", "target", "hate_speech"} <= set(data):
            raise ValueError("Missing task columns")
        ids = selected["StereoQueerEval_id"].map(clean_cell)
        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError("Empty or duplicate IDs")
        for _, row in selected.iterrows():
            parse_target(row["target"])
            if row["hate_speech"] not in {"yes_explicit", "yes_implicit"}:
                raise ValueError("Selected data must be hate-only")
        result[language] = expected
        print(f"[preflight] {language.upper()}: {len(data)} rows, {len(selected)} stereotype=yes; SHA-256 OK", flush=True)
    return result


def source_fingerprint(root=ROOT):
    paths = []
    for package in ("baseline", "baseline_context"):
        paths.extend(p for p in (root / "src" / package).glob("*.py"))
    paths.extend((root / "scripts").glob("*.sh"))
    paths.extend((root / "prompts/graph").glob("*.txt"))
    paths.extend([root / "src/baseline/data_spec_v8.json", root / "requirements.txt"])
    return fingerprint({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(paths)})


def run_configuration():
    config = {"model": os.environ.get("MODEL_ID", "Qwen/Qwen2.5-14B-Instruct"),
            "quantization": "4bit", "graph_tokens": int(os.environ.get("GRAPH_MAX_NEW_TOKENS", "4096")),
            "reason_tokens": int(os.environ.get("REASON_MAX_NEW_TOKENS", "512")),
            "smoke_first": int(os.environ.get("SMOKE_FIRST", "2")),
            "limit": int(os.environ["SMOKE_LIMIT"]) if os.environ.get("SMOKE_LIMIT") else None,
            "context_failure_policy": os.environ.get("CONTEXT_FAILURE_POLICY", "error")}
    if min(config["graph_tokens"], config["reason_tokens"]) < 1 or config["smoke_first"] < 0:
        raise ValueError("Invalid token/sample budgets")
    if config["limit"] is not None and config["limit"] < 1:
        raise ValueError("SMOKE_LIMIT must be positive")
    if config["context_failure_policy"] not in {"raw", "error"}:
        raise ValueError("Invalid context failure policy")
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="archive")
    p.add_argument("--write-manifest")
    p.add_argument("--verify-manifest")
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    data = verify_data(args.data)
    state = {"data": data, "source_sha256": source_fingerprint(), "config": run_configuration()}
    if args.verify_manifest:
        expected = json.loads(Path(args.verify_manifest).read_text(encoding="utf-8"))
        if expected != state:
            raise ValueError("Code/data/config changed after submission. Choose a fresh run and sync consistently.")
    if args.write_manifest:
        target = Path(args.write_manifest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    if args.gpu:
        from .runtime import inference_libraries
        print("[preflight] Checking GPU libraries...", flush=True)
        libraries = inference_libraries()
        if not libraries.torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected in the Slurm allocation")
        for package in ("torch", "transformers", "accelerate", "bitsandbytes"):
            print(f"[preflight] {package}={importlib.metadata.version(package)}", flush=True)
        print(f"[preflight] GPU: {libraries.torch.cuda.get_device_name(0)}", flush=True)
    print("[preflight] PASS", flush=True)


if __name__ == "__main__":
    main()
