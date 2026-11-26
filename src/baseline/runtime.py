"""Shared data loading and Qwen inference for the ordinary-graph baseline."""
import io
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Dict
import pandas as pd
from functools import lru_cache
from types import SimpleNamespace
from contextlib import contextmanager
import hashlib

_MODEL_SESSION = None


@contextmanager
def model_session():
    """Reuse the same tokenizer/model across pipeline stages in one GPU process."""
    global _MODEL_SESSION
    if _MODEL_SESSION is not None:
        raise RuntimeError("Nested model sessions are not supported")
    _MODEL_SESSION = {}
    try:
        yield
    finally:
        _MODEL_SESSION = None


def sample_seed(seed, sample_key, attempt):
    digest = hashlib.sha256(f"{seed}:{sample_key}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


@lru_cache(maxsize=1)
def inference_libraries():
    # Data loading, schema validation and evaluation do not need GPU libraries.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    return SimpleNamespace(torch=torch, AutoModelForCausalLM=AutoModelForCausalLM,
                           AutoTokenizer=AutoTokenizer, BitsAndBytesConfig=BitsAndBytesConfig)


def seed_model(seed):
    inference_libraries().torch.manual_seed(seed)

LANGUAGES = ("en", "it", "nl")


def dataset_language(path, language=None):
    match = re.fullmatch(r"stereoqueereval_(en|it|nl)_test", Path(path).stem.casefold())
    inferred = match.group(1) if match else None
    selected = (language or inferred or "en").lower()
    if selected not in LANGUAGES:
        raise ValueError("Language must be en, it or nl")
    if inferred and inferred != selected:
        raise ValueError("Explicit test filename disagrees with --language")
    return selected


def output_paths(package, language):
    root = Path(package) / "outputs" / language
    graph_name = "context_graphs" if package == "baseline_context" else "graphs"
    return (str(root / f"{graph_name}_{language}_test_v8.jsonl"),
            str(root / f"predictions_{language}_test_v8.jsonl"),
            str(root / f"predictions_{language}_test_v8_evaluation"))


def load_table(path: str, language=None) -> pd.DataFrame:
    language = dataset_language(path, language)
    expected_stem = f"stereoqueereval_{language}_test"
    p = Path(path)
    if not p.exists() and path == "archive":
        candidates = [candidate for candidate in Path.cwd().iterdir()
                      if candidate.stem.casefold() == "archive" and candidate.suffix.lower() == ".zip"]
        if len(candidates) == 1:
            p = candidates[0]
    supported = {".tsv", ".tab", ".csv", ".json", ".jsonl", ".ndjson"}
    is_test = lambda name: Path(name).stem.casefold() == expected_stem and Path(name).suffix.lower() in supported
    if p.is_dir():
        candidates = [candidate for candidate in p.rglob("*") if candidate.is_file() and is_test(candidate.name)]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one StereoQueerEval_{language.upper()}_test file in {p}; found {len(candidates)}")
        p = candidates[0]
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}. Provide --input/--data pointing to the archive folder, ZIP, or selected-language test file.")
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as archive:
            members = [name for name in archive.namelist() if is_test(name) and not name.endswith("/")]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one StereoQueerEval_{language.upper()}_test file in {p}; found {len(members)}")
            name = members[0]
            print(f"[data] {p}!{name}")
            payload = io.BytesIO(archive.read(name))
        suffix = Path(name).suffix.lower()
        p = payload
    else:
        if not is_test(p.name):
            raise ValueError(f"Only StereoQueerEval_{language.upper()}_test may be used for this language")
        print(f"[data] {p}")
        suffix = p.suffix.lower()
    if suffix in {".tsv", ".tab"}:
        df = pd.read_csv(p, sep="\t")
    elif suffix == ".csv":
        df = pd.read_csv(p)
    elif suffix in {".jsonl", ".ndjson"}:
        df = pd.read_json(p, lines=True)
    elif suffix == ".json":
        df = pd.read_json(p)
    else:
        raise ValueError(f"Unsupported input format: {suffix}. Use TSV/CSV/JSON/JSONL.")

    aliases = {
        "yt_title": "title",
        "yt_description": "description",
        "yt_comment": "comment",
    }
    return df.rename(
        columns={source: target for source, target in aliases.items()
                 if source in df.columns and target not in df.columns}
    )


def clean_cell(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and pd.isna(x):
        return ""
    return str(x).strip()


def filter_stereotype_yes(df: pd.DataFrame, column: str = "stereotype") -> pd.DataFrame:
    if column not in df.columns:
        raise ValueError(f"Missing required stereotype column: {column}")
    return df.loc[df[column].map(clean_cell).str.casefold().eq("yes")].copy()


def get_compute_dtype():
    torch = inference_libraries().torch
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_model(model_id: str, quantization: str):
    key = (model_id, quantization)
    if _MODEL_SESSION is not None and key in _MODEL_SESSION:
        print(f"[model] Reusing {model_id} already loaded on GPU", flush=True)
        return _MODEL_SESSION[key]
    result = _load_model_uncached(model_id, quantization)
    if _MODEL_SESSION is not None:
        _MODEL_SESSION[key] = result
    return result


def _load_model_uncached(model_id: str, quantization: str):
    libraries = inference_libraries()
    torch = libraries.torch
    AutoTokenizer, AutoModelForCausalLM = libraries.AutoTokenizer, libraries.AutoModelForCausalLM
    BitsAndBytesConfig = libraries.BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU was not detected. This runner is configured for GPU inference."
        )

    hf_home = Path(os.environ.get("HF_HOME", f"/datastore/{os.environ.get('USER', '')}/models/huggingface"))
    cache_dir = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[HF_HUB_CACHE] {cache_dir}")
    dtype = get_compute_dtype()
    kwargs: Dict[str, Any] = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "torch_dtype": dtype,
        "cache_dir": str(cache_dir),
    }

    if quantization == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    print(f"[model cache] Loading {model_id}; uncached files will be downloaded by Hugging Face.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, cache_dir=str(cache_dir))
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    placement = getattr(model, "hf_device_map", {})
    if isinstance(placement, dict) and any(str(device) in {"cpu", "disk"} for device in placement.values()):
        raise RuntimeError("Model was offloaded to CPU/disk; this run requires the allocated GPU")
    print(f"[model] Loaded; device_map={getattr(model, 'hf_device_map', 'cuda:0')}", flush=True)
    return tokenizer, model


def generate_text(tokenizer, model, user_prompt: str, max_new_tokens: int,
                  system_prompt: str, enable_thinking: bool = False) -> str:
    torch = inference_libraries().torch
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    context_limit = getattr(model.config, "max_position_embeddings", 32768)
    if inputs["input_ids"].shape[1] + max_new_tokens > context_limit:
        raise ValueError("Input plus output budget exceeds model context; shorten the input.")

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6 if enable_thinking else 0.7,
            top_p=0.95 if enable_thinking else 0.8,
            top_k=20,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_json(text: str) -> Dict[str, Any]:
    if "<think>" in text and "</think>" not in text:
        raise ValueError("Incomplete thinking output; increase max-new-tokens")
    s = text.rsplit("</think>", 1)[-1].strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        result = json.loads(s)
        if not isinstance(result, dict):
            raise ValueError("Expected one JSON object")
        return result
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start >= 0 and end > start:
            result = json.loads(s[start:end + 1])
            if not isinstance(result, dict):
                raise ValueError("Expected one JSON object")
            return result
        raise


def existing_ids(output_path: Path) -> set:
    ids = set()
    if not output_path.exists():
        return ids
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if "id" in obj and obj.get("status") == "ok":
                    ids.add(str(obj["id"]))
            except Exception:
                pass
    return ids
