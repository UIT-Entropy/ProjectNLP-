"""Train one controlled language-strategy stage; GPU execution through Slurm."""
import argparse
import gc
import json
import math
import os
import random
from pathlib import Path

from scope_ensemble.core import LABELS, MODEL_KEYS, digest, evaluate, read_jsonl, save, verify


def encode_rows(rows, tokenizer, cfg):
    """Window the entire comment; reserve bounded title/description context."""
    features, stats = [], {"comments_windowed": 0, "titles_truncated": 0, "descriptions_truncated": 0}
    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False)
    # Generic PreTrainedTokenizerFast (mmBERT) applies its template in encode(),
    # but its Python prepare_for_model() may omit the backend's BOS/EOS template.
    # Derive the single-sequence wrapper from the real tokenizer instead.
    probe = tokens("scope")
    wrapped = tokenizer.encode("scope", add_special_tokens=True)
    positions = [i for i in range(len(wrapped)-len(probe)+1) if wrapped[i:i+len(probe)] == probe]
    if not probe or len(positions) != 1:
        raise ValueError("Cannot determine tokenizer single-sequence special-token template")
    position = positions[0]
    before, after = wrapped[:position], wrapped[position+len(probe):]
    prefix, title_marker, desc_marker = tokens("COMMENT:\n"), tokens("\nTITLE:\n"), tokens("\nDESCRIPTION:\n")
    special = len(before)+len(after)
    if special != tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError("Unexpected tokenizer special-token template")
    for index, row in enumerate(rows):
        title, desc, comment = tokens(row["title"]), tokens(row["description"]), tokens(row["comment"])
        stats["titles_truncated"] += int(len(title) > cfg["title_tokens"])
        stats["descriptions_truncated"] += int(len(desc) > cfg["description_tokens"])
        context = title_marker + title[:cfg["title_tokens"]] + desc_marker + desc[:cfg["description_tokens"]]
        budget = cfg["max_length"] - len(prefix) - len(context) - special
        if budget <= cfg["comment_overlap"]:
            raise ValueError("Comment token budget must exceed overlap")
        windows = []
        start = 0
        while True:
            windows.append(comment[start:start+budget])
            if start + budget >= len(comment):
                break
            start += budget - cfg["comment_overlap"]
        stats["comments_windowed"] += int(len(windows) > 1)
        for window in windows:
            ids = before + prefix + window + context + after
            encoding = {"input_ids": ids, "attention_mask": [1]*len(ids)}
            if len(encoding["input_ids"]) > cfg["max_length"]:
                raise ValueError("Unexpected token budget overflow")
            features.append({"encoding": encoding, "row": index, "label": row["label"], "weight": 1/len(windows)})
    stats["rows"], stats["windows"] = len(rows), len(features)
    return features, stats


def prediction_records(rows, probs):
    return [{"id": r["id"], "language": r["language"], "gold_label": LABELS[r["label"]],
             "p_individual": 1-p, "p_group": p, "predicted_label": LABELS[int(p >= .5)]}
            for r, p in zip(rows, probs)]


def write_predictions(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    tmp.replace(path)


def train_one(key, run, cfg):
    # Imports stay lazy so data preparation/tests do not require working GPU DLLs.
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; submit through scripts/submit_scope_ensemble.sh")
    folder = run / key
    folder.mkdir(exist_ok=True)
    done_path = folder / "completed.json"
    if done_path.exists():
        done = json.loads(done_path.read_text())
        for path, expected in done["hashes"].items():
            if digest(path) != expected:
                raise ValueError(f"Completed artifact changed: {path}")
        print(f"[resume] {key} already completed", flush=True)
        return
    import platform
    import transformers
    save(folder / "environment.json", {"python": platform.python_version(), "torch": torch.__version__,
                                       "transformers": transformers.__version__, "numpy": np.__version__,
                                       "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                                       "cache": os.environ.get("HF_HUB_CACHE"), "config": cfg})
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    spec = cfg["models"][key]
    cache = os.environ["HF_HUB_CACHE"]
    print(f"[model] {key}: {spec} cache={cache}", flush=True)
    # mDeBERTa slow SentencePiece preserves byte fallback for uncommon characters.
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"], cache_dir=cache, use_fast=key != "deberta")
    model_config = AutoConfig.from_pretrained(spec["id"], revision=spec["revision"], cache_dir=cache)
    model_config.num_labels = 2
    model_config.id2label = dict(enumerate(LABELS))
    model_config.label2id = {name: i for i, name in enumerate(LABELS)}
    # ModernBERT's optional torch.compile path is unnecessary for these small runs.
    if model_config.model_type == "modernbert":
        model_config.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(cfg.get("initial_model") or spec["id"], revision=None if cfg.get("initial_model") else spec["revision"],
                cache_dir=cache, config=model_config, attn_implementation="eager")
    model.gradient_checkpointing_enable()
    model.to("cuda")
    splits = {s: read_jsonl(run / f"{s}.jsonl") for s in ("train", "val", "test")}
    encoded, stats = {}, {}
    for split, rows in splits.items():
        encoded[split], stats[split] = encode_rows(rows, tokenizer, cfg)
    save(folder / "tokenization.json", stats)
    def collate(items):
        batch = tokenizer.pad([x["encoding"] for x in items], padding=True, return_tensors="pt")
        batch = {k: v.to("cuda") for k, v in batch.items()}
        return batch, torch.tensor([x["label"] for x in items], device="cuda"), [x["row"] for x in items], torch.tensor([x["weight"] for x in items], device="cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    def infer(split):
        model.eval()
        sums, counts = [0.]*len(splits[split]), [0]*len(splits[split])
        loader = DataLoader(encoded[split], batch_size=cfg["batch_size"], collate_fn=collate, shuffle=False)
        with torch.inference_mode():
            for batch, _, indices, _ in loader:
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = model(**batch).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
                for index, prob in zip(indices, probs):
                    sums[index] += prob
                    counts[index] += 1
        return [total/count for total, count in zip(sums, counts)]
    parameters = list(model.named_parameters())
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in parameters if p.requires_grad and p.ndim > 1], "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in parameters if p.requires_grad and p.ndim <= 1], "weight_decay": 0.}
    ], lr=cfg["learning_rate"])
    batches = math.ceil(len(encoded["train"])/cfg["batch_size"])
    steps_per_epoch = math.ceil(batches/cfg["gradient_accumulation"])
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*cfg["warmup_fraction"]), total_steps)
    counts = [sum(r["label"] == k for r in splits["train"]) for k in range(2)]
    class_weights = torch.tensor([len(splits["train"])/(2*n) for n in counts], device="cuda")
    best, stale, first_epoch, history = -1., 0, 0, []
    last_path = folder / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)  # own trusted local checkpoint
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        first_epoch, best, stale, history = checkpoint["next_epoch"], checkpoint["best"], checkpoint["stale"], checkpoint["history"]
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        del checkpoint
        print(f"[resume] {key} epoch {first_epoch+1}", flush=True)
    if cfg.get("initial_model") and not last_path.exists():
        metrics = evaluate(splits["val"], infer("val"))
        best = metrics["mean_language_macro_f1"]
        best_dir = folder / "best"
        model.save_pretrained(best_dir, safe_serialization=True)
        tokenizer.save_pretrained(best_dir)
        save(folder / "best_validation.json", {"epoch": 0, "metrics": metrics})
        history.append({"epoch": 0, "validation": metrics, "note": "Unadapted multilingual checkpoint"})
        print(f"[validation] {key} epoch=0 mean_language_macro_f1={best:.5f}", flush=True)
    for epoch in range(first_epoch, cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        generator = torch.Generator().manual_seed(seed+epoch)
        loader = DataLoader(encoded["train"], batch_size=cfg["batch_size"], shuffle=True, generator=generator, collate_fn=collate)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.
        for step, (batch, labels, _, weights) in enumerate(loader):
            # Normalize by actual accumulation group size, including the final partial group.
            group_start = (step // cfg["gradient_accumulation"]) * cfg["gradient_accumulation"]
            accumulation = min(cfg["gradient_accumulation"], len(loader)-group_start)
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(**batch).logits
                loss = (F.cross_entropy(logits.float(), labels, weight=class_weights, reduction="none") * weights).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss: {key} epoch {epoch+1}")
            loss_total += loss.item()
            scaler.scale(loss/accumulation).backward()
            if (step+1) % cfg["gradient_accumulation"] == 0 or step+1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step+1) % 50 == 0:
                print(f"[train] {key} epoch={epoch+1} batch={step+1}/{len(loader)} loss={loss.item():.4f}", flush=True)
        probs = infer("val")
        metrics = evaluate(splits["val"], probs)
        objective = metrics["mean_language_macro_f1"]
        history.append({"epoch": epoch+1, "train_loss": loss_total/len(loader), "validation": metrics})
        print(f"[validation] {key} epoch={epoch+1} mean_language_macro_f1={objective:.5f}", flush=True)
        if objective > best:
            best, stale = objective, 0
            best_dir = folder / "best"
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
            save(folder / "best_validation.json", {"epoch": epoch+1, "metrics": metrics})
        else:
            stale += 1
        # Atomic epoch boundary checkpoint: an interrupted epoch restarts from its beginning.
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "scaler": scaler.state_dict(), "next_epoch": epoch+1, "best": best, "stale": stale, "history": history,
                      "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all()}
        torch.save(checkpoint, folder / "last.pt.tmp")
        (folder / "last.pt.tmp").replace(last_path)
        del checkpoint
        save(folder / "history.json", history)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(folder / "best", attn_implementation="eager").to("cuda")
    metrics_report = {}
    for split in ("val", "test"):
        probs = infer(split)
        write_predictions(folder / f"{split}_predictions.jsonl", prediction_records(splits[split], probs))
        metrics_report[split] = evaluate(splits[split], probs)
    save(folder / "metrics.json", metrics_report)
    files = [folder / "val_predictions.jsonl", folder / "test_predictions.jsonl", folder / "metrics.json", folder / "best_validation.json"] + list((folder / "best").glob("*"))
    save(done_path, {"model": spec, "hashes": {str(p): digest(p) for p in files if p.is_file()}})
    del model
    gc.collect()
    torch.cuda.empty_cache()

