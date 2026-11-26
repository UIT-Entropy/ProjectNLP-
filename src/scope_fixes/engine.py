"""Train one controlled language-strategy stage; GPU execution through Slurm."""
import argparse
import gc
import json
import math
import os
import random
from pathlib import Path

from scope_ensemble.core import LABELS, MODEL_KEYS, digest, evaluate, read_jsonl, save, verify
from scope_trials.logic import add_replay, supervised_contrastive, attach_evidence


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
        if cfg.get("comment_only"):
            row=dict(row,title="",description="")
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
    pair_lookup={}
    for feature in encoded["train"]:
        pair_lookup.setdefault(splits["train"][feature["row"]]["id"],[]).append(feature)
    reviewed_pairs=cfg.get("reviewed_pairs",[])
    encoded["train"] = add_replay(encoded["train"], splits["train"], cfg)
    if cfg.get("evidence_file"):
        attach_evidence(encoded["train"], cfg["evidence_file"])
    aux_head = torch.nn.Linear(model.config.hidden_size,2).to("cuda") if cfg.get("evidence_file") else None
    def collate(items):
        batch = tokenizer.pad([x["encoding"] for x in items], padding=True, return_tensors="pt")
        batch = {k: v.to("cuda") for k, v in batch.items()}
        if aux_head is not None:
            batch["aux_labels"] = torch.tensor([x.get("aux_labels",[-100]*len(x["encoding"]["input_ids"])) + [-100]*(batch["input_ids"].shape[1]-len(x["encoding"]["input_ids"])) for x in items],device="cuda")
        return batch, torch.tensor([x["label"] for x in items], device="cuda"), [x["row"] for x in items], torch.tensor([x["weight"] for x in items], device="cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    def infer(split):
        model.eval()
        sums, counts = [0.]*len(splits[split]), [0]*len(splits[split])
        loader = DataLoader(encoded[split], batch_size=1, collate_fn=collate, shuffle=False)
        with torch.inference_mode():
            for batch, _, indices, _ in loader:
                batch.pop("aux_labels", None)
                logits = model(**batch).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
                for index, prob in zip(indices, probs):
                    sums[index] += prob
                    counts[index] += 1
        return [total/count for total, count in zip(sums, counts)]
    parameters = list(model.named_parameters())
    if aux_head is not None:
        parameters += [("aux_"+n,p) for n,p in aux_head.named_parameters()]
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in parameters if p.requires_grad and p.ndim > 1], "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in parameters if p.requires_grad and p.ndim <= 1], "weight_decay": 0.}
    ], lr=cfg["learning_rate"])
    batches = math.ceil(len(encoded["train"])/cfg["batch_size"])
    steps_per_epoch = cfg.get("updates_per_epoch") or math.ceil(batches/cfg["gradient_accumulation"])
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*cfg["warmup_fraction"]), total_steps)
    counts = [sum(r["label"] == k for r in splits["train"]) for k in range(2)]
    power = cfg.get("class_weight_power", 1.0)
    if not 0 <= power <= 1:
        raise ValueError("class_weight_power must be between zero and one")
    class_weights = torch.tensor([(len(splits["train"])/(2*n)) ** power for n in counts], device="cuda")
    class_weights = class_weights / class_weights.mean()
    # Preserve the original weighted-loss scale for the matched control.
    if power == 1:
        class_weights = torch.tensor([len(splits["train"])/(2*n) for n in counts], device="cuda")
    save(folder / "loss_policy.json", {"counts": counts, "power": power, "weights": class_weights.tolist()})
    best, stale, first_epoch, history = -1., 0, 0, []
    last_path = folder / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)  # own trusted local checkpoint
        model.load_state_dict(checkpoint["model"])
        if aux_head is not None: aux_head.load_state_dict(checkpoint["aux_head"])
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
        best = metrics["per_language"][cfg["validation_language"]]["macro_f1"] if cfg.get("validation_language") else metrics["mean_language_macro_f1"]
        best_dir = folder / "best"
        model.save_pretrained(best_dir, safe_serialization=True)
        tokenizer.save_pretrained(best_dir)
        if aux_head is not None: torch.save(aux_head.state_dict(), best_dir/"aux_head.pt")
        save(folder / "best_validation.json", {"epoch": 0, "metrics": metrics})
        history.append({"epoch": 0, "validation": metrics, "note": "Unadapted multilingual checkpoint"})
        print(f"[validation] {key} epoch=0 mean_language_macro_f1={best:.5f}", flush=True)
    for epoch in range(first_epoch, cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        generator = torch.Generator().manual_seed(seed+epoch)
        training = encoded["train"]
        if cfg.get("updates_per_epoch"):
            required = cfg["updates_per_epoch"]*cfg["gradient_accumulation"]*cfg["batch_size"]
            order=[]
            while len(order)<required:
                order.extend(torch.randperm(len(training),generator=generator).tolist())
            training=[training[i] for i in order[:required]]
        loader = DataLoader(training, batch_size=cfg["batch_size"], shuffle=True, generator=generator, collate_fn=collate)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.
        for step, (batch, labels, _, weights) in enumerate(loader):
            # Normalize by actual accumulation group size, including the final partial group.
            group_start = (step // cfg["gradient_accumulation"]) * cfg["gradient_accumulation"]
            accumulation = min(cfg["gradient_accumulation"], len(loader)-group_start)
            with torch.autocast("cuda", dtype=amp_dtype):
                aux_labels=batch.pop("aux_labels",None)
                outputs = model(**batch,output_hidden_states=bool(cfg.get("contrastive_lambda") or aux_head is not None))
                logits = outputs.logits
                loss = (F.cross_entropy(logits.float(), labels, weight=class_weights, reduction="none") * weights).mean()
                if cfg.get("contrastive_lambda"):
                    loss = loss + cfg["contrastive_lambda"]*supervised_contrastive(outputs.hidden_states[-1][:,0].float(),labels)
                if aux_head is not None and (aux_labels != -100).any():
                    cue_logits=aux_head(outputs.hidden_states[-1].float())
                    loss = loss + .1*F.cross_entropy(cue_logits.reshape(-1,2),aux_labels.reshape(-1),ignore_index=-100)
            if reviewed_pairs:
                pair=reviewed_pairs[step % len(reviewed_pairs)]
                left=pair_lookup[pair["individual_id"]];right=pair_lookup[pair["group_id"]]
                pair_batch=tokenizer.pad([x["encoding"] for x in left+right],padding=True,return_tensors="pt")
                pair_batch={k:v.to("cuda") for k,v in pair_batch.items()}
                with torch.autocast("cuda",dtype=amp_dtype):
                    pair_logits=model(**pair_batch).logits.float()
                    z=pair_logits[:,1]-pair_logits[:,0]
                    gap=z[len(left):].mean()-z[:len(left)].mean()
                    loss=loss+.1*F.softplus(1.-gap)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss: {key} epoch {epoch+1}")
            loss_total += loss.item()
            scaler.scale(loss/accumulation).backward()
            if (step+1) % cfg["gradient_accumulation"] == 0 or step+1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for _,p in parameters], 1.)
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
        objective = metrics["per_language"][cfg["validation_language"]]["macro_f1"] if cfg.get("validation_language") else metrics["mean_language_macro_f1"]
        train_metrics = evaluate(splits["train"], infer("train")) if cfg.get("diagnose_train") else None
        history.append({"epoch": epoch+1, "train_loss": loss_total/len(loader), "train_metrics": train_metrics, "validation": metrics})
        print(f"[validation] {key} epoch={epoch+1} selection_score={objective:.5f}", flush=True)
        if cfg.get("select_last") or objective > best:
            best, stale = objective, 0
            best_dir = folder / "best"
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
            if aux_head is not None: torch.save(aux_head.state_dict(), best_dir/"aux_head.pt")
            save(folder / "best_validation.json", {"epoch": epoch+1, "metrics": metrics})
        else:
            stale += 1
        # Atomic epoch boundary checkpoint: an interrupted epoch restarts from its beginning.
        checkpoint = {"model": model.state_dict(), "aux_head":aux_head.state_dict() if aux_head is not None else None, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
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

