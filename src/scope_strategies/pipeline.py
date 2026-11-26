"""Frozen seven-stage comparison; no external data, augmentation or test tuning."""
import argparse
import json
import os
from pathlib import Path

from scope_ensemble.core import LANGUAGES, digest, save, load_data, read_jsonl, evaluate, align

STAGES = ("multilingual", "mono_en", "mono_it", "mono_nl", "adapt_en", "adapt_it", "adapt_nl")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")


def source_files():
    return sorted(list(Path("src/scope_strategies").glob("*.py")) + [Path("src/scope_ensemble/core.py"),
                  Path("scripts/run_scope_strategies.sh"), Path("scripts/submit_scope_strategies.sh")])


def prepare(run, data, base_config, selection_run):
    if run.exists():
        raise ValueError(f"Run exists: {run}; check queue before retrying")
    splits, hashes = load_data(data)
    cfg = json.loads(Path(base_config).read_text(encoding="utf-8"))
    scores = {}
    selection_hashes = {}
    for key in cfg["models"]:
        path = selection_run / key / "best_validation.json"
        scores[key] = json.loads(path.read_text())["metrics"]["mean_language_macro_f1"]
        selection_hashes[str(path)] = digest(path)
    key = max(sorted(scores), key=scores.get)
    cfg["models"] = {key: cfg["models"][key]}
    run.mkdir(parents=True)
    save(run/"config.json", cfg)
    save(run/"backbone_selection.json", {"selected":key, "validation_scores":scores,
                                         "criterion":"scope_v1 mean-language validation Macro-F1, no test scores"})
    for split, rows in splits.items():
        write_rows(run/f"{split}.jsonl", rows)
    for stage in STAGES:
        folder = run/stage
        folder.mkdir()
        language = None if stage == "multilingual" else stage.split("_")[1]
        for split, rows in splits.items():
            write_rows(folder/f"{split}.jsonl", [r for r in rows if language is None or r["language"] == language])
        stage_cfg = dict(cfg)
        if stage.startswith("adapt_"):
            stage_cfg.update(learning_rate=5e-6, epochs=3, patience=2,
                             initial_model=str(run/"multilingual"/key/"best"))
        save(folder/"config.json",stage_cfg)
    frozen = list(run.glob("*.json")) + list(run.glob("*.jsonl")) + list(run.glob("*/config.json")) + list(run.glob("*/*.jsonl"))
    save(run/"manifest.json", {"data_hashes":hashes, "source_hashes":{str(p):digest(p) for p in source_files()},
                               "input_hashes":{str(p):digest(p) for p in frozen}, "selection_hashes":selection_hashes,
                               "stages":list(STAGES), "key":key})


def verify(run):
    manifest=json.loads((run/"manifest.json").read_text())
    for name in ("data_hashes","source_hashes","input_hashes","selection_hashes"):
        for path, expected in manifest[name].items():
            if digest(path) != expected:
                raise ValueError(f"Frozen input changed: {path}")
    return manifest


def summarize(run):
    manifest=verify(run)
    key=manifest["key"]
    report={"backbone":key,"threshold":.5,"strategies":{}, "selected_per_language":{},
            "note":"Supervised scope-only, same archive split and seed. Adaptation includes additional training. Test already observed; no test-based selection."}
    rows={s:read_jsonl(run/f"{s}.jsonl") for s in ("val","test")}
    predictions={}
    for strategy in ("multilingual","monolingual","adapted"):
        stages=["multilingual"] if strategy=="multilingual" else [("mono_" if strategy=="monolingual" else "adapt_")+lang for lang in LANGUAGES]
        result={}
        for split in rows:
            records=[]
            for stage in stages:
                done=json.loads((run/stage/key/"completed.json").read_text())
                path=run/stage/key/f"{split}_predictions.jsonl"
                if digest(path) != done["hashes"][str(path)]:
                    raise ValueError(f"Changed prediction: {path}")
                records.extend(read_jsonl(path))
            probabilities=align(rows[split], records)
            result[split]=evaluate(rows[split],probabilities)
            predictions[strategy,split]=records
        report["strategies"][strategy]=result
    # Pick strategy on each language's validation only, THEN report its test predictions.
    chosen_records=[]
    for lang in LANGUAGES:
        choice=max(("multilingual","monolingual","adapted"), key=lambda s:report["strategies"][s]["val"]["per_language"][lang]["macro_f1"])
        report["selected_per_language"][lang]={"strategy":choice,"selection_split":"val",
              "validation_macro_f1":report["strategies"][choice]["val"]["per_language"][lang]["macro_f1"]}
        chosen_records.extend(r for r in predictions[choice,"test"] if r["language"]==lang)
    probabilities=align(rows["test"],chosen_records)
    report["validation_selected_system_test"]=evaluate(rows["test"],probabilities)
    (run/"comparison").mkdir(exist_ok=True)
    write_rows(run/"comparison/selected_test_predictions.jsonl",chosen_records)
    save(run/"comparison/metrics.json",report)
    import csv
    lookups={s:{(r["language"],r["id"]):r for r in predictions[s,"test"]} for s in ("multilingual","monolingual","adapted")}
    with (run/"comparison/cases.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["id","language","gold_scope","title","description","comment","selected_strategy"]
        fields += [s+suffix for s in lookups for suffix in ("_pred","_p_group","_correct")]
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows["test"]:
            gold=("individual","group")[row["label"]]
            case={k:row[k] for k in ("id","language","title","description","comment")}
            case.update(gold_scope=gold,selected_strategy=report["selected_per_language"][row["language"]]["strategy"])
            for strategy,lookup in lookups.items():
                pred=lookup[row["language"],row["id"]]
                case.update({strategy+"_pred":pred["predicted_label"],strategy+"_p_group":pred["p_group"],strategy+"_correct":pred["predicted_label"]==gold})
            writer.writerow(case)
    lines=["# Scope language strategies", "", f"Backbone: {key}; all thresholds fixed at 0.5.", "", "| Strategy | Val mean-language Macro-F1 | Test pooled Macro-F1 | EN | IT | NL |", "|---|---:|---:|---:|---:|---:|"]
    for strategy,result in report["strategies"].items():
        values=[result["val"]["mean_language_macro_f1"],result["test"]["pooled"]["macro_f1"]]+[result["test"]["per_language"][lang]["macro_f1"] for lang in LANGUAGES]
        lines.append("| "+strategy+" | "+" | ".join(f"{v:.2%}" for v in values)+" |")
    lines += ["", "Adapted starts at this run's multilingual best checkpoint; epoch 0 can win. Monolingual starts independently at the same pretrained backbone. Additional adaptation compute differs; this is not a matched-update-budget ablation.", "", "Per-language strategy choices were selected using validation, not these test scores."]
    (run/"comparison/REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


def train(run):
    manifest=verify(run)
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires Slurm")
    from .engine import train_one
    key=manifest["key"]
    for stage in STAGES:
        verify(run)
        folder=run/stage
        cfg=json.loads((folder/"config.json").read_text())
        if stage.startswith("adapt_"):
            parent_done=json.loads((run/"multilingual"/key/"completed.json").read_text())
            parent_hashes={p:h for p,h in parent_done["hashes"].items() if "best" in Path(p).parts}
            if not parent_hashes:
                raise ValueError("Missing multilingual checkpoint provenance")
            for path,expected in parent_hashes.items():
                if digest(path)!=expected:raise ValueError(f"Parent checkpoint changed: {path}")
            provenance=folder/"initialization.json"
            if provenance.exists() and json.loads(provenance.read_text()) != parent_hashes:
                raise ValueError("Adaptation initialization changed")
            save(provenance,parent_hashes)
        print(f"[stage] START {stage} backbone={key}",flush=True)
        train_one(key,folder,cfg)
        print(f"[stage] END {stage}",flush=True)
    summarize(run)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","verify","train","summarize"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--data",default="archive")
    p.add_argument("--config",default="src/scope_ensemble/config.json")
    p.add_argument("--selection-run",type=Path,default=Path("runs/scope_ensemble/scope_v1"))
    a=p.parse_args()
    if a.action=="prepare":prepare(a.run,a.data,a.config,a.selection_run)
    elif a.action=="verify":verify(a.run);print("[verify] PASS")
    elif a.action=="summarize":summarize(a.run)
    else:train(a.run)
