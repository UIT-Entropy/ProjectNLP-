import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scope_ensemble.core import digest, save, read_jsonl, evaluate
from scope_strategies.pipeline import STAGES, prepare, train, verify


class StrategyTests(unittest.TestCase):
    def prepare_run(self, run):
        selection=run.parent/"selection_fixture"
        for key, value in (("deberta",.85),("roberta",.83),("modernbert",.84)):
            save(selection/key/"best_validation.json",{"metrics":{"mean_language_macro_f1":value}})
        prepare(run, "archive", "src/scope_ensemble/config.json", selection)

    def test_splits_and_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run"
            self.prepare_run(run)
            manifest=verify(run)
            self.assertEqual(manifest["key"],"deberta")
            all_test=read_jsonl(run/"test.jsonl")
            self.assertEqual(len(all_test),396)
            for prefix in ("mono", "adapt"):
                combined=[]
                for lang in ("en","it","nl"):
                    stage=run/f"{prefix}_{lang}"
                    rows=read_jsonl(stage/"train.jsonl")
                    self.assertEqual({r["language"] for r in rows},{lang})
                    combined.extend(read_jsonl(stage/"test.jsonl"))
                    cfg=json.loads((stage/"config.json").read_text())
                    if prefix=="adapt":
                        self.assertEqual(cfg["initial_model"],str(run/"multilingual/deberta/best"))
                        self.assertEqual(cfg["learning_rate"],5e-6)
                    else:self.assertNotIn("initial_model",cfg)
                self.assertEqual({r["id"] for r in combined},{r["id"] for r in all_test})

    def test_frozen_data_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run";self.prepare_run(run)
            (run/"mono_en/train.jsonl").write_text("modified")
            with self.assertRaises(ValueError):verify(run)

    def test_full_orchestration_and_validation_selection(self):
        calls=[]
        def fake_train(key, folder, cfg):
            calls.append(folder.name)
            dest=folder/key;dest.mkdir()
            best=dest/"best";best.mkdir()
            (best/"weights.fake").write_text(folder.name)
            for split in ("val","test"):
                rows=read_jsonl(folder/f"{split}.jsonl")
                # multilingual is best on validation; adaptations deliberately worse.
                records=[{"id":r["id"],"language":r["language"],"gold_label":("individual","group")[r["label"]],
                          "p_group":(.9 if r["label"] else .1) if folder.name=="multilingual" else (.1 if r["label"] else .9),
                          "predicted_label":("individual","group")[r["label"] if folder.name=="multilingual" else 1-r["label"]]} for r in rows]
                (dest/f"{split}_predictions.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            files=[best/"weights.fake",dest/"val_predictions.jsonl",dest/"test_predictions.jsonl"]
            save(dest/"completed.json",{"hashes":{str(p):digest(p) for p in files}})
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run";self.prepare_run(run)
            with patch.dict(os.environ,{"SLURM_JOB_ID":"FAKE"}),patch("scope_strategies.engine.train_one",side_effect=fake_train),patch("builtins.print"):
                train(run)
            self.assertEqual(calls,list(STAGES))
            report=json.loads((run/"comparison/metrics.json").read_text())
            self.assertTrue(all(v["strategy"]=="multilingual" for v in report["selected_per_language"].values()))
            self.assertEqual(report["validation_selected_system_test"]["pooled"]["macro_f1"],1)
            for lang in ("en","it","nl"):
                self.assertTrue((run/f"adapt_{lang}/initialization.json").exists())


if __name__=="__main__":unittest.main()
