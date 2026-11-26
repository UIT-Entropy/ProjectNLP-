import copy
import json
import tempfile
import unittest
from pathlib import Path

from scope_ensemble.core import align, evaluate, load_data, select_vote
from scope_ensemble.train import encode_rows


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        ids = list(text.encode("utf-8"))
        return [999]+ids+[998] if add_special_tokens else ids
    def num_special_tokens_to_add(self, pair=False):
        return 2
    def prepare_for_model(self, ids, **kwargs):
        return {"input_ids": [999]+ids+[998], "attention_mask": [1]*(len(ids)+2)}


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": str(i), "language": lang, "label": label} for i, (lang, label) in enumerate((lang, label) for lang in ("en", "it", "nl") for label in (0, 1))]

    def test_metrics_and_majority_baseline(self):
        result = evaluate(self.rows, [0, 1]*3)
        self.assertEqual(result["mean_language_macro_f1"], 1)
        majority = evaluate(self.rows, [1]*6)
        self.assertAlmostEqual(majority["pooled"]["macro_f1"], 1/3)
        self.assertEqual(majority["pooled"]["accuracy"], .5)

    def test_vote_selects_validation_signal(self):
        good, bad = [0, 1]*3, [1, 0]*3
        chosen = select_vote(self.rows, [good, bad, bad], steps=2, thresholds=(.5,))
        self.assertEqual(chosen["validation_metrics"]["mean_language_macro_f1"], 1)
        self.assertGreater(chosen["weights"]["deberta"], .5)

    def test_alignment_by_id_not_file_order(self):
        pred = [{"id": r["id"], "language": r["language"], "gold_label": ("individual", "group")[r["label"]], "p_group": r["label"]} for r in reversed(self.rows)]
        self.assertEqual(align(self.rows, pred), [0, 1]*3)
        with self.assertRaises(ValueError):
            align(self.rows, pred+pred[:1])
        pred[0]["p_group"] = float("nan")
        with self.assertRaises(ValueError):
            align(self.rows, pred)

    def test_full_comment_window_coverage_and_unit_sample_weight(self):
        cfg = {"max_length": 100, "title_tokens": 8, "description_tokens": 8, "comment_overlap": 5}
        row = {"comment": "abcdefghijklmnopqrstuvwxyz"*10, "title": "longtitle"*10, "description": "longdescription"*20, "label": 1}
        items, stats = encode_rows([row], Tokenizer(), cfg)
        self.assertGreater(len(items), 1)
        self.assertAlmostEqual(sum(x["weight"] for x in items), 1)
        self.assertTrue(all(len(x["encoding"]["input_ids"]) <= 100 for x in items))
        marker_length = len("COMMENT:\n")
        context_length = len("\nTITLE:\n")+8+len("\nDESCRIPTION:\n")+8
        recovered = []
        for i, item in enumerate(items):
            window = item["encoding"]["input_ids"][1+marker_length:-1-context_length]
            recovered.extend(window if i == 0 else window[5:])
        self.assertEqual(bytes(recovered).decode(), row["comment"])
        self.assertEqual(stats["descriptions_truncated"], 1)

    def test_archive_and_gold_is_not_in_input_text(self):
        splits, hashes = load_data("archive")
        self.assertEqual(len(hashes), 9)
        self.assertEqual(len(splits["test"]), 396)
        for rows in splits.values():
            for row in rows:
                self.assertEqual(set(row), {"id", "language", "label", "title", "description", "comment"})
        # Only these three fields enter tokenization; changing gold/ID has no effect.
        cfg = {"max_length": 512, "title_tokens": 64, "description_tokens": 96, "comment_overlap": 64}
        row = splits["test"][0]
        altered = dict(row, label=1-row["label"], id="other")
        a = encode_rows([row], Tokenizer(), cfg)[0]
        b = encode_rows([altered], Tokenizer(), cfg)[0]
        self.assertEqual([x["encoding"] for x in a], [x["encoding"] for x in b])

    def test_vote_test_gold_not_used_for_selection(self):
        # Synthetic full artifact workflow; test-label changes cannot change selected weights.
        from scope_ensemble import vote
        from unittest.mock import patch
        from scope_ensemble.core import save, digest
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for split in ("train", "val", "test"):
                (run/f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in self.rows), encoding="utf-8")
            for key in ("deberta", "roberta", "modernbert"):
                folder = run/key
                folder.mkdir()
                files = []
                for split in ("val", "test"):
                    path = folder/f"{split}_predictions.jsonl"
                    path.write_text("\n".join(json.dumps({"id": r["id"], "language": r["language"], "gold_label": ("individual", "group")[r["label"]], "p_group": r["label"]*.8+.1}) for r in self.rows), encoding="utf-8")
                    files.append(path)
                save(folder/"completed.json", {"hashes": {str(p): digest(p) for p in files}})
            with patch.object(vote, "verify", return_value={"weight_grid_steps": 2, "thresholds": [.4, .5, .6], "objective": "mean_language_macro_f1"}), patch("builtins.print"):
                vote.run_vote(run)
            selected = json.loads((run/"ensemble/selection.json").read_text())
            self.assertEqual(selected["selection_split"], "val")
            self.assertEqual(selected["threshold"], .5)
            metrics = json.loads((run/"ensemble/metrics.json").read_text())
            self.assertEqual(metrics["optimized_soft_vote"]["pooled"]["macro_f1"], 1)
            changed = [dict(r, label=1-r["label"]) for r in self.rows]
            (run/"test.jsonl").write_text("\n".join(json.dumps(r) for r in changed), encoding="utf-8")
            for key in ("deberta", "roberta", "modernbert"):
                path = run/key/"test_predictions.jsonl"
                data = [json.loads(x) for x in path.read_text().splitlines()]
                for pred in data:
                    pred["gold_label"] = "group" if pred["gold_label"] == "individual" else "individual"
                path.write_text("\n".join(json.dumps(r) for r in data), encoding="utf-8")
                completed = json.loads((run/key/"completed.json").read_text())
                completed["hashes"][str(path)] = digest(path)
                save(run/key/"completed.json", completed)
            with patch.object(vote, "verify", return_value={"weight_grid_steps": 2, "thresholds": [.4, .5, .6], "objective": "mean_language_macro_f1"}), patch("builtins.print"):
                vote.run_vote(run)
            self.assertEqual(json.loads((run/"ensemble/selection.json").read_text()), selected)
            self.assertEqual(json.loads((run/"ensemble/metrics.json").read_text())["optimized_soft_vote"]["pooled"]["macro_f1"], 0)


if __name__ == "__main__":
    unittest.main()
