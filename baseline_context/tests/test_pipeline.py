import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from baseline_context import graph_builder as builder, Reasoning as reasoning, evaluate
from baseline_context.schema import validate_graph, video_key, selected_data, context_fields


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.fields = {"title": "Alice speaks", "description": "Alice is lesbian."}
        self.graph = {"objects": [{"id": "V_O1", "text": "Alice", "kind": "PERSON",
                                  "mentions": [{"source": "description", "span": "Alice", "start": 0, "end": 5}]}],
                      "facts": [{"id": "V_F1", "proposition": "Alice is lesbian.", "source": "description",
                                 "evidence_span": "Alice is lesbian.", "evidence_start": 0, "evidence_end": 17,
                                 "participants": [{"object_id": "V_O1", "role": "referent"}],
                                 "attribution": "stated by the description", "polarity": "affirmed"}],
                      "alias_edges": []}
        self.pred = {"target": "individual_l", "evidence_fact_ids": ["V_F1"], "explanation": "Alice is attacked."}

    def run_cli(self, module, args, outputs):
        with patch.object(sys, "argv", [module.__name__, *args]), \
             patch.object(module, "seed_model"), patch.object(module, "load_model", return_value=(None, None)), \
             patch.object(module, "generate_text", side_effect=[json.dumps(out) for out in outputs]) as generate:
            module.main()
            return generate.call_args_list

    def test_offsets_repair_and_empty_participants(self):
        graph = copy.deepcopy(self.graph)
        graph["objects"][0]["mentions"][0].update(start=99, end=100)
        graph["facts"][0].update(evidence_start=-1, evidence_end=0, participants=[])
        cleaned, diagnostics = validate_graph(graph, self.fields)
        self.assertEqual(len(diagnostics), 2)
        self.assertEqual(cleaned["facts"][0]["participants"], [])
        for fact in cleaned["facts"]:
            self.assertEqual(self.fields[fact["source"]][fact["evidence_start"]:fact["evidence_end"]], fact["evidence_span"])

    def test_ambiguous_offsets_comment_source_and_dangling_participant_rejected(self):
        graph = copy.deepcopy(self.graph)
        graph["objects"][0]["mentions"][0].update(start=-1, end=0)
        with self.assertRaises(ValueError):
            validate_graph(graph, {**self.fields, "description": "Alice Alice is lesbian."})
        for modification in ("source", "participant"):
            graph = copy.deepcopy(self.graph)
            if modification == "source":
                graph["facts"][0]["source"] = "comment"
            else:
                graph["facts"][0]["participants"][0]["object_id"] = "missing"
            with self.assertRaises(ValueError):
                validate_graph(graph, self.fields)

    def test_empty_input_and_exact_duplicate_fact(self):
        empty = {"objects": [], "facts": [], "alias_edges": []}
        validate_graph(empty, {"title": "", "description": ""})
        with self.assertRaises(ValueError):
            validate_graph(empty, self.fields)
        object_only = {**copy.deepcopy(self.graph), "facts": []}
        retained, diagnostics = validate_graph(object_only, self.fields)
        self.assertEqual(len(retained["objects"]), 1)
        self.assertEqual(diagnostics[0]["kind"], "object_only_graph")
        graph = copy.deepcopy(self.graph)
        graph["facts"].append({**copy.deepcopy(graph["facts"][0]), "id": "V_F2"})
        cleaned, diagnostics = validate_graph(graph, self.fields)
        self.assertEqual(len(cleaned["facts"]), 1)
        self.assertEqual(diagnostics[0]["kind"], "duplicate_fact_removed")

    def test_context_identity_and_prompt_boundaries(self):
        self.assertEqual(video_key(self.fields), video_key(dict(reversed(list(self.fields.items())))))
        self.assertNotEqual(video_key(self.fields), video_key({**self.fields, "title": self.fields["title"] + " "}))
        row = pd.Series({**self.fields, "comment": "SECRET_COMMENT", "target": "SECRET_GOLD"})
        prompt = builder.build_user_prompt(context_fields(row))
        self.assertNotIn("SECRET", prompt)
        self.assertEqual(context_fields(row), self.fields)
        prompt = reasoning.build_user_prompt("ORIGINAL_COMMENT", self.graph, self.fields, "graph")
        self.assertIn("ORIGINAL_COMMENT", prompt)
        self.assertNotIn("SECRET_GOLD", prompt)
        with self.assertRaises(ValueError):
            reasoning.validate_prediction({**self.pred, "target": "none"}, self.graph)
        reasoning.validate_prediction({**self.pred, "evidence_fact_ids": []}, None)

    def test_shared_graph_saved_predictions_resume_and_full_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, graphs, preds = [root / name for name in ("StereoQueerEval_EN_test.tsv", "graphs.jsonl", "preds.jsonl")]
            pd.DataFrame([{"StereoQueerEval_id": "a", **self.fields, "comment": "COMMENT_A", "stereotype": "yes", "target": "individual_l"},
                          {"StereoQueerEval_id": "b", **self.fields, "comment": "COMMENT_B", "stereotype": "yes", "target": "group_g"},
                          {"StereoQueerEval_id": "skip", **self.fields, "comment": "SKIP", "stereotype": "no", "target": "group_g"}]).to_csv(data, sep="\t", index=False)
            build_args = ["--input", str(data), "--output", str(graphs)]
            calls = self.run_cli(builder, build_args, [self.graph])
            self.assertEqual(len(calls), 1)
            self.assertNotIn("COMMENT", calls[0].args[2])
            saved = json.loads(graphs.read_text(encoding="utf-8"))
            self.assertEqual(saved["video_key"], video_key(self.fields))
            args = ["--input", str(graphs), "--data", str(data), "--output", str(preds), "--limit", "1"]
            calls = self.run_cli(reasoning, args, [self.pred])
            self.assertIn("COMMENT_A", calls[0].args[2])
            record = json.loads(preds.read_text(encoding="utf-8"))
            self.assertTrue(record["correct"])
            self.assertEqual(record["context_mode"], "graph")
            self.assertEqual(record["graph"], self.graph)
            with patch.object(sys, "argv", ["test", *build_args]), patch.object(builder, "load_model") as load:
                builder.main()
                load.assert_not_called()
            evaluation_args = ["--data", str(data), "--graphs", str(graphs), "--predictions", str(preds), "--output-dir", str(root / "metrics")]
            with patch.object(sys, "argv", ["test", *evaluation_args]):
                evaluate.main()
            metrics = json.loads((root / "metrics/metrics.json").read_text())
            self.assertEqual(metrics["n_selected"], 2)
            self.assertEqual(metrics["n_unique_contexts"], 1)
            self.assertEqual(metrics["metrics_full_test"]["target_exact_match"], 0.5)
            # Changed comment under the same ID must not reuse its prediction.
            rows = pd.read_csv(data, sep="\t")
            rows.loc[0, "comment"] = "CHANGED"
            rows.to_csv(data, sep="\t", index=False)
            with self.assertRaises(ValueError):
                self.run_cli(reasoning, args, [])

    def test_irreparable_graph_and_flagged_raw_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, graphs, preds = [root / n for n in ("StereoQueerEval_EN_test.tsv", "graphs.jsonl", "preds.jsonl")]
            pd.DataFrame([{"StereoQueerEval_id": "a", **self.fields, "comment": "ATTACK", "stereotype": "yes", "target": "individual_l"}]).to_csv(data, sep="\t", index=False)
            self.run_cli(builder, ["--input", str(data), "--output", str(graphs)], [{}, {}])
            saved = json.loads(graphs.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(len(saved["attempts"]), 2)
            args = ["--input", str(graphs), "--data", str(data), "--output", str(preds)]
            args += ["--failure-policy", "raw"]
            calls = self.run_cli(reasoning, args, [{**self.pred, "evidence_fact_ids": []}])
            self.assertIn("raw_fallback", calls[0].args[2])
            record = json.loads(preds.read_text(encoding="utf-8"))
            self.assertEqual(record["context_mode"], "raw_fallback")
            self.assertIsNotNone(record["context_error"])
            self.assertIsNone(record["graph"])
            self.assertEqual(record["context_graph_status"], "failed")
            args += ["--no-resume", "--failure-policy", "error"]
            calls = self.run_cli(reasoning, args, [])
            self.assertEqual(calls, [])
            self.assertEqual(json.loads(preds.read_text(encoding="utf-8"))["status"], "failed")


if __name__ == "__main__":
    unittest.main()
