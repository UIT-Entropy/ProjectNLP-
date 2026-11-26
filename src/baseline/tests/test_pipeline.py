import copy
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
from baseline import graph_builder as gb, Reasoning as reasoning, runtime
from baseline.evaluate import evaluate, read_records


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.fields = {"description": "Alice is lesbian.", "comment": "Alice is immoral."}
        self.graph = {"nodes": [{"id": "N1", "text": "Alice"}, {"id": "N2", "text": "immoral"}],
                      "edges": [{"id": "R1", "source": "N1", "target": "N2",
                                 "relation": "is", "field": "comment"}]}
        self.pred = {"target": "individual_l", "evidence_edge_ids": ["R1"], "explanation": "Alice is attacked."}

    def test_cache_for_model_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = str((Path(folder) / "hub").resolve())
            libraries = MagicMock()
            libraries.torch.cuda.is_available.return_value = True
            with patch.dict(os.environ, {"HF_HOME": folder, "HF_HUB_CACHE": cache}), \
                 patch.object(runtime, "inference_libraries", return_value=libraries), \
                 patch.object(runtime, "get_compute_dtype", return_value="float16"):
                runtime.load_model("Qwen/Qwen2.5-14B-Instruct", "bf16")
                self.assertEqual(libraries.AutoTokenizer.from_pretrained.call_args.kwargs["cache_dir"], cache)
                self.assertEqual(libraries.AutoModelForCausalLM.from_pretrained.call_args.kwargs["cache_dir"], cache)
                self.assertTrue(Path(cache).is_dir())

    def test_only_en_test_in_folder_zip_or_explicit_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("StereoQueerEval_EN_test.tsv", "StereoQueerEval_EN_train.tsv", "StereoQueerEval_IT_test.tsv"):
                pd.DataFrame([{"name": name}]).to_csv(root / name, sep="\t", index=False)
            self.assertEqual(runtime.load_table(str(root)).iloc[0]["name"], "StereoQueerEval_EN_test.tsv")
            with zipfile.ZipFile(root / "archive.zip", "w") as archive:
                for path in root.glob("*.tsv"):
                    archive.write(path, "nested/" + path.name)
            self.assertEqual(runtime.load_table(str(root / "archive.zip")).iloc[0]["name"], "StereoQueerEval_EN_test.tsv")
            with self.assertRaises(ValueError):
                runtime.load_table(str(root / "StereoQueerEval_EN_train.tsv"))

    def test_schema_rejects_hypergraph_dangling_edges_and_unknown_fields(self):
        self.assertEqual(gb.validate_graph(self.graph, self.fields), self.graph)
        bad = copy.deepcopy(self.graph)
        bad["edges"][0]["target"] = "missing"
        for candidate in (bad, {"objects": [], "facts": []}):
            with self.assertRaises(ValueError):
                gb.validate_graph(candidate, self.fields)
        with self.assertRaises(ValueError):
            gb.validate_graph(self.graph, {"description": "text"})

    def test_reasoning_labels_evidence_and_no_raw_text_leak(self):
        labels = reasoning.target_vocabulary()
        self.assertNotIn("none", labels)
        reasoning.validate_prediction(self.pred, self.graph, labels)
        for change in ({"target": "none"}, {"target": "individual_"}, {"evidence_edge_ids": ["missing"]}):
            with self.assertRaises(ValueError):
                reasoning.validate_prediction({**self.pred, **change}, self.graph, labels)
        graph = {**self.graph, "gold_target": "SECRET_GOLD", "input_fields": "SECRET_RAW"}
        prompt = reasoning.build_user_prompt(graph)
        self.assertNotIn("SECRET", prompt)
        self.assertNotIn("individual_l", gb.build_user_prompt("secret_id", pd.Series({**self.fields, "target": "individual_l"}), list(self.fields)))

    def run_cli(self, module, argv, output):
        with patch.object(sys, "argv", [module.__name__, *argv]), \
             patch.object(module, "load_model", return_value=(None, None)), \
             patch.object(module, "seed_model"), \
             patch.object(module, "generate_text", return_value=json.dumps(output)):
            module.main()

    def test_saved_graph_predictions_filter_before_limit_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, graphs, preds = [root / n for n in ("StereoQueerEval_EN_test.tsv", "graphs.jsonl", "predictions.jsonl")]
            pd.DataFrame([{"StereoQueerEval_id": "skip", **self.fields, "stereotype": "no", "target": "none"},
                          {"StereoQueerEval_id": "keep", **self.fields, "stereotype": " YES ", "target": "individual_l"}]).to_csv(data, sep="\t", index=False)
            graph_argv = ["--input", str(data), "--output", str(graphs), "--limit", "1"]
            self.run_cli(gb, graph_argv, self.graph)
            saved = json.loads(graphs.read_text(encoding="utf-8"))
            self.assertEqual(saved["id"], "keep")
            self.assertEqual(saved["graph_type"], gb.GRAPH_TYPE)
            self.assertEqual(saved["graph"], self.graph)
            argv = ["--input", str(graphs), "--data", str(data), "--output", str(preds)]
            self.run_cli(reasoning, argv, self.pred)
            result = json.loads(preds.read_text(encoding="utf-8"))
            self.assertEqual(result["predicted_target"], "individual_l")
            self.assertEqual(result["graph"], saved["graph"])
            self.assertTrue(result["correct"])
            self.assertEqual(len(result["attempts"]), 1)
            for module, args in ((gb, graph_argv), (reasoning, argv)):
                with patch.object(sys, "argv", ["test", *args]), patch.object(module, "load_model") as load:
                    module.main()
                    load.assert_not_called()

    def test_failed_reasoning_persisted_and_historical_input_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, graphs, preds = [root / n for n in ("StereoQueerEval_EN_test.tsv", "graphs.jsonl", "predictions.jsonl")]
            pd.DataFrame([{"StereoQueerEval_id": "x", **self.fields, "stereotype": "yes"}]).to_csv(data, sep="\t", index=False)
            record = {"id": "x", "status": "ok", "graph_type": gb.GRAPH_TYPE,
                      "graph": self.graph, "input_fields": self.fields}
            graphs.write_text(json.dumps(record), encoding="utf-8")
            argv = ["--input", str(graphs), "--data", str(data), "--output", str(preds)]
            self.run_cli(reasoning, argv, {**self.pred, "target": "none"})
            result = json.loads(preds.read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "error")
            self.assertIsNone(result["predicted_target"])
            self.assertIsNone(result["gold_target"])
            self.assertEqual(len(result["attempts"]), 2)
            graphs.write_text(json.dumps({**record, "graph_type": "observed_proposition_hypergraph"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.run_cli(reasoning, argv, self.pred)
            with self.assertRaises(ValueError):
                gb.check_output_schema(graphs)

    def test_full_denominator_and_success_preferred_over_later_failure(self):
        data = pd.DataFrame([{"StereoQueerEval_id": sid, "target": "group_g"} for sid in ("a", "b", "c")])
        predictions = {"a": {"status": "ok", "predicted_target": "group_g"}, "b": {"status": "error"}}
        summary, rows = evaluate(data, {}, predictions)
        self.assertEqual(summary["n_selected"], 3)
        self.assertEqual(summary["metrics_full_test"]["target_exact_match"], 1 / 3)
        self.assertEqual(len(rows), 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            path.write_text("\n".join(json.dumps({"id": "a", "graph_type": gb.GRAPH_TYPE, **r})
                                      for r in (predictions["a"], predictions["b"])), encoding="utf-8")
            self.assertEqual(read_records(path)["a"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
