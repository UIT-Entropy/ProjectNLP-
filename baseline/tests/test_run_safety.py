import copy
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd
from baseline import runtime, graph_builder, pipeline, preflight
from baseline.artifacts import indexed_records, jsonl_records


class RunSafetyTests(unittest.TestCase):
    def test_pinned_data_rejects_old_file_before_loading_model(self):
        old = Path("experiments/dataset_snapshots/archive_before_kaggle_v8")
        with self.assertRaisesRegex(ValueError, "differs from pinned"):
            preflight.verify_data(old, ["en"])
        verified = preflight.verify_data("archive")
        self.assertEqual([verified[l]["selected"] for l in runtime.LANGUAGES], [107, 119, 170])

    def test_only_incomplete_last_write_can_be_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_bytes(b'{"id":"ok","status":"ok"}\n{"id":')
            records = indexed_records(path, repair_tail=True)
            self.assertEqual(set(records), {"ok"})
            self.assertTrue(list(path.parent.glob("*.torn-tail-*.bin")))
            self.assertTrue(path.read_bytes().endswith(b"\n"))
            path.write_bytes(b'broken\n{"id":"ok"}\n')
            with self.assertRaises(ValueError):
                jsonl_records(path, repair_tail=True)

    def test_model_session_loads_once_and_seed_does_not_depend_on_order(self):
        with patch.object(runtime, "_load_model_uncached", return_value=("tokenizer", "model")) as load:
            with runtime.model_session():
                a = runtime.load_model("Qwen/Qwen2.5-14B-Instruct", "4bit")
                b = runtime.load_model("Qwen/Qwen2.5-14B-Instruct", "4bit")
                self.assertIs(a, b)
                self.assertEqual(load.call_count, 1)
            runtime.load_model("Qwen/Qwen2.5-14B-Instruct", "4bit")
            self.assertEqual(load.call_count, 2)
        self.assertEqual(runtime.sample_seed(42, "row_a", 0), runtime.sample_seed(42, "row_a", 0))
        self.assertNotEqual(runtime.sample_seed(42, "row_a", 0), runtime.sample_seed(42, "row_a", 1))

    def test_chat_template_does_not_duplicate_special_tokens(self):
        libraries = MagicMock()
        tokenizer, model = MagicMock(), MagicMock()
        ids = MagicMock()
        ids.shape = (1, 3)
        ids.to.return_value = ids
        tokenizer.return_value = {"input_ids": ids}
        tokenizer.decode.return_value = '{}'
        model.config.max_position_embeddings = 100
        with patch.object(runtime, "inference_libraries", return_value=libraries):
            runtime.generate_text(tokenizer, model, "data", 10, "system")
        self.assertFalse(tokenizer.call_args.kwargs["add_special_tokens"])

    def test_resume_rejects_changed_text_and_changed_config(self):
        graph = {"nodes": [{"id": "N1", "text": "Alice"}, {"id": "N2", "text": "immoral"}],
                 "edges": [{"id": "R1", "source": "N1", "target": "N2", "relation": "is", "field": "comment"}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / "StereoQueerEval_EN_test.tsv", root / "graphs.jsonl"
            row = {"StereoQueerEval_id": "a", "comment": "Alice is immoral.", "stereotype": "yes"}
            pd.DataFrame([row]).to_csv(data, sep="\t", index=False)
            args = ["test", "--input", str(data), "--output", str(output)]
            with patch.object(sys, "argv", args), patch.object(graph_builder, "seed_model"), \
                 patch.object(graph_builder, "load_model", return_value=(None, None)), \
                 patch.object(graph_builder, "generate_text", return_value=json.dumps(graph)):
                graph_builder.main()
            pd.DataFrame([{**row, "comment": "CHANGED"}]).to_csv(data, sep="\t", index=False)
            with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "Input text changed"):
                graph_builder.main()
            with patch.object(sys, "argv", [*args, "--seed", "7"]), self.assertRaisesRegex(ValueError, "configuration changed"):
                graph_builder.main()

    def test_pipeline_smoke_gate_never_scores_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graphs, predictions = root / "graphs.jsonl", root / "predictions.jsonl"
            graphs.write_text(json.dumps({"id": "a", "status": "ok"}) + "\n")
            predictions.write_text(json.dumps({"id": "a", "status": "ok", "correct": False}) + "\n")
            pipeline.check_smoke("baseline", graphs, predictions)  # wrong gold is not a technical failure
            predictions.write_text(json.dumps({"id": "a", "status": "error"}) + "\n")
            with self.assertRaisesRegex(RuntimeError, "Full inference was not started"):
                pipeline.check_smoke("baseline", graphs, predictions)

    def test_pipeline_runs_smoke_before_full_in_one_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []
            def fake_stage(module, args):
                calls.append(module.__name__)
                if module.__name__.endswith("graph_builder"):
                    path = Path(args[args.index("--output") + 1]); path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"id": "a", "status": "ok"}) + "\n")
                elif module.__name__.endswith("Reasoning"):
                    path = Path(args[args.index("--output") + 1]); path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"id": "a", "status": "ok"}) + "\n")
            args = ["test", "--package", "baseline", "--language", "en", "--graphs", str(root / "graphs.jsonl"),
                    "--predictions", str(root / "predictions.jsonl")]
            with patch.object(sys, "argv", args), patch.object(pipeline, "call_stage", side_effect=fake_stage), \
                 patch.object(pipeline, "model_session", wraps=runtime.model_session) as session:
                pipeline.main()
            self.assertEqual(session.call_count, 1)
            self.assertEqual(calls, ["baseline.graph_builder", "baseline.Reasoning", "baseline.graph_builder", "baseline.Reasoning", "baseline.evaluate"])

    def test_real_pipeline_stages_share_one_mock_model_and_save_metrics(self):
        ordinary = {"nodes": [{"id": "N1", "text": "Alice"}, {"id": "N2", "text": "immoral"}],
                    "edges": [{"id": "R1", "source": "N1", "target": "N2", "relation": "is", "field": "comment"}]}
        context = {"objects": [], "facts": [{"id": "V_F1", "proposition": "Alice is lesbian.", "source": "description",
                     "evidence_span": "Alice is lesbian.", "evidence_start": 0, "evidence_end": 17,
                     "participants": [], "attribution": "reported", "polarity": "affirmed"}], "alias_edges": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "StereoQueerEval_EN_test.tsv"
            pd.DataFrame([{"StereoQueerEval_id": sid, "title": "Alice", "description": "Alice is lesbian.",
                           "comment": "Alice is immoral.", "stereotype": "yes", "target": "individual_l"}
                          for sid in ("a", "b")]).to_csv(data, sep="\t", index=False)
            for package, graph, evidence_key, evidence_id in (("baseline", ordinary, "evidence_edge_ids", "R1"),
                    ("baseline_context", context, "evidence_fact_ids", "V_F1")):
                builder = importlib.import_module(package + ".graph_builder")
                classifier = importlib.import_module(package + ".Reasoning")
                output = root / package
                args = ["test", "--package", package, "--language", "en", "--data", str(data),
                        "--graphs", str(output / "graphs.jsonl"), "--predictions", str(output / "predictions.jsonl")]
                prediction = {"target": "individual_l", evidence_key: [evidence_id], "explanation": "Attack."}
                with patch.object(sys, "argv", args), patch.object(runtime, "_load_model_uncached", return_value=(None, None)) as load, \
                     patch.object(builder, "seed_model"), patch.object(classifier, "seed_model"), \
                     patch.object(builder, "generate_text", return_value=json.dumps(graph)), \
                     patch.object(classifier, "generate_text", return_value=json.dumps(prediction)):
                    pipeline.main()
                self.assertEqual(load.call_count, 1)
                metrics = json.loads((output / "predictions_evaluation/metrics.json").read_text())
                self.assertEqual(metrics["n_selected"], 2)
                self.assertEqual(metrics["n_prediction_ok"], 2)
                # Resume uses the frozen full graph, never rebuilds it under old predictions.
                with patch.object(sys, "argv", args), patch.object(builder, "main") as build, \
                     patch.object(runtime, "_load_model_uncached") as reload:
                    pipeline.main()
                    build.assert_not_called()
                    reload.assert_not_called()
