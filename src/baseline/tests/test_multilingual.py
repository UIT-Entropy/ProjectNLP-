import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from baseline import runtime, graph_builder, Reasoning, evaluate
from baseline_context import graph_builder as context_builder, Reasoning as context_reasoning, evaluate as context_evaluate


class MultilingualTests(unittest.TestCase):
    def test_language_selection_and_default_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for lang in runtime.LANGUAGES:
                pd.DataFrame([{"language": lang}]).to_csv(root / f"StereoQueerEval_{lang.upper()}_test.tsv", sep="\t", index=False)
            with zipfile.ZipFile(root / "archive.zip", "w") as archive:
                for file in root.glob("*.tsv"):
                    archive.write(file, file.name)
            for lang in runtime.LANGUAGES:
                for source in (str(root), str(root / "archive.zip"), str(root / f"StereoQueerEval_{lang.upper()}_test.tsv")):
                    self.assertEqual(runtime.load_table(source, lang).iloc[0]["language"], lang)
                self.assertEqual(runtime.dataset_language(root / f"StereoQueerEval_{lang.upper()}_test.tsv"), lang)
                for module in (graph_builder, Reasoning, context_builder, context_reasoning):
                    with patch.object(sys, "argv", ["test", "--language", lang]):
                        args = module.parse_args()
                    self.assertEqual(args.language, lang)
                    self.assertIn(f"outputs/{lang}/", args.output.replace("\\", "/"))
            with self.assertRaises(ValueError):
                runtime.load_table(str(root / "StereoQueerEval_IT_test.tsv"), "en")

    def test_it_nl_end_to_end_both_baselines(self):
        ordinary = {"nodes": [{"id": "N1", "text": "Alice"}, {"id": "N2", "text": "immoral"}],
                    "edges": [{"id": "R1", "source": "N1", "target": "N2", "relation": "is", "field": "comment"}]}
        context = {"objects": [], "facts": [{"id": "V_F1", "proposition": "Alice is lesbian.", "source": "description",
                     "evidence_span": "Alice is lesbian.", "evidence_start": 0, "evidence_end": 17,
                     "participants": [], "attribution": "reported", "polarity": "affirmed"}], "alias_edges": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for lang in ("it", "nl"):
                pd.DataFrame([{"StereoQueerEval_id": lang + "_1", "yt_title": "Alice", "yt_description": "Alice is lesbian.",
                               "yt_comment": "Alice is immoral.", "stereotype": "yes", "target": "individual_l"}]).to_csv(root / f"StereoQueerEval_{lang.upper()}_test.tsv", sep="\t", index=False)
            for lang in ("it", "nl"):
                for package, builder, classifier, scorer, graph in (("baseline", graph_builder, Reasoning, evaluate, ordinary),
                        ("baseline_context", context_builder, context_reasoning, context_evaluate, context)):
                    destination = root / package / lang
                    graphs, predictions = destination / "graphs.jsonl", destination / "predictions.jsonl"
                    for module, args, result in ((builder, ["--input", str(root), "--output", str(graphs)], graph),
                            (classifier, ["--input", str(graphs), "--data", str(root), "--output", str(predictions)],
                             {"target": "individual_l", "explanation": "Attack.",
                              ("evidence_fact_ids" if package == "baseline_context" else "evidence_edge_ids"):
                              ["V_F1" if package == "baseline_context" else "R1"]})):
                        with patch.object(sys, "argv", ["test", "--language", lang, *args]), \
                             patch.object(module, "seed_model"), patch.object(module, "load_model", return_value=(None, None)), \
                             patch.object(module, "generate_text", return_value=json.dumps(result)), patch.object(sys, "stdout", io.StringIO()):
                            module.main()
                    saved = json.loads(predictions.read_text(encoding="utf-8"))
                    self.assertEqual(saved["language"], lang)
                    self.assertTrue(saved["correct"])
                    with patch.object(sys, "argv", ["test", "--language", lang, "--data", str(root), "--graphs", str(graphs),
                            "--predictions", str(predictions), "--output-dir", str(destination / "evaluation")]), \
                         patch.object(sys, "stdout", io.StringIO()):
                        scorer.main()
                    metrics = json.loads((destination / "evaluation/metrics.json").read_text())
                    self.assertEqual(metrics["language"], lang)
                    self.assertEqual(metrics["metrics_full_test"]["target_exact_match"], 1)
