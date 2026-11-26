"""Offline protocol checks with synthetic text only; no private samples or API calls."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from bedrock_bench.task_c_prompt import MODES, render
from data_curation.rationale_protocol import prepare, template, validate, write_json


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        rows, texts = [], []
        for lang in ("EN", "IT", "NL"):
            for scope in ("individual", "group"):
                sid = f"train-{lang}-{scope}"
                rows.append(dict(id=sid, language=lang, split="train", scope=scope, identities=["g"]))
                texts.append(dict(id=sid, title="CONTEXT_ONLY_TITLE", description="CONTEXT_ONLY_DESC",
                                  comment=f"Synthetic comment {sid}."))
        for split in ("val", "test"):
            rows.append(dict(id=split, language="EN", split=split, scope="group", identities=["q"]))
            texts.append(dict(id=split, title="CONTEXT_ONLY_TITLE", description="CONTEXT_ONLY_DESC",
                              comment="Synthetic query."))
        write_json(self.data / "teacher_input_all.json", texts)
        write_json(self.data / "split_manifest.json", {"rows": rows})

    def package(self, condition="free", split="train"):
        out = self.root / f"{condition}-{split}"
        prepare(self.data, out, condition, split, "test-model", "test-interface", "test-effort")
        return out

    def records(self, package):
        meta = json.loads((package / "manifest.json").read_text())
        inputs = json.loads((package / "input.json").read_text())
        records = []
        for source in inputs:
            record = dict(id=source["id"], scope="individual", identities=["g", "lgbtqia+"],
                          evidence=[dict(field="comment", quote="Synthetic")], review_reason=None)
            if meta["condition"] == "free":
                record["rationale"] = "Synthetic explanation for schema testing only."
            else:
                record.update(what_i_know="Synthetic observation.",
                              what_evidence_i_have="Synthetic evidence.", what_i_do="Synthetic decision.")
            records.append(record)
        return records

    def report(self, package, records):
        path = package / "predictions.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf8")
        return validate(package, path)

    def test_train_package_is_label_blind_and_frozen(self):
        package = self.package()
        rows = json.loads((package / "input.json").read_text())
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["id"].startswith("train-") for row in rows))
        self.assertTrue(all(set(row) == {"id", "title", "description", "comment"} for row in rows))
        meta = json.loads((package / "manifest.json").read_text())
        self.assertNotIn("scope", meta)
        self.assertNotIn("identities", meta)
        with self.assertRaises(FileExistsError):
            self.package()

    def test_all_split_is_explicit(self):
        package = self.package(split="all")
        self.assertEqual(len(json.loads((package / "input.json").read_text())), 8)

    def test_pilot_is_matched_reproducible_and_train_only(self):
        selected = []
        for condition in ("free", "structured"):
            metadata = prepare(self.data, self.root / f"pilot-{condition}", condition, "train",
                               "test-model", "test-interface", "test-effort", 1, 42)
            selected.append(metadata["ids"])
        self.assertEqual(selected[0], selected[1])
        self.assertEqual(len(selected[0]), 3)
        self.assertTrue(all(sid.startswith("train-") for sid in selected[0]))
        with self.assertRaises(ValueError):
            prepare(self.data, self.root / "bad-pilot", "free", "val", "test", "test", "test", 1)

    def test_input_manifest_mismatch_rejected_before_creation(self):
        write_json(self.data / "teacher_input_all.json", [])
        with self.assertRaises(ValueError):
            self.package()
        self.assertFalse((self.root / "free-train").exists())

    def test_both_conditions_validate_but_not_semantically_certified(self):
        for condition in ("free", "structured"):
            with self.subTest(condition=condition):
                package = self.package(condition)
                report = self.report(package, self.records(package))
                self.assertTrue(report["complete"])
                self.assertFalse(report["semantic_verification"])

    def test_missing_duplicate_unknown_and_malformed(self):
        package = self.package()
        records = self.records(package)
        self.assertEqual(len(self.report(package, records[:-1])["missing_ids"]), 1)
        self.assertFalse(self.report(package, records + [records[0]])["complete"])
        bad = copy.deepcopy(records)
        bad[0]["id"] = "val"
        self.assertFalse(self.report(package, bad)["complete"])
        path = package / "predictions.jsonl"
        path.write_text('{"id":"one","id":"two"}\nnot json\n[]\n', encoding="utf8")
        self.assertEqual(len(validate(package, path)["errors"]), 3)

    def test_bad_schema_labels_quotes_and_word_budget(self):
        package = self.package()
        changes = [
            {"scope": "none"}, {"identities": []}, {"identities": ["lg"]},
            {"identities": ["g", "g"]}, {"identities": [None]}, {"review_reason": ""},
            {"evidence": [{"field": "comment", "quote": "invented"}]},
            {"evidence": [{"field": "title", "quote": "CONTEXT_ONLY_TITLE"}]},
            {"evidence": [{"field": "unknown", "quote": "Synthetic"}]},
            {"rationale": "word " * 91}, {"gold": "must not appear"},
        ]
        for change in changes:
            with self.subTest(change=change):
                records = self.records(package)
                records[0].update(change)
                self.assertFalse(self.report(package, records)["complete"])

    def test_structured_budget_is_total_and_identity_order_ignored(self):
        package = self.package("structured")
        records = self.records(package)
        records[0]["identities"].reverse()
        records[0]["review_reason"] = "Interpretation needs human review."
        self.assertTrue(self.report(package, records)["complete"])
        self.assertEqual(self.report(package, records)["review_ids"], [records[0]["id"]])
        for field in ("what_i_know", "what_evidence_i_have", "what_i_do"):
            records[0][field] = "word " * 31
        self.assertFalse(self.report(package, records)["complete"])

    def test_modified_package_rejected(self):
        package = self.package()
        self.report(package, self.records(package))
        (package / "prompt.txt").write_text("changed", encoding="utf8")
        with self.assertRaises(ValueError):
            validate(package, package / "predictions.jsonl")

    def test_render_shared_requirements_and_no_query_gold(self):
        common = template("rationale_content_v2.txt")
        for mode in ("zero_free", "zero_structured"):
            self.assertIn(common, render(self.data, "val", mode))
        direct = render(self.data, "val", "zero_direct")
        self.assertNotIn(common, direct)
        self.assertIn("and nothing else", direct)
        rows = json.loads((self.data / "split_manifest.json").read_text())
        rows["rows"][-2]["scope"] = "SECRET_GOLD_MARKER"
        rows["rows"][-2]["identities"] = ["SECRET_GOLD_MARKER"]
        write_json(self.data / "split_manifest.json", rows)
        self.assertEqual(direct, render(self.data, "val", "zero_direct"))
        self.assertNotIn("SECRET_GOLD_MARKER", render(self.data, "val", "few_direct"))

    def test_comment_only_removes_context_from_demos_and_query(self):
        prompt = render(self.data, "val", "few_direct", context="comment_only")
        self.assertNotIn("CONTEXT_ONLY", prompt)
        self.assertEqual(prompt.count("Example train-"), 6)
        self.assertEqual(prompt, render(self.data, "val", "few_direct", context="comment_only"))
        self.assertNotIn("Example val", prompt)
        with self.assertRaises(ValueError):
            render(self.data, "train-EN-group", "zero_direct")

    def test_historical_modes_and_invalid_config(self):
        for mode in MODES:
            self.assertIn("Classify this input:", render(self.data, "test", mode, protocol="v1"))
        with self.assertRaises(ValueError):
            render(self.data, "val", "zero_direct", protocol="v1", context="comment_only")


if __name__ == "__main__":
    unittest.main()
