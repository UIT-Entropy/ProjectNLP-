"""Prepare reproducible prompt comparisons from the frozen text and split exports."""
import json
import random

from data_curation.rationale_protocol import TEXT_FIELDS, read_json, template

MODES = ("zero_direct", "few_direct", "zero_free", "zero_structured")
LANGUAGES = ("EN", "IT", "NL")
CONDITIONS = {"P0": ("zero_direct", "full"), "P1": ("few_direct", "full"),
              "P2": ("zero_free", "full"), "P3": ("zero_structured", "full"),
              "P0_comment": ("zero_direct", "comment_only"),
              "P3_comment": ("zero_structured", "comment_only")}


class PromptSet:
    def __init__(self, data_dir):
        inputs = read_json(data_dir / "teacher_input_all.json")
        rows = read_json(data_dir / "split_manifest.json")["rows"]
        self.texts = {row["id"]: {key: row[key] for key in TEXT_FIELDS} for row in inputs}
        self.rows = {row["id"]: row for row in rows}
        if len(self.texts) != len(inputs) or len(self.rows) != len(rows) or self.texts.keys() != self.rows.keys():
            raise ValueError("Duplicate IDs or input/manifest mismatch")
        names = ["guideline_v1.txt", "rationale_content_v2.txt"]
        names += [f"benchmark_{name}_v2.txt" for name in ("common", "direct", "free", "structured")]
        self.templates = {name: template(name) for name in names}

    def evaluation_rows(self, split, limit_per_language=None):
        if split not in ("val", "test"):
            raise ValueError("Evaluation split must be val or test")
        rows = []
        for language in LANGUAGES:
            subset = sorted((r for r in self.rows.values() if r["split"] == split and r["language"] == language),
                            key=lambda row: row["id"])
            if not subset:
                raise ValueError(f"Empty {split} split for {language}")
            rows.extend(subset[:limit_per_language])
        return rows

    def demo_rows(self):
        rng = random.Random(42)
        for language in LANGUAGES:
            for scope in ("individual", "group"):
                pool = sorted((row for row in self.rows.values() if row["split"] == "train"
                               and row["language"] == language and row["scope"] == scope), key=lambda row: row["id"])
                if not pool:
                    raise ValueError(f"No training demonstration for {language}/{scope}")
                yield rng.choice(pool)

    def input_text(self, sample_id, context):
        fields = self.texts[sample_id]
        if context == "comment_only":
            fields = {"comment": fields["comment"]}
        return json.dumps(fields, ensure_ascii=False)

    def instruction(self, mode, context):
        if mode not in MODES or context not in ("full", "comment_only"):
            raise ValueError("Unsupported prompt configuration")
        parts = [self.templates["guideline_v1.txt"], self.templates["benchmark_common_v2.txt"]]
        if context == "comment_only":
            parts.append("Only COMMENT is supplied. TITLE and DESCRIPTION are unavailable. "
                         "Use comment evidence only.")
        if mode in ("zero_free", "zero_structured"):
            parts.append(self.templates["rationale_content_v2.txt"])
        style = "direct" if mode in ("zero_direct", "few_direct") else mode.removeprefix("zero_")
        parts.append(self.templates[f"benchmark_{style}_v2.txt"])
        if mode == "few_direct":
            parts.append("Labeled training examples:")
            for row in self.demo_rows():
                answer = {key: row[key] for key in ("scope", "identities")}
                parts.append(f"Example {row['id']}\n{self.input_text(row['id'], context)}\n"
                             f"{json.dumps(answer, ensure_ascii=False)}")
        return "\n\n".join(parts)

    def query(self, sample_id, context):
        if self.rows[sample_id]["split"] not in ("val", "test"):
            raise ValueError("Query must come from val or test")
        return "Classify this input:\n" + self.input_text(sample_id, context)


def render(data_dir, sample_id, mode, context="full"):
    prompts = PromptSet(data_dir)
    return prompts.instruction(mode, context) + "\n\n" + prompts.query(sample_id, context)
