"""Export the fixed archive split and grouped Task C training folds."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from baseline.metrics import SCOPES, parse_target
from .folds import make_folds, normalize
from .rationale_protocol import read_json, sha256

TEXT_FIELDS = ("title", "description", "comment")
FOLD_COUNT = 3
FOLD_SEED = 42


def build(archive):
    snapshot = archive / "snapshot_v8.json"
    expected_hashes = read_json(snapshot)["sha256"] if snapshot.exists() else None
    rows = []
    source_sha256 = {}
    split_keys = {}
    seen = set()
    for lang in ("EN", "IT", "NL"):
        for split in ("train", "val", "test"):
            path = archive / f"StereoQueerEval_{lang}_{split}.tsv"
            source_sha256[path.name] = sha256(path)
            if expected_hashes is not None and expected_hashes.get(path.name) != source_sha256[path.name]:
                raise ValueError(f"Raw file differs from the pinned snapshot: {path.name}")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for source in csv.DictReader(stream, delimiter="\t"):
                    sid = source["StereoQueerEval_id"]
                    if not sid or sid in seen or source["hate_speech"] not in {"yes_implicit", "yes_explicit"}:
                        raise ValueError(f"Invalid or duplicate Task C row: {sid}")
                    seen.add(sid)
                    scope, codes = parse_target(source["target"])
                    fields = {key: source[f"yt_{key}"] for key in TEXT_FIELDS}
                    context = (normalize(fields["title"]), normalize(fields["description"]))
                    comment = ("comment", normalize(fields["comment"]))
                    for key in (("context", *context), comment):
                        if split_keys.setdefault(key, split) != split:
                            raise ValueError(f"Cross-split context or comment overlap at {sid}")
                    rows.append(dict(id=sid, language=lang, split=split, scope=scope,
                                     identities=sorted(codes), label=SCOPES.index(scope), **fields))

    train = [row for row in rows if row["split"] == "train"]
    folds = {row["id"]: row for row in make_folds(train, FOLD_COUNT, FOLD_SEED)}
    manifest = []
    counts = defaultdict(Counter)
    for row in rows:
        fold = folds.get(row["id"], {})
        entry = {key: row[key] for key in ("id", "language", "split", "scope", "identities")}
        manifest.append(dict(entry, fold=fold.get("fold"), train_group_id=fold.get("group_id")))
        counts[f"{row['language']}/{row['split']}"].update(
            ["rows", f"scope:{row['scope']}", *(f"identity:{code}" for code in row["identities"])]
        )
    teacher = [{key: row[key] for key in ("id", *TEXT_FIELDS)} for row in rows]
    return {
        "teacher_input_all.json": teacher,
        "split_manifest.json": dict(source_sha256=source_sha256, fold_seed=FOLD_SEED,
                                    folds=FOLD_COUNT, rows=manifest),
        "distribution.json": dict(by_language_split=counts,
                                  train_folds=Counter(str(row["fold"]) for row in folds.values()),
                                  global_cross_split_exact_keys=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw_data"))
    parser.add_argument("--out", type=Path, default=Path("runs/task_c_data_v2"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    exports = build(args.archive)
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, value in exports.items():
        path = args.out / name
        content = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf8")
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Rebuild differs: {path}")
        else:
            path.write_bytes(content)
    print(f"{'Verified' if args.verify else 'Exported'} {len(exports['teacher_input_all.json'])} examples at {args.out}")


if __name__ == "__main__":
    main()
