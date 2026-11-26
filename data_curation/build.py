"""Build a separate train-only view; leave source data and evaluation untouched."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODES = ('l','g','b','t','q','i','a','nb','lgbtqia+')


def parse(value):
    scope, sep, suffix = value.strip().partition('_')
    ids = frozenset(x.strip() for x in suffix.split(','))
    if not sep or scope not in ('individual','group') or not ids or not ids <= set(CODES):
        raise ValueError('Invalid target')
    return scope, ids


def main():
    source = ROOT / 'archive'
    output = ROOT / 'data_curation/outputs/train_v1'
    decisions_path = ROOT / 'data_curation/decisions.json'
    decisions = json.loads(decisions_path.read_text(encoding='utf-8'))
    if len({d['id'] for d in decisions}) != len(decisions):
        raise ValueError('Duplicate review decisions')
    if any(d['action'] != 'exclude' or not d['explanation'].strip() for d in decisions):
        raise ValueError('Only documented exclusions supported; no silent relabels')
    manual = {d['id']: d for d in decisions}
    rows = []; hashes = {}
    for lang in ('EN','IT','NL'):
        path = source / f'StereoQueerEval_{lang}_train.tsv'
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                rows.append({**row, 'language':lang.lower()})
    ids = [r['StereoQueerEval_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate train IDs; adjudicate source before proceeding')
    if not set(manual) <= set(ids):
        raise ValueError('Decisions must refer only to IDs in current TRAIN')
    reasons = defaultdict(list); groups = defaultdict(list)
    for row in rows:
        id = row['StereoQueerEval_id']
        if id in manual: reasons[id].append(manual[id])
        if row['hate_speech'] not in ('yes_explicit','yes_implicit'):
            reasons[id].append({'reason':'not_hateful_task_c','explanation':'Outside hate-only Task C training view'})
        try: parse(row['target'])
        except ValueError: reasons[id].append({'reason':'invalid_target','explanation':'Invalid scope or unknown/empty identity code'})
        if not row['yt_comment'].strip():
            reasons[id].append({'reason':'empty_comment','explanation':'Missing comment text'})
        # Whitespace-only normalization; do not merge different contexts or case.
        key = tuple(' '.join(row[k].split()) for k in ('yt_title','yt_description','yt_comment'))
        groups[key].append(row)
    for group in groups.values():
        labels = set()
        for row in group:
            try: labels.add(parse(row['target']))
            except ValueError: pass
        if len(labels) > 1:
            for row in group:
                reasons[row['StereoQueerEval_id']].append({'reason':'identical_triplet_conflicting_target',
                    'explanation':'Same textual triplet, different identity SET/scope; quarantine all conflicting copies'})
    kept = []; excluded = []
    for row in rows:
        id = row['StereoQueerEval_id']
        if reasons[id]: excluded.append({**row, 'exclusion_reasons':reasons[id]}); continue
        scope, identities = parse(row['target'])
        kept.append({**row, 'scope':scope, 'identities':[c for c in CODES if c in identities],
                     'target_original':row['target'], 'target':scope+'_'+','.join(c for c in CODES if c in identities)})
    output.mkdir(parents=True, exist_ok=True)
    def dump(name, data):
        (output/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept),encoding='utf-8')
    dump('excluded.json', excluded)
    # Keep stereotype filtering optional, rather than silently changing the task.
    (output/'train_stereotype_yes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept if r['stereotype'].strip().lower()=='yes'),encoding='utf-8')
    counts = lambda rs: dict(Counter(r['language'] for r in rs))
    report = dict(version='train_v1', source_hashes=hashes, decisions_sha256=hashlib.sha256(decisions_path.read_bytes()).hexdigest(),
                  n_source=len(rows), n_kept=len(kept), n_excluded=len(excluded),
                  kept_per_language=counts(kept), excluded_per_language=counts(excluded),
                  n_stereotype_yes=sum(r['stereotype'].strip().lower()=='yes' for r in kept),
                  exclusion_counts=dict(Counter(x['reason'] for r in excluded for x in r['exclusion_reasons'])),
                  review_status='Structural checks cover all TRAIN; semantic review is selective, not an exhaustive adjudication.',
                  evaluation_policy='No val/test files read, filtered, relabeled or written. Ordering is not part of label meaning.')
    dump('manifest.json', report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == '__main__': main()
