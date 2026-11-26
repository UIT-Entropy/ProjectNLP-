import tempfile
import unittest
from pathlib import Path

from scope_ensemble.core import load_data
from scope_trials.logic import group_folds,balanced_language_subset,add_replay
from scope_trials.suite import plan,stage_inputs,reviewed_pair_config


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.splits=load_data('archive')[0]

    def test_oof_group_separation_and_coverage(self):
        rows=self.splits['train'];folds=group_folds(rows)
        self.assertEqual(set(folds),{r['id'] for r in rows})
        contexts={}
        for row in rows:
            key=(row['language'],row['title'],row['description'])
            contexts.setdefault(key,set()).add(folds[row['id']])
        self.assertTrue(all(len(v)==1 for v in contexts.values()))
        for fold in range(3):
            held=[r for r in rows if folds[r['id']]==fold]
            for lang in ('en','it','nl'):
                self.assertEqual({r['label'] for r in held if r['language']==lang},{0,1})

    def test_controls_and_no_external_rows(self):
        cfg={'seed':42};run=Path('example')
        cases=plan(self.splits,cfg,[self.splits['train'][0]['id']],run)
        self.assertEqual(len(cases),19)
        train_ids={r['id'] for r in self.splits['train']}
        for name,data,child in cases:
            self.assertTrue({r['id'] for r in data['train']}<=train_ids)
            self.assertEqual({r['id'] for r in data['train']} & {r['id'] for r in data['test']},set())
        for lang in ('en','it','nl'):
            target=sum(r['language']==lang for r in self.splits['train'])
            selected=next(data for name,data,cfg in cases if name=='multi_size_'+lang)
            self.assertEqual(len(selected['train']),target)
            self.assertEqual({r['language'] for r in selected['train']},{'en','it','nl'})

    def test_replay_cap_and_split_guard(self):
        rows=[{'id':str(i)} for i in range(12)]
        features=[{'row':i,'encoding':{'input_ids':[i]}} for i in range(12)]
        result=add_replay(features,rows,{'seed':42,'replay_hard_ids':['0','1','2','3','4']})
        self.assertEqual(len(result),16)
        self.assertEqual(features,result[:12])
        with self.assertRaises(ValueError):add_replay(features,rows,{'seed':42,'replay_hard_ids':['test_id']})

    def test_stage_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);stage_inputs(run,'x',self.splits,{'a':1})
            with self.assertRaises(ValueError):stage_inputs(run,'x',self.splits,{'a':2})
            (run/'stages/x/train.jsonl').write_text('tampered')
            with self.assertRaises(ValueError):stage_inputs(run,'x',self.splits,{'a':1})

    def test_evidence_requires_review_and_token_match(self):
        from scope_trials.logic import attach_evidence
        import json,hashlib
        features=[{'row':0,'encoding':{'input_ids':[1,7,2]}}]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'labels.jsonl'
            record={'row_index':0,'window_index':0,'source_split':'train','reviewed':True,
                    'input_ids_sha256':hashlib.sha256(json.dumps([1,7,2]).encode()).hexdigest(),'labels':[-100,1,-100]}
            path.write_text(json.dumps(record)+'\n')
            attach_evidence(features,path)
            self.assertEqual(features[0]['aux_labels'],[-100,1,-100])
            record['source_split']='test';path.write_text(json.dumps(record)+'\n')
            with self.assertRaises(ValueError):attach_evidence(features,path)

    def test_one_scheduler_submission_no_array(self):
        submit=Path('scripts/submit_scope_trials.sh').read_text()
        run=Path('scripts/run_scope_trials.sh').read_text()
        self.assertEqual(submit.count('sbatch --parsable'),1)
        self.assertNotIn('#SBATCH --array',run)
        self.assertNotIn('sbatch ',run)


if __name__=='__main__':unittest.main()
