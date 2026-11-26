import csv
import math
import tempfile
import unittest
from pathlib import Path
from scope_audit.core import load_train,make_folds,rank_row


class ScopeAuditTests(unittest.TestCase):
    def test_train_only_includes_stereotype_no(self):
        # No val/test files exist: touching either makes this test fail.
        with tempfile.TemporaryDirectory() as tmp:
            for lang in ('EN','IT','NL'):
                p=Path(tmp)/f'StereoQueerEval_{lang}_train.tsv'
                with p.open('w',encoding='utf-8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=['StereoQueerEval_id','yt_title','yt_description','yt_comment','stereotype','hate_speech','target'],delimiter='\t');w.writeheader()
                    for i in range(2):w.writerow(dict(StereoQueerEval_id=f'{lang}{i}',yt_title=lang,yt_description='d',yt_comment=f'{lang} c{i}',stereotype=('no','yes')[i],hate_speech='yes_implicit',target=('individual_t','group_t')[i]))
            rows,hashes=load_train(tmp)
            self.assertEqual(len(rows),6);self.assertEqual(len(hashes),3)
            self.assertEqual(sum(r['stereotype']=='no' for r in rows),3)

    def test_transitive_leakage_groups_never_split(self):
        rows=[]
        for i in range(18):rows.append(dict(id=str(i),language=('en','it','nl')[i%3],label=i%2,title=f't{i}',description='d',comment=f'c{i}'))
        rows[1]['title']=rows[0]['title']
        rows[2]['comment']=rows[1]['comment']
        assigned=make_folds(rows,3,42)
        self.assertEqual(len({r['fold'] for r in assigned[:3]}),1)
        self.assertEqual(len({r['group_id'] for r in assigned[:3]}),1)
        self.assertEqual(assigned,make_folds(rows,3,42))
        for fold in range(3):
            fit=[r for r in assigned if r['fold']!=fold];held=[r for r in assigned if r['fold']==fold]
            self.assertTrue(held)
            self.assertFalse({r['group_id'] for r in fit}&{r['group_id'] for r in held})

    def test_flag_requires_opposition_consensus_and_stability(self):
        cfg=dict(alternative_probability=.8,epoch_disagreement_fraction=.8)
        row=dict(id='x',label=0)
        self.assertEqual(rank_row(row,[[.95]*3,[.9]*3],cfg)['flag'],'high_priority_review')
        self.assertNotEqual(rank_row(row,[[.95]*3],cfg)['flag'],'high_priority_review')
        self.assertNotEqual(rank_row(row,[[.1,.2,.95],[.1,.2,.9]],cfg)['flag'],'high_priority_review')
        group=dict(id='g',label=1)
        self.assertEqual(rank_row(group,[[.05]*3,[.1]*3],cfg)['suggested_scope'],'individual')
        self.assertEqual(rank_row(group,[[.95]*3,[.9]*3],cfg)['flag'],'not_flagged')
        with self.assertRaises(ValueError):rank_row(row,[[math.nan]],cfg)


if __name__=='__main__':unittest.main()
