import csv
import json
import tempfile
import unittest
from pathlib import Path
from .suite import plan, materialize
from .registry import collect
from .ensembles import average, greedy_selection

class Controls(unittest.TestCase):
    def test_ensemble_uses_validation_and_improves_complementarity(self):
        rows=[{'language':'en','label':y} for y in (0,0,1,1)]
        # Neither teacher alone is perfect; averaging fixes their separate errors.
        columns={'a':[.6,.1,.9,.9],'b':[.1,.6,.9,.9]}
        members,history=greedy_selection(rows,columns)
        self.assertEqual(set(members),{'a','b'})
        self.assertEqual(history[-1]['val_score'],1.)
        self.assertEqual(average([[0.,1.],[1.,0.]]),[.5,.5])
        with self.assertRaises(ValueError):average([[0.],[1.,0.]])

    def test_matched_seeds_and_schedule(self):
        cases=plan({'learning_rate':2e-5})
        self.assertEqual(len(cases),14)
        self.assertEqual(len({c['name'] for c in cases}),14)
        for seed in (42,17,123):
            controls=[c for c in cases if c['config']['seed']==seed and not c.get('requires')]
            self.assertEqual(len(controls),4)
            self.assertEqual({c['config']['class_weight_power'] for c in controls},{0,.5,1})

    def test_resume_detects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            folder=materialize(run,'a',{'train':[{'id':'x','label':0}]},{'seed':42})
            materialize(run,'a',{'train':[{'id':'x','label':0}]},{'seed':42})
            (folder/'train.jsonl').write_text('changed')
            with self.assertRaises(ValueError):materialize(run,'a',{'train':[{'id':'x','label':0}]},{'seed':42})

    def test_registry_preserves_failed_pending_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';run.mkdir()
            (run/'plan.json').write_text(json.dumps([{'name':n} for n in ['a','b','c']]))
            (run/'experiment_status.json').write_text(json.dumps({'a':{'status':'FAILED','error':'OOM'},'b':{'status':'PENDING'},'c':{'status':'SKIPPED'}}))
            output=Path(tmp)/'results.csv'
            records=collect([run],output)
            self.assertEqual(len(records),3)
            self.assertEqual({r['status'] for r in records},{'FAILED','PENDING','SKIPPED'})
            with output.open(encoding='utf-8-sig') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),3)

    def test_one_job_scripts(self):
        submit=Path('scripts/submit_scope_fixes.sh').read_text()
        runner=Path('scripts/run_scope_fixes.sh').read_text()
        self.assertEqual(submit.count('$(sbatch '),1)
        self.assertNotIn('#SBATCH --array',runner)
        self.assertIn('SLURM_ARRAY_TASK_ID',runner)

if __name__=='__main__':unittest.main()
