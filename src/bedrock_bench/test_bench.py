import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from .bench import plan, payload, parse, load_env, records

class BenchmarkTests(unittest.TestCase):
    def test_matrix_has_seven_rows_without_claude(self):
        catalog=json.loads(Path('src/bedrock_bench/catalog.json').read_text())
        cases=plan(catalog)
        self.assertEqual(len(cases),7)
        self.assertEqual(sum(not c.get('external',False) for c in cases),6)
        self.assertNotIn('claude',json.dumps(cases).lower())

    def test_payload_no_gold(self):
        row={'id':'x','language':'it','title':'Alex','description':'Alex is bisexual.','comment':'Alex is awful.','gold':'individual_b'}
        body=payload(row,{'mode':'direct'},4096)
        self.assertNotIn('gold',body['messages'][0]['content'][0]['text'])
        self.assertEqual(body['inferenceConfig']['maxTokens'],4096)
        self.assertNotIn('outputConfig',body)

    def test_parse_modes_and_grounding_separate_from_labels(self):
        row={'title':'Alex','description':'Alex is bisexual.','comment':'Alex is awful.'}
        obj={'scope':'individual','identities':['b']}
        def raw(o):return {'stopReason':'end_turn','output':{'message':{'content':[{'text':json.dumps(o)}]}}}
        self.assertEqual(parse(raw(obj),row,'direct')[0]['target'],'individual_b')
        fenced=raw(obj);fenced['output']['message']['content'][0]['text']='```json\n'+json.dumps(obj)+'\n```'
        self.assertEqual(parse(fenced,row,'direct')[0]['target'],'individual_b')
        obj.update(target_text='Alex',evidence=[{'source':'comment','quote':'invented'}],justification='Specific person.')
        result,error,grounding=parse(raw(obj),row,'structured_rationale')
        self.assertEqual(result['target'],'individual_b');self.assertIsNone(error);self.assertFalse(grounding)
        obj['identities']=['b','b'];self.assertIsNone(parse(raw(obj),row,'structured_rationale')[0])

    def test_env_does_not_override_process_or_read_unrelated_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'.env';path.write_text('AWS_REGION=ap-southeast-2\nOTHER_SECRET=no\n')
            with patch.dict('os.environ',{'AWS_REGION':'us-west-2'},clear=True):
                load_env(path)
                import os
                self.assertEqual(os.environ['AWS_REGION'],'us-west-2');self.assertNotIn('OTHER_SECRET',os.environ)

    def test_missing_predictions_count_as_errors_and_budget_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            rows=[{'id':lang,'language':lang,'gold':'individual_b'} for lang in ('en','it','nl')]
            (run/'inputs.json').write_text(json.dumps(rows))
            (run/'plan.json').write_text(json.dumps([{'name':'x','model':'test','mode':'direct'}]))
            spent,result=records(run)
            self.assertEqual(result[0]['valid'],0);self.assertEqual(result[0]['status'],'PENDING')
            folder=run/'experiments/x'
            (folder/'events.jsonl').write_text(json.dumps({'event':'started','id':'en','attempt':'one','reserved_usd':.1})+'\n')
            spent,result=records(run)
            self.assertEqual(spent,.1);self.assertEqual(result[0]['status'],'PARTIAL')
            self.assertEqual(json.loads((folder/'metrics.json').read_text())['pooled']['invalid_count'],3)

if __name__=='__main__':unittest.main()
