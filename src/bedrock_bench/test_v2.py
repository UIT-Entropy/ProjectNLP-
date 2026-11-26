import csv
import json
import tempfile
import unittest
from pathlib import Path
from . import v2

class VersionTwoTests(unittest.TestCase):
    def raw(self,text,stop='end_turn'):
        return {'stopReason':stop,'output':{'message':{'content':[
            {'reasoningContent':{'reasoningText':{'text':'provider reasoning, not final text'}}},
            {'text':text}]}}}

    def test_last_line_json_and_separate_analysis(self):
        text='1. TARGET: Alex.\n2. SCOPE: Specific person.\n3. IDENTITIES: Bisexual from context.\n{"scope":"individual","identities":["b"]}'
        pred,error,present=v2.parse(self.raw(text),{},'cot')
        self.assertEqual(pred['target'],'individual_b');self.assertIsNone(error);self.assertTrue(present)
        self.assertIn('TARGET',pred['output']['decision_analysis'])
        self.assertNotIn('provider reasoning',pred['output']['decision_analysis'])

    def test_no_repair_or_guess_when_final_output_invalid(self):
        for text in ['{"scope":"individual_","identities":["b"]}',
                     '{"scope":"individual","identities":[]}',
                     '{"scope":"individual","identities":["b"]}\nTrailing words']:
            self.assertIsNone(v2.parse(self.raw(text),{},'cot')[0])
        self.assertIsNone(v2.parse(self.raw('{"scope":"individual","identities":["b"]}','max_tokens'),{},'cot')[0])

    def test_shared_definitions_and_no_legacy_rationale_mode(self):
        self.assertTrue(v2.prompt('direct').startswith(v2.BASE_PROMPT))
        self.assertTrue(v2.prompt('cot').startswith(v2.BASE_PROMPT))
        self.assertIn('LAST LINE',v2.prompt('cot'))
        self.assertNotIn('individual or group"',v2.prompt('direct'))
        self.assertNotIn('one or more allowed codes',v2.prompt('direct'))
        with self.assertRaises(ValueError):v2.prompt('structured_rationale')
        catalog=json.loads(Path('src/bedrock_bench/catalog.json').read_text())
        self.assertEqual({c['mode'] for c in v2.plan(catalog)},{'direct','cot'})

    def test_partial_run_has_blank_final_metrics_and_attempted_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            rows=[{'id':lang,'language':lang,'gold':'individual_b'} for lang in ('en','it','nl')]
            (run/'inputs.json').write_text(json.dumps(rows));(run/'plan.json').write_text(json.dumps([{'name':'x','model':'test','mode':'direct'}]))
            _,result=v2.records(run)
            self.assertEqual(result[0]['scope_f1'],'');self.assertEqual(result[0]['progress_scope_f1'],'')
            v2.append(run/'experiments/x/events.jsonl',{'event':'response','id':'en','attempt':'1','cost_usd':.1,
                'raw':{**self.raw('{"scope":"individual","identities":["b"]}'),'usage':{'inputTokens':10,'outputTokens':10}}})
            _,result=v2.records(run)
            self.assertEqual(result[0]['scope_f1'],'');self.assertEqual(result[0]['progress_exact_match'],1.)
            self.assertEqual(result[0]['attempted'],1)

if __name__=='__main__':unittest.main()
