import json
import unittest
from .run import prompt_parts, template, render, request_payload, TEMPLATE
from .identity import normalize_identities
from bedrock_bench.v2 import parse

class ProtocolTests(unittest.TestCase):
    def test_identity_sets_and_atomic_codes(self):
        for value in ('lg', 'gl', ['g','l'], ['lg'], ['g','l','g']):
            self.assertEqual(normalize_identities(value), ['l','g'])
        self.assertEqual(normalize_identities(['nb','b','lgbtqia+','g']),
                         ['g','b','nb','lgbtqia+'])
        self.assertEqual(normalize_identities('lgbtqia+'), ['lgbtqia+'])
        for value in ([], '', ['n'], ['lgx'], ['L'], [None], ['lgbtqia++']):
            with self.assertRaises(ValueError):normalize_identities(value)

    def test_compact_model_output_normalizes_without_gold(self):
        raw={'stopReason':'end_turn','output':{'message':{'content':[
            {'text':'Specific target.\n{"scope":"individual","identities":["gl"]}'}]}}}
        prediction,error,_=parse(raw,{'gold':'group_t'},'cot',normalize_identities)
        self.assertIsNone(error)
        self.assertEqual(prediction['target'],'individual_l,g')
        self.assertIn('["gl"]', raw['output']['message']['content'][0]['text'])
        self.assertIsNotNone(parse(raw,{},'cot')[1])

    def test_shared_instructions_identical_and_cot_exact(self):
        shared,outputs,_=prompt_parts()
        self.assertTrue(template('direct').startswith(shared+'\nOUTPUT\n'))
        self.assertTrue(template('cot').startswith(shared+'\nOUTPUT\n'))
        self.assertEqual(template('cot'),TEMPLATE.read_text(encoding='utf-8'))
        self.assertNotEqual(outputs['direct'],outputs['cot'])

    def test_input_and_transport_same_no_gold_leak(self):
        row={'title':'Title <COMMENT>','description':'Description','comment':'Comment','gold':'group_t'}
        for mode in ('direct','cot'):
            text=render(row,mode);self.assertIn('Title <COMMENT>',text);self.assertNotIn('group_t',text)
            body=request_payload(row,{'mode':mode},{'max_output_tokens':4096,'temperature':0})
            self.assertNotIn('system',body)
            self.assertEqual(body['inferenceConfig'],{'maxTokens':4096,'temperature':0})
            self.assertTrue(text.endswith('COMMENT:\nComment\n'))

if __name__=='__main__':unittest.main()
