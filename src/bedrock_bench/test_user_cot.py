import unittest
from .user_cot import TEMPLATE, render, payload
from .v2 import parse

class ExactPromptTests(unittest.TestCase):
    def test_only_input_placeholders_change(self):
        row={'title':'Title with <COMMENT>','description':'Description','comment':'Comment','gold':'group_g'}
        expected=TEMPLATE.read_text(encoding='utf-8').replace('<TITLE>','Title with PLACEHOLDER').replace('<DESCRIPTION>','Description').replace('<COMMENT>','Comment').replace('PLACEHOLDER','<COMMENT>')
        self.assertEqual(render(row),expected)
        body=payload(row,4096)
        self.assertNotIn('system',body)
        self.assertEqual(body['messages'][0]['content'][0]['text'],render(row))
        self.assertNotIn('group_g',render(row))

    def test_summary_then_final_json(self):
        raw={'stopReason':'end_turn','output':{'message':{'content':[{'text':'A specific person is attacked. The context establishes bisexuality.\n{"scope":"individual","identities":["b"]}'}]}}}
        prediction,error,present=parse(raw,{},'cot')
        self.assertIsNone(error);self.assertTrue(present);self.assertEqual(prediction['target'],'individual_b')

if __name__=='__main__':unittest.main()
