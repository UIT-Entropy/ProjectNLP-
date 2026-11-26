import argparse
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from .core import append, cost, payload, report, response_prediction, save, validate
from .cli import execute
from .providers import claude_payload, usage_cost, make_client

def examples():
    return [{'id':lang,'language':lang,'title':'Alex','description':'Alex is gay. Café.',
             'comment':'Alex is awful.','gold':'individual_g'} for lang in ('en','it','nl')]

def annotation():
    return {'scope':'individual','identities':['g'],'target_text':'Alex',
            'evidence':[{'source':'comment','quote':'Alex is awful.'}],'justification':'The attack is directed at Alex.'}

def response():
    return {'status':'completed','model':'fake','output':[{'type':'message','content':[
        {'type':'output_text','text':json.dumps(annotation())}]}],
        'usage':{'input_tokens':100,'output_tokens':50,'input_tokens_details':{'cached_tokens':0}}}

class APIControls(unittest.TestCase):
    def test_claude_payload_and_response(self):
        row=examples()[0];body=claude_payload(row,'claude-sonnet-4-6',512)
        self.assertEqual(body['thinking'],{'type':'disabled'})
        self.assertEqual(body['output_config']['format']['type'],'json_schema')
        self.assertNotIn('gold',body['messages'][0]['content'])
        self.assertNotIn('store',body)
        raw={'type':'message','stop_reason':'end_turn','content':[{'type':'text','text':json.dumps(annotation())}]}
        pred,error=response_prediction(raw,row)
        self.assertEqual(pred['target'],'individual_g');self.assertIsNone(error)
        raw['stop_reason']='max_tokens'
        self.assertIsNone(response_prediction(raw,row)[0])
        raw['stop_reason']='refusal'
        self.assertEqual(response_prediction(raw,row)[1],'refusal')

    def test_claude_usage_cache_accounting(self):
        price={'input':3,'cached_input':.3,'output':15}
        raw={'usage':{'input_tokens':100,'output_tokens':20,'cache_read_input_tokens':50,
            'cache_creation_input_tokens':20,'cache_creation':{'ephemeral_5m_input_tokens':10,'ephemeral_1h_input_tokens':10}}}
        self.assertAlmostEqual(usage_cost(raw,price,'anthropic'),.0007125)

    def test_claude_transport_mock_and_key_routing(self):
        import io
        raw={'type':'message','stop_reason':'end_turn','content':[]}
        class Reply(io.BytesIO):headers={'request-id':'test-id'}
        with patch.dict(os.environ,{'ANTHROPIC_API_KEY':'fake-only-for-test'}),patch('urllib.request.urlopen') as send:
            send.return_value=Reply(json.dumps(raw).encode())
            client=make_client('anthropic')
            result=client.request(examples()[0],{'model':'claude-sonnet-4-6','max_output_tokens':512})
            self.assertEqual(result['_request_id'],'test-id')
            request=send.call_args.args[0]
            self.assertEqual(request.full_url,'https://api.anthropic.com/v1/messages')
            self.assertEqual(request.get_header('X-api-key'),'fake-only-for-test')

    def test_no_gold_in_payload(self):
        data=payload(examples()[0],'test',512)
        self.assertEqual(set(json.loads(data['input'])),{'language','title','description','comment'})
        self.assertNotIn('gold',data['input'])
        self.assertFalse(data['store'])

    def test_evidence_and_taxonomy_validation(self):
        obj=annotation();self.assertEqual(validate(obj,examples()[0]),'individual_g')
        bad=copy.deepcopy(obj);bad['evidence'][0]['quote']='invented'
        with self.assertRaises(ValueError):validate(bad,examples()[0])
        bad=copy.deepcopy(obj);bad['identities']=['g','g']
        with self.assertRaises(ValueError):validate(bad,examples()[0])

    def test_refusal_and_incomplete_are_not_predictions(self):
        raw={'status':'completed','output':[{'content':[{'type':'refusal','refusal':'no'}]}]}
        self.assertEqual(response_prediction(raw,examples()[0]),(None,'refusal'))
        self.assertEqual(response_prediction({'status':'incomplete'},examples()[0]),(None,'incomplete_response'))

    def test_cached_token_cost(self):
        self.assertAlmostEqual(cost(100,20,{'input':2,'cached_input':.2,'output':10},cached_tokens=50),.00031)

    def test_partial_metrics_keep_all_rows_and_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);save(run/'config.json',{'model':'fake','split':'test'})
            append(run/'events.jsonl',{'event':'started','id':'en','attempt':'x','reserved_usd':.1})
            m,_=report(run,examples())
            self.assertEqual(m['coverage'],{'total':3,'attempted':1,'valid':0})
            self.assertEqual(m['pooled']['invalid_count'],3)
            self.assertEqual(m['cost']['budget_accounted_usd'],.1)
            append(run/'events.jsonl',{'event':'response','id':'en','attempt':'x','charged_usd':.01,'raw':response()})
            m,_=report(run,examples());self.assertEqual(m['coverage']['valid'],1)
            self.assertEqual(m['cost']['budget_accounted_usd'],.01)

    def test_budget_and_resume_with_mock_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);save(run/'config.json',{'model':'fake','split':'test','max_output_tokens':512,
                'price':{'input':.75,'cached_input':.075,'output':4.5}})
            save(run/'inputs.json',examples())
            args=argparse.Namespace(run=run,max_usd=1.,max_requests=1)
            with patch('api_teacher.cli.verify'),patch.dict(os.environ,{'OPENAI_API_KEY':'fake-for-unit-test'}),patch('openai.OpenAI') as client:
                client.return_value.responses.create.return_value.model_dump.return_value=response()
                execute(args);self.assertEqual(client.return_value.responses.create.call_count,1)
                # Attempted row is not called again; next row is called.
                execute(args);self.assertEqual(client.return_value.responses.create.call_count,2)
                args.max_usd=.000001
                execute(args);self.assertEqual(client.return_value.responses.create.call_count,2)

if __name__=='__main__':unittest.main()
