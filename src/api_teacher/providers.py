"""Provider-specific transport and billing; Claude uses stdlib HTTPS, no retries."""
import json
import os
import urllib.request
import urllib.error
from .core import cost, payload, user_text
from .prompt import SCHEMA, SYSTEM_PROMPT

def claude_payload(row,model,max_tokens):
    return {'model':model,'system':SYSTEM_PROMPT,
        'messages':[{'role':'user','content':user_text(row)}],
        'max_tokens':max_tokens,'thinking':{'type':'disabled'},
        'output_config':{'format':{'type':'json_schema','schema':SCHEMA}}}

class ProviderError(RuntimeError):
    def __init__(self,status):
        super().__init__('Provider HTTP error');self.status_code=status

class ClaudeClient:
    def __init__(self,key):self.key=key
    def request(self,row,cfg):
        body=json.dumps(claude_payload(row,cfg['model'],cfg['max_output_tokens']),ensure_ascii=False).encode('utf-8')
        request=urllib.request.Request('https://api.anthropic.com/v1/messages',data=body,
            headers={'x-api-key':self.key,'anthropic-version':'2023-06-01','Content-Type':'application/json'},method='POST')
        try:
            with urllib.request.urlopen(request,timeout=120) as response:
                raw=json.loads(response.read().decode('utf-8'))
                raw['_request_id']=response.headers.get('request-id')
                return raw
        except urllib.error.HTTPError as exc:
            # Provider bodies are intentionally excluded from logs/exceptions.
            status=exc.code;exc.close();raise ProviderError(status) from None

class OpenAIClient:
    def __init__(self,key):
        from openai import OpenAI
        self.client=OpenAI(api_key=key,base_url='https://api.openai.com/v1',max_retries=0,timeout=120.)
    def request(self,row,cfg):
        return self.client.responses.create(**payload(row,cfg['model'],cfg['max_output_tokens'])).model_dump(mode='json')

def make_client(provider):
    if provider not in ('anthropic','openai'):raise ValueError('Unknown provider')
    env='ANTHROPIC_API_KEY' if provider=='anthropic' else 'OPENAI_API_KEY'
    key=os.environ.get(env)
    if not key:raise ValueError(f'Set {env} in the environment; never put it in source files')
    return ClaudeClient(key) if provider=='anthropic' else OpenAIClient(key)

def usage_cost(raw,price,provider):
    usage=raw.get('usage') or {}
    if 'input_tokens' not in usage or 'output_tokens' not in usage:return None
    if provider=='anthropic':
        # Anthropic input_tokens excludes cache reads and cache writes.
        cached=usage.get('cache_read_input_tokens',0)
        charged=cost(usage['input_tokens']+cached,usage['output_tokens'],price,cached)
        creation=usage.get('cache_creation') or {}
        total=usage.get('cache_creation_input_tokens',0)
        hour=creation.get('ephemeral_1h_input_tokens',0)
        short=creation.get('ephemeral_5m_input_tokens',total-hour)
        return charged+(short*1.25+hour*2)*price['input']/1e6
    cached=(usage.get('input_tokens_details') or {}).get('cached_tokens',0)
    return cost(usage['input_tokens'],usage['output_tokens'],price,cached)
