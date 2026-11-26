from pathlib import Path

from baseline.labels import LABEL_DEFINITIONS, IDENTITY_CODES

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/teacher/api_system.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").replace("{{LABEL_DEFINITIONS}}", LABEL_DEFINITIONS)

SCHEMA = {
    'type':'object','additionalProperties':False,
    'properties':{
        'scope':{'type':'string','enum':['individual','group']},
        'identities':{'type':'array','items':{'type':'string','enum':list(IDENTITY_CODES)},'minItems':1},
        'target_text':{'type':'string'},
        'evidence':{'type':'array','items':{'type':'object','additionalProperties':False,
            'properties':{'source':{'type':'string','enum':['title','description','comment']},'quote':{'type':'string'}},
            'required':['source','quote']},'minItems':1},
        'justification':{'type':'string'}},
    'required':['scope','identities','target_text','evidence','justification']}
