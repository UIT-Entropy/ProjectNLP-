"""Continue planned confirmation without retrying uncertain pilot requests."""
import json
from data_curation.survey_prompts import RUN,common,report,run_batch,save,lock_run


def main():
    common.load_env();common.verify(RUN)
    cfg=json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    prompts=json.loads((RUN/'prompts.json').read_text(encoding='utf-8'))
    with lock_run(RUN):
        _,_,summaries=report()
        cases=[s for s in summaries if s['phase']=='dev50' and s['attempted']==s['n']]
        if len(cases)!=4:raise ValueError('All four pilot conditions must have attempted every row')
        winner=max(cases,key=lambda s:(s['score'],s['exact_match'],-len(prompts[s['variant']])))['variant']
        save(RUN/'selection.json',dict(winner=winner,criterion=cfg['selection'],
            failure_policy='Every attempted row scored, including failed/uncertain requests. No retries; compact has one connection error.'))
        for variant in dict.fromkeys(('baseline',winner)):
            run_batch('hold60',variant,cfg,prompts[variant])
        report();print('Confirmation completed; production prompt unchanged.',flush=True)


if __name__=='__main__':main()
