"""Refresh both pilot watchdogs once; never starts new paid work."""
import json
import os
from pathlib import Path
from adaption import Adaption
from e2b import Sandbox
from experiments.adaption_pilot import poll_training
from experiments.e2b_job_guard import heartbeat
from experiments.shared_ledger import Ledger

ROOT=Path('/workspace/scratch')


def active_paths():
    pointer=ROOT/'aar-active-pilot.json'
    if not pointer.exists():return ROOT/'aar-one-checkpoint-retry',ROOT/'aar-eval-guard-v3.json'
    config=json.loads(pointer.read_text())
    pilot=Path(config['pilot_root']).resolve();guard=Path(config['eval_guard']).resolve()
    if ROOT.resolve() not in pilot.parents or ROOT.resolve() not in guard.parents:
        raise ValueError('Active pilot paths must remain in the workspace scratch directory')
    return pilot,guard


def tick():
    ledger=Ledger(ROOT/'aar-e2b-pilot-ledger.json');result={};errors=[]
    pilot,guard_path=active_paths();journal=pilot/'pilot.json'
    pointer=ROOT/'aar-active-pilot.json'
    prefixes=json.loads(pointer.read_text()).get('eval_prefixes',[]) if pointer.exists() else []
    if journal.exists():
        s=json.loads(journal.read_text())
        if s['phase'] in ('training','cancellation_pending'):
            try:s=poll_training(Adaption(timeout=12,max_retries=0),ledger,pilot)
            except Exception as e:errors.append('training:'+type(e).__name__)
        result['training_phase']=s['phase'];result['training_status']=s.get('provider_status')
    ids=[]
    for p in ROOT.glob('e2b-*-receipt.json'):
        try:x=json.loads(p.read_text())
        except (ValueError,OSError):continue
        if x.get('kind') in ('opi','tensor-trust') and x.get('status') in ('preparing','running') and x.get('sandbox_id'):
            ids.append(x['sandbox_id'])
        if (x.get('status') in ('failed','creation_unconfirmed') and not x.get('reconciliation')
                and any(x.get('run_name','').startswith(prefix) for prefix in prefixes)):
            errors.append('evaluation_failed:'+x['run_name'])
    if guard_path.exists():
        guard=json.loads(guard_path.read_text())
        if guard['status']=='running':
            try:heartbeat(guard,ids)
            except Exception as e:
                errors.append('evaluation_guard:'+type(e).__name__)
                key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
                for sandbox_id in ids:
                    try:Sandbox.kill(sandbox_id,api_key=key)
                    except Exception:errors.append('evaluation_cancel_unconfirmed')
    result['evaluation_jobs']=len(ids)
    view=ledger.view();result['total_usd_proxy_with_reserves']=view['total_usd_proxy_including_reserves']
    result['remaining_usd_proxy']=view['remaining_usd_proxy']
    result['unmeasured_operations']=view['unmeasured_operations']
    if view['remaining_usd_proxy']<0 or view['unmeasured_operations'] or errors:
        from experiments.pilot_stop import stop
        result['budget_stop_requested']=True
        result['stop_result']=stop()
    result['errors']=errors
    return result


if __name__=='__main__':print(json.dumps(tick()))
