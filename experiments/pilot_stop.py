"""Request a stop of the current bounded pilot; reconcile provider states afterward."""
import json
import os
from pathlib import Path
from adaption import Adaption
from e2b import Sandbox
from experiments.adaption_pilot import request_cancel
from experiments.adaption_guard import heartbeat as training_heartbeat
from experiments.e2b_job_guard import heartbeat

ROOT=Path('/workspace/scratch')


def stop():
    from experiments.pilot_tick import active_paths
    out={'training_cancel_requested':False,'evaluation_stop_requested':False,'errors':[]}
    pilot,path=active_paths();journal=pilot/'pilot.json'
    if journal.exists():
        state=json.loads(journal.read_text())
        if state['phase'] in ('training','cancellation_pending'):
            try:request_cancel(Adaption(timeout=12,max_retries=0),pilot);out['training_cancel_requested']=True
            except Exception as e:out['errors'].append('training:'+type(e).__name__)
        elif state['phase']=='training_unconfirmed':
            try:
                guard=json.loads(Path(state['guard_receipt']).read_text())
                training_heartbeat(guard,job_id=state.get('job_id'),mode='cancel')
                out['training_cancel_requested']=True
            except Exception as e:out['errors'].append('training_guard:'+type(e).__name__)
    ids=[]
    for p in ROOT.glob('e2b-*-receipt.json'):
        try:x=json.loads(p.read_text())
        except (ValueError,OSError):continue
        if x.get('kind') in ('opi','tensor-trust') and x.get('status') in ('preparing','running') and x.get('sandbox_id'):
            ids.append(x['sandbox_id'])
    if path.exists():
        guard=json.loads(path.read_text())
        if guard.get('status')=='running':
            try:heartbeat(guard,ids,mode='cancel');out['evaluation_stop_requested']=True
            except Exception as e:out['errors'].append('evaluation_guard:'+type(e).__name__)
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if path.exists() and guard.get('guard_group'):
        try:
            for item in Sandbox.list(limit=100,api_key=key).next_items():
                metadata=item.metadata or {}
                if metadata.get('purpose')=='aar-evaluation' and metadata.get('guard_group')==guard['guard_group']:
                    if item.sandbox_id not in ids:ids.append(item.sandbox_id)
        except Exception as e:out['errors'].append('evaluation_discovery:'+type(e).__name__)
    for sid in ids:
        try:Sandbox.kill(sid,api_key=key)
        except Exception as e:out['errors'].append('evaluation:'+type(e).__name__)
    out['known_evaluation_jobs']=len(ids)
    return out


if __name__=='__main__':print(json.dumps(stop()))
