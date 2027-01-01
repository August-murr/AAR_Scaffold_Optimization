"""Start and refresh a short-lived E2B watchdog for one Adaption job.

Only trusted watchdog code and an Adaption key enter this sandbox. Its dataset
must be newly created for this pilot. The watchdog attempts cancellation if
heartbeats stop, but provider and network failures prevent a hard guarantee.
"""
import os
import time
import uuid
from pathlib import Path
from experiments.basic_aar import atomic_json

TTL=240
MAX_SECONDS=1800
CONTROL='/home/user/aar-guard-control.json'
GUARD_RATE_PER_SECOND=2*.000014+8*.0000045  # conservative default VM estimate


def start_guard(dataset_id,receipt_path,*,ledger,operation_id):
    from e2b import Sandbox
    if not isinstance(dataset_id,str) or not dataset_id: raise ValueError('Dataset ID required')
    path=Path(receipt_path)
    if path.exists(): raise ValueError('Guard receipt exists; reconcile')
    e2b_key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY');adaption_key=os.environ.get('ADAPTION_API_KEY')
    if not e2b_key or not adaption_key: raise ValueError('Required provider key unavailable')
    ledger.reserve(operation_id,'e2b',MAX_SECONDS*GUARD_RATE_PER_SECOND)
    nonce='aar-guard-'+uuid.uuid4().hex
    state={'status':'creating','dataset_id':dataset_id,'sandbox_id':None,'operation_id':operation_id,
           'idempotency_key':nonce,'started_unix':time.time(),'hard_deadline_unix':time.time()+MAX_SECONDS}
    atomic_json(path,state);sandbox=None
    try:
        sandbox=Sandbox.create(timeout=TTL,api_key=e2b_key,idempotency_key=nonce,
                               envs={'ADAPTION_API_KEY':adaption_key},metadata={'purpose':'aar-training-guard'})
        state.update(sandbox_id=sandbox.sandbox_id,status='starting');atomic_json(path,state)
        sandbox.files.write('/home/user/aar_watchdog.py',(Path(__file__).parent/'adaption_watchdog.py').read_bytes())
        import json
        sandbox.files.write(CONTROL,json.dumps({'dataset_id':dataset_id,'job_id':None,'mode':'running',
                                                'hard_deadline_unix':state['hard_deadline_unix']}))
        handle=sandbox.commands.run('python3 -u /home/user/aar_watchdog.py > /tmp/aar-guard.log 2>&1',
                                    background=True,timeout=0)
        state.update(status='running',pid=handle.pid);atomic_json(path,state)
        return state
    except Exception:
        state['status']='start_unconfirmed';atomic_json(path,state)
        # Do not submit training after this error. If a sandbox exists, kill it.
        killed=False
        if sandbox is not None:
            try:killed=bool(sandbox.kill())
            except Exception:pass
        if killed: ledger.settle(operation_id,(time.time()-state['started_unix'])*GUARD_RATE_PER_SECOND,method='documented_estimate')
        else: ledger.unmeasured(operation_id)
        raise


def heartbeat(state,job_id=None,mode='running'):
    import json
    from e2b import Sandbox
    if mode not in ('running','done','cancel'): raise ValueError('Invalid guard mode')
    if time.time()>=state['hard_deadline_unix'] and mode=='running': raise RuntimeError('Guard deadline reached')
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    sandbox=Sandbox.connect(state['sandbox_id'],timeout=TTL,api_key=key)
    processes=sandbox.commands.list()
    if not any(p.pid==state['pid'] for p in processes): raise RuntimeError('Guard process is not running')
    sandbox.set_timeout(TTL)
    sandbox.files.write(CONTROL,json.dumps({'dataset_id':state['dataset_id'],'job_id':job_id,'mode':mode,
                                            'hard_deadline_unix':state['hard_deadline_unix']}))
    return sandbox


def finish_guard(state,*,ledger,receipt_path):
    sandbox=heartbeat(state,mode='done')
    try:state['guard_log_tail']=sandbox.files.read('/tmp/aar-guard.log')[-1500:]
    except Exception:state['guard_log_tail']=None
    killed=bool(sandbox.kill())
    state.update(status='stopped' if killed else 'stop_unconfirmed',sandbox_killed=killed,finished_unix=time.time())
    atomic_json(receipt_path,state)
    if killed: ledger.settle(state['operation_id'],(state['finished_unix']-state['started_unix'])*GUARD_RATE_PER_SECOND,method='documented_estimate')
    else: ledger.unmeasured(state['operation_id'])
    return state
