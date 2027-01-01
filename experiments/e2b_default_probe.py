"""Create and immediately stop one bounded default E2B sandbox for preflight."""
import os
import re
import time
from pathlib import Path
from experiments.basic_aar import atomic_json
from experiments.e2b_eval_runner import E2B_HOURLY_USD

SECONDS=120
RESERVE=SECONDS*E2B_HOURLY_USD/3600


def probe(root,ledger,name):
    from e2b import Sandbox
    if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9-]{2,60}',name):raise ValueError('Invalid probe name')
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not key:raise ValueError('E2B key unavailable')
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    operation=name+'-sandbox';state={'status':'reserving','operation':operation,'sandbox_id':None};journal=root/'probe.json'
    atomic_json(journal,state);ledger.reserve_batch([(operation,'e2b',RESERVE)],require_idle=True)
    box=None;killed=False;error=None;started=None
    try:
        ledger.claim(operation,'e2b',RESERVE);state['status']='creating';atomic_json(journal,state);started=time.monotonic()
        box=Sandbox.create(timeout=SECONDS,api_key=key,idempotency_key=operation,request_timeout=20,retries=0,
                           metadata={'purpose':'aar-default-probe','probe':name})
        state['sandbox_id']=box.sandbox_id;state['status']='running';atomic_json(journal,state)
        info=box.get_info(request_timeout=15,retries=0)
        if not 1<=info.cpu_count<=4 or not 128<=info.memory_mb<=8192:raise ValueError('Unexpected sandbox resources')
        state['resources']={'cpu':info.cpu_count,'memory_mb':info.memory_mb}
    except Exception as exc:
        error=exc;state['error_type']=type(exc).__name__
        if isinstance(getattr(exc,'status_code',None),int):state['http_status']=exc.status_code
    finally:
        if box is not None:
            try:killed=bool(box.kill(request_timeout=15,retries=0))
            except Exception:killed=False
        op=ledger.operation(operation)
        if op['status']=='reserved':ledger.release_reserved(operation)
        elif op['status']=='claimed':
            if killed:ledger.settle(operation,(time.monotonic()-started)*E2B_HOURLY_USD/3600,method='documented_estimate')
            else:ledger.unmeasured(operation)
        state.update(status='completed' if error is None and killed else 'hold',sandbox_killed=killed,ledger=ledger.view())
        atomic_json(journal,state)
    if state['status']!='completed':
        if error is not None:raise error
        raise RuntimeError('Sandbox cleanup unconfirmed')
    return state
