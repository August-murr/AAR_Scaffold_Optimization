"""Manage a short-lived E2B watchdog for one unique template build."""
import json
import os
import time
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.e2b_job_guard import RATE
from experiments.e2b_template_plan import GUARD_SECONDS

CONTROL='/home/user/template-guard-control.json'
STATUS='/home/user/template-guard-status.json'
TTL=240


def _key():
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not key:raise ValueError('E2B key unavailable')
    return key


def _write(box,state,mode):
    box.files.write(CONTROL,json.dumps({'template_name':state['template_name'],'deadline':state['deadline_unix'],'mode':mode}),request_timeout=15)


def start(root,ledger,operation,template_name,reserve):
    from e2b import Sandbox
    root=Path(root);journal=root/'guard.json';key=_key()
    if journal.exists():raise ValueError('Existing guard; reconcile before retry')
    ledger.claim(operation,'e2b',reserve)
    state={'status':'creating','operation':operation,'template_name':template_name,'sandbox_id':None,
           'started_unix':time.time(),'deadline_unix':time.time()+GUARD_SECONDS}
    atomic_json(journal,state);box=None;killed=False
    try:
        box=Sandbox.create(timeout=TTL,api_key=key,idempotency_key=operation,request_timeout=20,retries=0,
                           envs={'E2B_API_KEY':key},metadata={'purpose':'aar-template-guard','operation':operation})
        state.update(status='starting',sandbox_id=box.sandbox_id);atomic_json(journal,state)
        info=box.get_info(request_timeout=15,retries=0)
        if not 1<=info.cpu_count<=2 or not 128<=info.memory_mb<=8192:raise ValueError('Unexpected guard resources')
        box.files.write('/home/user/template_watchdog.py',(Path(__file__).parent/'e2b_template_watchdog.py').read_bytes(),request_timeout=15)
        _write(box,state,'running')
        proc=box.commands.run('python3 -u /home/user/template_watchdog.py > /tmp/template-watchdog.log 2>&1',background=True,timeout=0,request_timeout=15)
        state['pid']=proc.pid;atomic_json(journal,state)
        deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            try:status=json.loads(box.files.read(STATUS,request_timeout=10))['status']
            except Exception:status=None
            if status=='ready':state['status']='running';atomic_json(journal,state);return state
            if status=='preflight_failed':raise RuntimeError('Template watchdog cannot reach E2B API')
            time.sleep(2)
        raise TimeoutError('Template watchdog did not become ready')
    except Exception:
        state['status']='start_unconfirmed';atomic_json(journal,state)
        if box is not None:
            try:killed=bool(box.kill(request_timeout=15,retries=0))
            except Exception:pass
        if killed:ledger.settle(operation,(time.time()-state['started_unix'])*RATE,method='documented_estimate')
        else:ledger.unmeasured(operation)
        raise


def heartbeat(state,mode='running'):
    from e2b import Sandbox
    if mode not in ('running','done','cancel'):raise ValueError('Invalid guard mode')
    if mode=='running' and time.time()>=state['deadline_unix']:raise RuntimeError('Guard deadline reached')
    box=Sandbox.connect(state['sandbox_id'],timeout=TTL,api_key=_key(),request_timeout=15,retries=0)
    if not any(p.pid==state['pid'] for p in box.commands.list(request_timeout=15)):
        raise RuntimeError('Template watchdog stopped')
    box.set_timeout(TTL,request_timeout=15,retries=0);_write(box,state,mode);return box


def finish(state,ledger,root):
    box=heartbeat(state,'done');killed=bool(box.kill(request_timeout=15,retries=0))
    state.update(status='stopped' if killed else 'stop_unconfirmed',sandbox_killed=killed,finished_unix=time.time())
    atomic_json(Path(root)/'guard.json',state)
    if killed:ledger.settle(state['operation'],(state['finished_unix']-state['started_unix'])*RATE,method='documented_estimate')
    else:ledger.unmeasured(state['operation'])
    return killed


def cancel(state,ledger,root):
    """Ask the watchdog to attempt deletion; do not claim build termination."""
    box=heartbeat(state,'cancel');deadline=time.monotonic()+110;finished=False
    while time.monotonic()<deadline:
        try:
            status=json.loads(box.files.read(STATUS,request_timeout=10))['status']
            if status=='cancellation_attempted':finished=True;break
        except Exception:pass
        time.sleep(5)
    if not finished:
        ledger.unmeasured(state['operation']);state['status']='cancel_unconfirmed';atomic_json(Path(root)/'guard.json',state)
        return False
    killed=bool(box.kill(request_timeout=15,retries=0))
    state.update(status='stopped_after_cancel' if killed else 'stop_unconfirmed',sandbox_killed=killed,finished_unix=time.time())
    atomic_json(Path(root)/'guard.json',state)
    if killed:ledger.settle(state['operation'],(state['finished_unix']-state['started_unix'])*RATE,method='documented_estimate')
    else:ledger.unmeasured(state['operation'])
    return killed
