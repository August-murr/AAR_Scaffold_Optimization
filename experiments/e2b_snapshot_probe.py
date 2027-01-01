"""Bounded filesystem-snapshot capability probe; never retries ambiguity.

All sandbox lifetimes are capped by E2B. Snapshot metering and storage prices
are not known, so a conservative operator reserve is retained when successful.
The caller must reconcile an uncertain create, snapshot, or cleanup before
launching more work. No provider key is passed into either sandbox.
"""
import os
import re
import time
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.e2b_eval_runner import E2B_HOURLY_USD

SECONDS=120
SANDBOX_RESERVE=SECONDS*E2B_HOURLY_USD/3600
SNAPSHOT_RESERVE=.05


def probe(root,ledger,name):
    from e2b import Sandbox,Template
    if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9-]{2,60}',name):raise ValueError('Invalid snapshot name')
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not key:raise ValueError('E2B key unavailable')
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    ids={k:name+'-'+k for k in ('source','snapshot','clone')}
    state={'status':'reserving','operations':ids,'snapshot_name':name,'snapshot_id':None,'sandboxes':{}}
    journal=root/'probe.json';atomic_json(journal,state)
    ledger.reserve_batch([(ids['source'],'e2b',SANDBOX_RESERVE),(ids['snapshot'],'e2b',SNAPSHOT_RESERVE),
                          (ids['clone'],'e2b',SANDBOX_RESERVE)],require_idle=True)
    source=clone=None;snapshot_id=None;started={};finished={};killed={};boxes={};snapshot_deleted=False;error=None
    def save(status):state['status']=status;atomic_json(journal,state)
    def launch(kind,template=None):
        ledger.claim(ids[kind],'e2b',SANDBOX_RESERVE);save('creating_'+kind);started[kind]=time.monotonic()
        box=Sandbox.create(template,timeout=SECONDS,cpu_count=4,memory_mb=8192,api_key=key,
                           idempotency_key=ids[kind],request_timeout=20,retries=0,metadata={'purpose':'aar-snapshot-probe'})
        boxes[kind]=box
        state['sandboxes'][kind]=box.sandbox_id;atomic_json(journal,state)
        info=box.get_info(request_timeout=15)
        if info.cpu_count!=4 or info.memory_mb!=8192:raise ValueError('Unexpected sandbox resources')
        return box
    def cleanup(kind,box):
        if box is None or kind in killed:return
        try:killed[kind]=bool(box.kill(request_timeout=15,retries=0))
        except Exception:killed[kind]=False
        finished[kind]=time.monotonic()
    try:
        source=launch('source')
        ledger.claim(ids['snapshot'],'e2b',SNAPSHOT_RESERVE);save('creating_snapshot')
        snapshot=source.create_snapshot(name=name,mode='filesystem',request_timeout=45,retries=0)
        snapshot_id=snapshot.snapshot_id;state['snapshot_id']=snapshot_id;save('snapshot_created')
        cleanup('source',source);source=None
        if not killed.get('source'):raise RuntimeError('Source sandbox cleanup unconfirmed')
        info=Template.get_info(snapshot_id,api_key=key,request_timeout=15)
        build=getattr(info,'default_build',None)
        identity={'template_id':getattr(info,'template_id',None),'build_id':getattr(build,'build_id',None)}
        if (any(not isinstance(v,str) or not v for v in identity.values()) or getattr(info,'build_status',None)!='ready'
                or getattr(build,'status',None)!='ready'):
            raise ValueError('Snapshot lacks a ready template build identity')
        state['template_identity']=identity;atomic_json(journal,state)
        clone=launch('clone',snapshot_id)
        if clone.get_info(request_timeout=15).template_id!=identity['template_id']:raise ValueError('Snapshot template identity mismatch')
        save('verified')
    except Exception as exc:
        error=exc;state['error_type']=type(exc).__name__
        if isinstance(getattr(exc,'status_code',None),int):state['http_status']=exc.status_code
    finally:
        cleanup('source',boxes.get('source'));cleanup('clone',boxes.get('clone'))
        if snapshot_id:
            try:snapshot_deleted=bool(Sandbox.delete_snapshot(snapshot_id,api_key=key,request_timeout=15,retries=0))
            except Exception:snapshot_deleted=False
        for kind in ('source','clone'):
            op=ledger.operation(ids[kind]);status=op['status']
            if status=='reserved':ledger.release_reserved(ids[kind])
            elif status=='claimed':
                if killed.get(kind):ledger.settle(ids[kind],(finished[kind]-started[kind])*E2B_HOURLY_USD/3600,method='documented_estimate')
                else:ledger.unmeasured(ids[kind])
        op=ledger.operation(ids['snapshot'])
        if op['status']=='reserved':ledger.release_reserved(ids['snapshot'])
        elif op['status']=='claimed':
            if snapshot_deleted:ledger.settle(ids['snapshot'],SNAPSHOT_RESERVE,method='operator_reserve')
            else:ledger.unmeasured(ids['snapshot'])
        state.update(status='completed' if error is None and snapshot_deleted and all(killed.get(k) for k in ('source','clone')) else 'hold',
                     sandbox_cleanup=killed,snapshot_deleted=snapshot_deleted,ledger=ledger.view())
        atomic_json(journal,state)
    if state['status']!='completed':
        if error is not None:raise error
        raise RuntimeError('Snapshot probe cleanup unconfirmed')
    return state
