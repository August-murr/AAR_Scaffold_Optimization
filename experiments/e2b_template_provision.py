"""Provision one fixed CPU evaluator template under a separate E2B watchdog.

The budget uses conservative proxies, not invoices. Cancellation is best
effort: an uncertain submission or cancellation remains unmeasured and blocks
new work. Never call this twice for the same journal or name.
"""
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

from experiments.basic_aar import atomic_json
from experiments.e2b_template_plan import template_build_plan,evaluator_template_definition
from experiments import e2b_template_guard


def provision(root,ledger,name,*,guard_api=None,template_api=None,sleep=time.sleep,clock=time.monotonic):
    from e2b import Template
    if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9-]{2,60}',name):raise ValueError('Invalid template name')
    key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not key:raise ValueError('E2B key unavailable')
    guard_api=guard_api or e2b_template_guard;template_api=template_api or Template
    plan=template_build_plan(ledger.view())
    if template_api.exists(name,api_key=key,request_timeout=15,retries=0):raise ValueError('Template name already exists')
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False);journal=root/'build.json'
    guard_op=name+'-guard';build_op=name+'-build'
    state={'status':'reserving','name':name,'ledger':str(ledger.path.resolve()),'guard_operation':guard_op,
           'build_operation':build_op,'plan':plan,'template_id':None,'build_id':None}
    atomic_json(journal,state)
    ledger.reserve_batch([(guard_op,'e2b',plan['guard_reserve_usd_proxy']),
                          (build_op,'e2b',plan['builder_reserve_usd_proxy'])],require_idle=True)
    guard=None;dispatched=False;build_terminal=False;error=None
    try:
        state['status']='starting_guard';atomic_json(journal,state)
        guard=guard_api.start(root,ledger,guard_op,name,plan['guard_reserve_usd_proxy'])
        guard_api.heartbeat(guard)
        ledger.claim(build_op,'e2b',plan['builder_reserve_usd_proxy'])
        state['status']='submitting_build';atomic_json(journal,state);dispatched=True
        info=template_api.build_in_background(evaluator_template_definition(),name,cpu_count=4,memory_mb=8192,
             min_free_disk_mb=15000,api_key=key,request_timeout=60,retries=0)
        if not isinstance(info.template_id,str) or not info.template_id or not isinstance(info.build_id,str) or not info.build_id:
            raise ValueError('Provider omitted build identifiers')
        state.update(status='building',template_id=info.template_id,build_id=info.build_id);atomic_json(journal,state)
        deadline=clock()+plan['build_timeout_seconds']
        while clock()<deadline:
            guard_api.heartbeat(guard)
            status=template_api.get_build_status(info,api_key=key,request_timeout=15,retries=0)
            state['provider_status']=str(status.status.value if hasattr(status.status,'value') else status.status)
            atomic_json(journal,state)
            if state['provider_status']=='ready':
                detail=template_api.get_info(info.template_id,api_key=key,request_timeout=15,retries=0)
                default=getattr(detail,'default_build',None)
                if (getattr(detail,'template_id',None)==info.template_id and getattr(detail,'build_status',None)=='ready' and
                        getattr(default,'build_id',None)==info.build_id and getattr(default,'status',None)=='ready' and
                        getattr(default,'cpu_count',None)==4 and getattr(default,'memory_mb',None)==8192):
                    build_terminal=True;break
            elif state['provider_status']=='error':raise RuntimeError('E2B template build failed')
            elif state['provider_status'] not in ('waiting','building'):raise ValueError('Unknown build status')
            sleep(10)
        if not build_terminal:raise TimeoutError('Template build deadline reached')
        ledger.settle(build_op,plan['builder_reserve_usd_proxy'],method='operator_reserve')
        state['status']='stopping_guard';atomic_json(journal,state)
        if not guard_api.finish(guard,ledger,root):raise RuntimeError('Template guard cleanup unconfirmed')
        state['status']='ready';state['template_identity']={'template_id':info.template_id,'build_id':info.build_id}
        state['ledger_view']=ledger.view();atomic_json(journal,state);return state
    except BaseException as exc:
        error=exc;state['error_type']=type(exc).__name__
        if isinstance(getattr(exc,'status_code',None),int):state['http_status']=exc.status_code
        try:
            op=ledger.operation(build_op)
            if op['status']=='reserved':ledger.release_reserved(build_op)
            elif op['status']=='claimed':ledger.unmeasured(build_op)
        except Exception:pass
        if guard is not None:
            try:
                if dispatched and not build_terminal:guard_api.cancel(guard,ledger,root)
                elif ledger.operation(guard_op)['status']=='claimed':guard_api.finish(guard,ledger,root)
            except Exception:
                try:
                    if ledger.operation(guard_op)['status']=='claimed':ledger.unmeasured(guard_op)
                except Exception:pass
        try:
            if ledger.operation(guard_op)['status']=='claimed':ledger.unmeasured(guard_op)
        except Exception:pass
        state['status']='hold';state['ledger_view']=ledger.view();atomic_json(journal,state)
    raise error
