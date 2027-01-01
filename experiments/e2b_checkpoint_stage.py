"""One bounded, journaled E2B evaluation slice and its watchdog.

There is deliberately no automatic restart. A stage whose dispatch was
interrupted must be reconciled using its ledger, provider receipts and guard.
This is a building block, not a complete autonomous AAR controller.
"""
import json
import fcntl
import threading
import time
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.e2b_checkpoint_plan import checkpoint_steps, GUARD_SECONDS, GUARD_RATE
from experiments.e2b_preflight import verify_e2b_template,verify_code_manifest


def reserve_stage(root,ledger,run_name,index,*,duration_seconds=3200,batch_size=2,stock=False):
    """Atomically reserve one slice and its watchdog before any dispatch."""
    steps=checkpoint_steps(run_name,duration_seconds=duration_seconds,batch_size=batch_size)
    if type(index) is not int or not 0<=index<len(steps):raise ValueError('Invalid checkpoint slice')
    if type(stock) is not bool:raise ValueError('Invalid stock flag')
    view=ledger.view()
    if view['unmeasured_operations'] or view.get('claimed_operations'):
        raise ValueError('Resolve active or unmeasured operations before starting a stage')
    root=Path(root)
    root.mkdir(parents=True,mode=0o700,exist_ok=False)
    step=steps[index];prefix=f'{run_name}-stage-{index:02d}'
    operations=[(prefix+'-guard','e2b',GUARD_SECONDS*GUARD_RATE),
                (prefix+'-job','e2b',step['reserved_e2b_usd'])]
    state={'phase':'reserving','ledger':str(ledger.path.resolve()),'index':index,'step':step,
           'guard_operation':operations[0][0],'job_operation':operations[1][0],'stock':stock}
    journal=root/'stage.json';atomic_json(journal,state)
    try:ledger.reserve_batch(operations,require_idle=True)
    except Exception:
        state['phase']='reservation_failed';atomic_json(journal,state);raise
    state['phase']='reserved';atomic_json(journal,state);return state


def execute_stage(root,ledger,*,template,panel_paths,adapter_dir,code_manifest,
                  heartbeat_seconds=30,guard_api=None,runner=None,expected_template_identity=None,stop_event=None):
    """Dispatch a reserved stage once; leave ambiguous outcomes on hold.

    The E2B-side watchdog kills its group if heartbeats stop. A failed guard,
    unknown sandbox cleanup, or failed dispatch must not be retried implicitly.
    """
    root=Path(root)
    with (root/'stage.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Stage already has an active owner') from None
        return _execute_locked(root,ledger,template=template,panel_paths=panel_paths,adapter_dir=adapter_dir,
                               code_manifest=code_manifest,heartbeat_seconds=heartbeat_seconds,guard_api=guard_api,runner=runner,
                               expected_template_identity=expected_template_identity,stop_event=stop_event)


def _execute_locked(root,ledger,*,template,panel_paths,adapter_dir,code_manifest,heartbeat_seconds,guard_api,runner,expected_template_identity,stop_event):
    from experiments import e2b_job_guard
    from experiments.e2b_eval_runner import run_evaluation
    journal=root/'stage.json';state=json.loads(journal.read_text())
    if state['phase']!='reserved':raise ValueError('Stage is not available for dispatch; reconcile first')
    if str(ledger.path.resolve())!=state['ledger']:raise ValueError('Stage ledger mismatch')
    if not Path(code_manifest).is_file():raise ValueError('Frozen code manifest required')
    verify_code_manifest(code_manifest)
    if (state.get('stock') is True and adapter_dir is not None) or (state.get('stock') is not True and (adapter_dir is None or not Path(adapter_dir).is_dir())):
        raise ValueError('Adapter does not match the stock/candidate stage')
    if type(heartbeat_seconds) not in (int,float) or not 1<=heartbeat_seconds<=60:raise ValueError('Invalid heartbeat interval')
    if stop_event is not None and stop_event.is_set():raise ValueError('Stop requested before dispatch')
    template_identity=verify_e2b_template(template)
    if expected_template_identity is not None and template_identity!=expected_template_identity:raise ValueError('Template build changed')
    guard_api=guard_api or e2b_job_guard;runner=runner or run_evaluation
    state.update(phase='starting_guard',template_identity=template_identity);atomic_json(journal,state)
    try:
        guard=guard_api.start([],root/'guard.json',ledger=ledger,operation_id=state['guard_operation'],pre_reserved=True)
    except Exception:
        state['phase']='hold_guard';atomic_json(journal,state);raise
    state.update(phase='running',guard_group=guard['guard_group']);atomic_json(journal,state)
    stop=threading.Event();failed=threading.Event()
    def keep_alive():
        next_heartbeat=time.monotonic()+heartbeat_seconds
        while not stop.wait(min(heartbeat_seconds,5)):
            try:
                if stop_event is not None and stop_event.is_set():raise RuntimeError('Stop requested')
                if time.monotonic()<next_heartbeat:continue
                view=ledger.view()
                e2b_total=view['spent']['e2b']+view['reserved_or_unmeasured']['e2b']
                if (view['unmeasured_operations'] or view['remaining_usd_proxy']<0 or
                        e2b_total>view['config']['e2b_limit_usd']):raise RuntimeError('Budget hold')
                guard_api.heartbeat(guard,[])
                next_heartbeat=time.monotonic()+heartbeat_seconds
            except Exception:
                failed.set()
                try:guard_api.heartbeat(guard,[],mode='cancel')
                except Exception:pass
                return
    thread=threading.Thread(target=keep_alive,daemon=True);thread.start();error=None;result=None
    try:
        guard_api.heartbeat(guard,[])
        if failed.is_set():raise RuntimeError('Watchdog heartbeat failed')
        step=state['step']
        result=runner(template=template,run_name=step['run_name'],kind=step['kind'],panel_paths=panel_paths,
                      receipt_path=root/'evaluation.json',output_path=root/'result.json',
                      duration_seconds=step['duration_seconds'],e2b_usd_ceiling=step['reserved_e2b_usd'],
                      adapter_dir=adapter_dir,offset=step['offset'],count=step['count'],ledger=ledger,
                      operation_id=state['job_operation'],guard_group=guard['guard_group'],
                      code_manifest=code_manifest,batch_size=step['batch_size'],pre_reserved=True,
                      expected_template_identity=template_identity)
        if result.get('status')!='completed' or result.get('sandbox_killed') is not True:
            raise RuntimeError('Evaluation or cleanup not confirmed')
        if stop_event is not None and stop_event.is_set():raise RuntimeError('Stop requested')
        if verify_e2b_template(template)!=template_identity:raise RuntimeError('Template build changed during evaluation')
    except Exception as exc:error=exc
    finally:stop.set();thread.join()
    if error is not None or failed.is_set():
        state['phase']='hold';state['error_type']=type(error).__name__ if error else 'WatchdogFailure'
        atomic_json(journal,state)
        try:guard_api.heartbeat(guard,[],mode='cancel')
        except Exception:pass
        if error is not None:raise error
        raise RuntimeError('Watchdog heartbeat failed')
    try:
        guard_api.finish(guard,ledger=ledger,receipt_path=root/'guard.json')
        view=ledger.view()
        if view['unmeasured_operations'] or any(op in view.get('claimed_operations',[]) for op in (state['guard_operation'],state['job_operation'])):
            raise RuntimeError('Stage accounting remains unresolved')
        state.update(phase='completed',result_file=str(root/'result.json'));atomic_json(journal,state)
    except Exception:
        state['phase']='hold';atomic_json(journal,state);raise
    return state
