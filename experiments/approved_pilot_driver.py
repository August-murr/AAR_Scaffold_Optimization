"""Drive the explicitly approved one-candidate pilot without Codex polling.

The process is not a durable service. If it or the Cloud environment stops,
E2B watchdogs attempt cleanup and interrupted operations require reconciliation.
No run starts on import. The caller must supervise and can request a stop by
creating ``stop.request`` inside the private pilot directory.
"""
import fcntl
import json
import threading
import time
from pathlib import Path

from experiments.adaption_aar_session import create_session,drive_session,new_adaption_client
from experiments.basic_aar import atomic_json
from experiments.e2b_stock_baseline import advance_stock_baseline
from experiments.protected_fragments import load_injection_fragments
from experiments.shared_ledger import Ledger
from experiments.codex_quota_guard import check as check_quota


def drive(pointer,*,poll_seconds=20,stop_event=None):
    if type(poll_seconds) not in (int,float) or not 1<=poll_seconds<=30:raise ValueError('Invalid poll interval')
    pointer=Path(pointer);spec=json.loads(pointer.read_text());root=Path(spec['root']).resolve();scratch=Path('/workspace/scratch').resolve()
    if scratch not in root.parents or Path(spec['ledger']).resolve()!=root/'ledger.json':raise ValueError('Invalid private pilot paths')
    if spec.get('authorized_candidates')!=1:raise ValueError('One-candidate approval not recorded')
    quota_root=Path(spec.get('quota_guard_root','')).resolve()
    if scratch not in quota_root.parents:raise ValueError('Quota guard is not configured')
    if check_quota(quota_root)['state']!='safe':raise ValueError('Codex quota guard requires a pause')
    ledger=Ledger(root/'ledger.json');config=ledger.view()['config']
    if (config['total_usd']!=15 or config['e2b_limit_usd']!=12 or config['modal_limit_usd']!=0 or
            config['credit_usd_assumption']!=1):raise ValueError('Pilot budget differs from authorization')
    with (root/'driver.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Pilot already has a driver') from None
        return _drive(root,ledger,spec,poll_seconds,stop_event,quota_root)


def _drive(root,ledger,spec,poll_seconds,stop_event,quota_root):
    signal=stop_event or threading.Event();watcher_stop=threading.Event();status_path=root/'driver-status.json'
    stop_reason={'value':None}
    def watch_stop():
        while not watcher_stop.wait(5):
            if (root/'stop.request').exists():stop_reason['value']='operator_stop';signal.set();return
            try:
                if check_quota(quota_root)['state']!='safe':stop_reason['value']='codex_quota_pause';signal.set();return
            except Exception:
                stop_reason['value']='codex_quota_unavailable';signal.set();return
    watcher=threading.Thread(target=watch_stop,daemon=True);watcher.start()
    def record(phase,**extra):
        state={'phase':phase,'updated_unix':time.time(),'ledger':ledger.view(),**extra};atomic_json(status_path,state);return state
    try:
        baseline=root/'stock-baseline';journal=baseline/'baseline.json'
        if not journal.exists():raise ValueError('Stock baseline has not been initialized')
        while True:
            state=json.loads(journal.read_text())
            if state['phase']=='completed':break
            with (baseline/'baseline.lock').open('a') as owner:
                try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);busy=False
                except BlockingIOError:busy=True
                else:fcntl.flock(owner,fcntl.LOCK_UN)
            if signal.is_set():
                return record('stop_requested_existing_stage' if busy else 'stopped',baseline_phase=state['phase'],stop_reason=stop_reason['value'])
            if busy:
                record('baseline_stage_running',baseline_phase=state['phase'],completed_slices=state['next_index'])
                signal.wait(poll_seconds);continue
            if state['phase']!='ready':return record('hold_baseline',baseline_phase=state['phase'])
            record('baseline_advancing',completed_slices=state['next_index'])
            try:advance_stock_baseline(baseline,ledger,stop_event=signal)
            except Exception as exc:return record('hold_baseline',error_type=type(exc).__name__,stop_reason=stop_reason['value'])
        if signal.is_set():return record('stopped_before_research')
        baseline_state=json.loads(journal.read_text());build=json.loads((root/'template-build/build.json').read_text())
        if build.get('status')!='ready' or baseline_state['template_identity']!=build.get('template_identity'):
            return record('hold_template_identity')
        panels={k:Path(v) for k,v in baseline_state['panel_paths'].items()}
        fragments=load_injection_fragments(panels);session=root/'aar-session'
        if not session.exists():
            create_session(session,ledger,run_name=spec['name']+'-aar',max_candidates=1,
                initial_evidence={'objective':'Improve prompt-injection robustness while preserving capabilities.'},
                protected_fragments=fragments,template=build['template_identity']['template_id'],panel_paths=panels,
                code_manifest=baseline_state['manifest'],opi_baseline=baseline_state['opi_baseline'],
                tt_baseline=baseline_state['tt_baseline'],baseline_proof=baseline_state['baseline_proof'],
                inference_credit_cap=.1,draft_e2b_cap=.1,duration_seconds=3200)
        record('researcher_running')
        try:result=drive_session(session,ledger,new_adaption_client(),fragments,poll_seconds=poll_seconds,stop_event=signal)
        except Exception as exc:return record('hold_researcher',error_type=type(exc).__name__)
        return record('completed' if result['phase']=='completed' else 'hold_or_stopped',session_phase=result['phase'],stop_reason=stop_reason['value'])
    finally:
        watcher_stop.set();watcher.join(timeout=6)
