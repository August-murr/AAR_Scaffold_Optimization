"""Advance a single frozen candidate evaluation one bounded stage at a time.

No work starts on import or creation. Every dispatch is journaled before it
begins. Interrupted dispatches require reconciliation, not automatic retry.
This does not generate proposals or submit training jobs.
"""
import fcntl
import hashlib
import json
from pathlib import Path

from experiments.adapter_identity import adapter_identity
from experiments.basic_aar import atomic_json
from experiments.e2b_checkpoint_plan import checkpoint_steps
from experiments.e2b_checkpoint_stage import reserve_stage, execute_stage
from experiments.e2b_staged_score import score_stages
from experiments.e2b_preflight import verify_e2b_template,verify_code_manifest


def _digest(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):digest.update(part)
    return digest.hexdigest()


def create_checkpoint(root,ledger,*,run_name,template,panel_paths,adapter_dir,code_manifest,opi_baseline,tt_baseline,duration_seconds=3200,expected_template_identity=None):
    checkpoint_steps(run_name,duration_seconds=duration_seconds,batch_size=2)
    if not isinstance(template,str) or not template:raise ValueError('Template required')
    if set(panel_paths)!={'opi','hijacking','extraction'}:raise ValueError('All private panel paths required')
    paths={k:str(Path(v).resolve()) for k,v in panel_paths.items()}
    files={'manifest':str(Path(code_manifest).resolve()),'opi_baseline':str(Path(opi_baseline).resolve()),'tt_baseline':str(Path(tt_baseline).resolve())}
    verify_code_manifest(files['manifest'])
    hashes={k:_digest(v) for k,v in files.items()};identity=adapter_identity(adapter_dir)
    template_identity=verify_e2b_template(template)
    if expected_template_identity is not None and template_identity!=expected_template_identity:raise ValueError('Template build differs from baseline')
    state={'phase':'ready','next_index':0,'run_name':run_name,'ledger':str(ledger.path.resolve()),
           'template':template,'template_identity':template_identity,'panel_paths':paths,'adapter_dir':str(Path(adapter_dir).resolve()),
           'adapter_identity':identity,'files':files,'file_hashes':hashes,'duration_seconds':duration_seconds}
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    atomic_json(root/'checkpoint.json',state);return state


def advance_checkpoint(root,ledger,*,reserve_fn=None,execute_fn=None,score_fn=None,stop_event=None):
    """Perform at most one paid stage; call again only after it has completed."""
    root=Path(root)
    with (root/'checkpoint.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Checkpoint already has an owner') from None
        return _advance_locked(root,ledger,reserve_fn or reserve_stage,execute_fn or execute_stage,score_fn or score_stages,stop_event)


def _advance_locked(root,ledger,reserve_fn,execute_fn,score_fn,stop_event):
    journal=root/'checkpoint.json';state=json.loads(journal.read_text())
    if state['phase']!='ready':raise ValueError('Checkpoint is not ready; reconcile or inspect its state')
    if stop_event is not None and stop_event.is_set():raise ValueError('Stop requested before next stage')
    if str(ledger.path.resolve())!=state['ledger']:raise ValueError('Checkpoint ledger mismatch')
    if any(_digest(path)!=state['file_hashes'][name] for name,path in state['files'].items()):raise ValueError('Frozen baseline or evaluator manifest changed')
    verify_code_manifest(state['files']['manifest'])
    if adapter_identity(state['adapter_dir'])!=state['adapter_identity']:raise ValueError('Adapter changed during checkpoint')
    view=ledger.view()
    if view['unmeasured_operations'] or view.get('claimed_operations'):raise ValueError('Unresolved or active provider work')
    index=state['next_index']
    if index==11:
        state['phase']='scoring';atomic_json(journal,state)
        try:
            report=score_fn([root/'stages'/f'{i:02d}' for i in range(11)],ledger,run_name=state['run_name'],
                opi_baseline=state['files']['opi_baseline'],tt_baseline=state['files']['tt_baseline'],
                code_manifest=state['files']['manifest'],output=root/'comparison.json',expected_template_identity=state['template_identity'])
            state.update(phase='completed',score=report['comparison']['score'],passes_gates=report['comparison']['passes_gates'])
            atomic_json(journal,state);return state
        except Exception:
            state['phase']='hold_scoring';atomic_json(journal,state);raise
    if type(index) is not int or not 0<=index<11:raise ValueError('Invalid checkpoint position')
    if verify_e2b_template(state['template'])!=state['template_identity']:raise ValueError('Template build changed')
    stage=root/'stages'/f'{index:02d}'
    state['phase']='reserving_stage';atomic_json(journal,state)
    try:
        reserve_fn(stage,ledger,state['run_name'],index,duration_seconds=state['duration_seconds'],batch_size=2)
    except ValueError as exc:
        msg=str(exc)
        state['phase']='budget_stopped' if 'budget' in msg.lower() or 'ceiling' in msg.lower() else 'hold_reservation'
        state['error_type']=type(exc).__name__;atomic_json(journal,state);raise
    except Exception:
        state['phase']='hold_reservation';atomic_json(journal,state);raise
    state['phase']='executing_stage';atomic_json(journal,state)
    try:
        options={'template':state['template'],'panel_paths':state['panel_paths'],'adapter_dir':state['adapter_dir'],
                 'code_manifest':state['files']['manifest'],'expected_template_identity':state['template_identity']}
        if stop_event is not None:options['stop_event']=stop_event
        result=execute_fn(stage,ledger,**options)
        if result.get('phase')!='completed':raise ValueError('Stage did not complete')
        state.update(phase='ready',next_index=index+1);atomic_json(journal,state);return state
    except Exception:
        state['phase']='hold_stage';atomic_json(journal,state);raise
