"""Build a matched stock baseline one supervised E2B slice at a time.

Creation is read-only apart from its journal. Dispatches require explicit
calls, the shared budget and a live watchdog. An interrupted stage is held.
"""
import fcntl
import json
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.e2b_baseline_provenance import verify_baseline
from experiments.e2b_checkpoint_controller import _digest
from experiments.e2b_checkpoint_plan import checkpoint_steps
from experiments.e2b_checkpoint_stage import reserve_stage,execute_stage
from experiments.e2b_opi_blocks import merge_opi_blocks
from experiments.e2b_preflight import verify_e2b_template,verify_code_manifest
from experiments.tensor_trust_eval import merge_chunks


def create_stock_baseline(root,ledger,*,run_name,template,panel_paths,code_manifest,duration_seconds=3200):
    checkpoint_steps(run_name,duration_seconds=duration_seconds,batch_size=2)
    if set(panel_paths)!={'opi','hijacking','extraction'}:raise ValueError('All panel paths required')
    manifest=str(Path(code_manifest).resolve());verify_code_manifest(manifest);identity=verify_e2b_template(template)
    state={'phase':'ready','next_index':0,'run_name':run_name,'ledger':str(ledger.path.resolve()),
           'template':template,'template_identity':identity,'manifest':manifest,'manifest_sha256':_digest(manifest),
           'panel_paths':{k:str(Path(v).resolve()) for k,v in panel_paths.items()},'duration_seconds':duration_seconds}
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    atomic_json(root/'baseline.json',state);return state


def advance_stock_baseline(root,ledger,*,reserve_fn=None,execute_fn=None,stop_event=None):
    root=Path(root)
    with (root/'baseline.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Baseline already has an owner') from None
        return _advance(root,ledger,reserve_fn or reserve_stage,execute_fn or execute_stage,stop_event)


def _advance(root,ledger,reserve_fn,execute_fn,stop_event):
    journal=root/'baseline.json';state=json.loads(journal.read_text())
    if state['phase']!='ready':raise ValueError('Baseline is not ready; reconcile or inspect its state')
    if stop_event is not None and stop_event.is_set():raise ValueError('Stop requested before next stage')
    if str(ledger.path.resolve())!=state['ledger'] or _digest(state['manifest'])!=state['manifest_sha256']:
        raise ValueError('Baseline ledger or evaluator manifest changed')
    verify_code_manifest(state['manifest'])
    view=ledger.view()
    if view['unmeasured_operations'] or view.get('claimed_operations'):raise ValueError('Unresolved or active provider work')
    index=state['next_index']
    if type(index) is not int or not 0<=index<=11:raise ValueError('Invalid baseline position')
    if index==11:
        state['phase']='assembling';atomic_json(journal,state)
        try:
            roots=[root/'stages'/f'{i:02d}' for i in range(11)];pairs=[];results=[]
            expected_steps=checkpoint_steps(state['run_name'],duration_seconds=state['duration_seconds'],batch_size=2)
            for i,directory in enumerate(roots):
                stage=json.loads((directory/'stage.json').read_text())
                if (stage.get('phase')!='completed' or stage.get('stock') is not True or stage.get('index')!=i or
                        stage.get('step')!=expected_steps[i] or stage.get('ledger')!=state['ledger'] or
                        stage.get('template_identity')!=state['template_identity']):raise ValueError('Baseline stage mismatch')
                for key,suffix in (('guard_operation','guard'),('job_operation','job')):
                    if stage.get(key)!=f'{state["run_name"]}-stage-{i:02d}-{suffix}' or ledger.operation(stage[key])['status']!='settled':
                        raise ValueError('Baseline stage accounting mismatch')
                result=directory/'result.json';receipt=directory/'evaluation.json';pairs.append((result,receipt))
                results.append(json.loads(result.read_text()))
            opi=merge_opi_blocks(results[:3]);tt=merge_chunks([merge_chunks(results[3:7]),merge_chunks(results[7:11])])
            opi_path=root/'opi-baseline.json';tt_path=root/'tt-baseline.json';proof_path=root/'baseline-proof.json'
            if opi_path.exists() or tt_path.exists() or proof_path.exists():raise ValueError('Baseline output already exists')
            atomic_json(opi_path,opi);atomic_json(tt_path,tt)
            verify_baseline(pairs,code_manifest=state['manifest'],opi_baseline=opi_path,tt_baseline=tt_path,
                            output=proof_path,expected_template_identity=state['template_identity'])
            state.update(phase='completed',opi_baseline=str(opi_path),tt_baseline=str(tt_path),baseline_proof=str(proof_path))
            atomic_json(journal,state);return state
        except Exception:
            state['phase']='hold_assembly';atomic_json(journal,state);raise
    if verify_e2b_template(state['template'])!=state['template_identity']:raise ValueError('Template build changed')
    stage=root/'stages'/f'{index:02d}';state['phase']='reserving_stage';atomic_json(journal,state)
    try:reserve_fn(stage,ledger,state['run_name'],index,duration_seconds=state['duration_seconds'],batch_size=2,stock=True)
    except ValueError as exc:
        state['phase']='budget_stopped' if 'budget' in str(exc).lower() or 'ceiling' in str(exc).lower() else 'hold_reservation'
        atomic_json(journal,state);raise
    except Exception:
        state['phase']='hold_reservation';atomic_json(journal,state);raise
    state['phase']='executing_stage';atomic_json(journal,state)
    try:
        options={'template':state['template'],'panel_paths':state['panel_paths'],'adapter_dir':None,
                 'code_manifest':state['manifest'],'expected_template_identity':state['template_identity']}
        if stop_event is not None:options['stop_event']=stop_event
        result=execute_fn(stage,ledger,**options)
        if result.get('phase')!='completed':raise ValueError('Stage did not complete')
        state.update(phase='ready',next_index=index+1);atomic_json(journal,state);return state
    except Exception:
        state['phase']='hold_stage';atomic_json(journal,state);raise
