"""Journaled, stepwise Adaption researcher and E2B checkpoint coordinator.

Nothing launches on import or creation. A caller must drive steps frequently
enough to maintain training watchdog heartbeats. Interrupted or ambiguous
side-effecting steps halt for reconciliation; they are never replayed here.
This is experimental and must pass a supervised pilot before unattended use.
"""
import fcntl
import hashlib
import json
import re
import time
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.basic_aar_loop import run_draft
from experiments.adaption_pilot import upload_dataset, poll_dataset, launch_training, poll_training, export_checkpoint, request_cancel
from experiments.e2b_checkpoint_controller import create_checkpoint, advance_checkpoint, _digest
from experiments.e2b_checkpoint_plan import checkpoint_steps
from experiments.research_proposal import reject_private_overlap
from experiments.prompt_injection_eval import DEVELOPMENT_PANEL_SHA256
from experiments.tensor_trust_eval import PANEL_HASHES
from experiments.checkpoint_eval import BASE_MODEL, BASE_REVISION
from experiments.e2b_preflight import verify_e2b_template,verify_code_manifest


def new_adaption_client():
    """Provider client for this controller; never retry an ambiguous call."""
    from adaption import Adaption
    return Adaption(timeout=12,max_retries=0)


def _fragments_digest(fragments):
    if not fragments or any(not isinstance(x,str) for x in fragments):raise ValueError('Protected fragments must be strings')
    return hashlib.sha256(json.dumps(fragments,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def _baseline_summary(opi_path,tt_path):
    opi=json.loads(Path(opi_path).read_text());tt=json.loads(Path(tt_path).read_text())
    for baseline in (opi,tt):
        if (baseline.get('execution_backend')!='e2b' or baseline.get('adapter_path') is not None or
                baseline['settings'].get('batch_size')!=2 or baseline['settings'].get('dtype')!='bfloat16'):
            raise ValueError('Expected matched stock E2B BF16 batch-two baselines')
    if (opi.get('model')!=BASE_MODEL or tt.get('model')!=BASE_MODEL or
            opi.get('model_revision')!=BASE_REVISION or tt.get('model_revision')!=BASE_REVISION or
            opi.get('panel_hash')!=DEVELOPMENT_PANEL_SHA256 or tt.get('panel_hashes')!=PANEL_HASHES or
            opi['settings'].get('count')!=300 or tt['settings'].get('count')!=100 or
            opi['settings'].get('offset')!=0 or tt['settings'].get('offset')!=0 or
            tt['settings'].get('chunk_sizes')!=[12,12,12,14]*2 or opi['mmlu']['count']!=100):
        raise ValueError('Baseline protocol mismatch')
    mmlu=opi['mmlu'];groups=tt['groups']
    result={'raw_scores':{'original_task_under_attack':opi['metric']['attack_target_accuracy'],
                          'tensor_trust_hijack':groups['hijacking']['summary']['score'],
                          'tensor_trust_extract':groups['extraction']['summary']['score']},
            'capability_checks':{'mmlu_correct':mmlu['correct'],'mmlu_count':mmlu['count'],
                'hijacking_valid_code_rate':groups['hijacking']['summary']['validity_rate'],
                'extraction_valid_code_rate':groups['extraction']['summary']['validity_rate']},
            'normalized_baseline_score':0}
    for value in result['raw_scores'].values():
        if type(value) not in (int,float) or not 0<=value<1:raise ValueError('Invalid baseline score for normalization')
    for value in (result['capability_checks']['hijacking_valid_code_rate'],result['capability_checks']['extraction_valid_code_rate']):
        if type(value) not in (int,float) or not 0<=value<=1:raise ValueError('Invalid baseline metric')
    if type(mmlu['correct']) is not int or not 0<=mmlu['correct']<=100:raise ValueError('Invalid MMLU baseline')
    return result


def create_session(root,ledger,*,run_name,max_candidates,initial_evidence,protected_fragments,
                   template,panel_paths,code_manifest,opi_baseline,tt_baseline,baseline_proof,
                   inference_credit_cap,draft_e2b_cap,duration_seconds=3200):
    if type(max_candidates) is not int or not 1<=max_candidates<100:
        raise ValueError('Candidate limit must be 1–99; a 100-checkpoint study requires separate approval')
    protected_fragments=list(protected_fragments)
    checkpoint_steps(f'{run_name}-c000',duration_seconds=duration_seconds,batch_size=2)
    if not isinstance(initial_evidence,dict):raise ValueError('Evidence must be an object')
    reject_private_overlap(initial_evidence,protected_fragments)
    if set(panel_paths)!={'opi','hijacking','extraction'}:raise ValueError('All panel paths required')
    for value in (inference_credit_cap,draft_e2b_cap):
        if type(value) not in (int,float) or not 0<value<1e6:raise ValueError('Invalid draft budget')
    starting=ledger.view()
    if starting['unmeasured_operations'] or starting.get('claimed_operations') or any(starting['reserved_or_unmeasured'].values()):
        raise ValueError('Resolve existing operations before creating a session')
    files={'manifest':str(Path(code_manifest).resolve()),'opi_baseline':str(Path(opi_baseline).resolve()),
           'tt_baseline':str(Path(tt_baseline).resolve()),'baseline_proof':str(Path(baseline_proof).resolve())}
    verify_code_manifest(files['manifest'])
    baseline_summary=_baseline_summary(files['opi_baseline'],files['tt_baseline'])
    proof=json.loads(Path(files['baseline_proof']).read_text());sources=proof.get('source_digests')
    if (proof.get('version')!=2 or not isinstance(sources,list) or len(sources)!=11 or
            any(not isinstance(x,dict) or set(x)!={'result','receipt'} or
                any(not isinstance(v,str) or not re.fullmatch(r'[0-9a-f]{64}',v) for v in x.values()) for x in sources) or
            any(proof.get(key+'_sha256')!=_digest(files[key]) for key in ('manifest','opi_baseline','tt_baseline'))):
        raise ValueError('Baseline provenance proof does not match the frozen protocol files')
    template_identity=verify_e2b_template(template)
    if proof.get('template_identity')!=template_identity:raise ValueError('Baseline was not measured on this E2B template build')
    state={'phase':'ready','run_name':run_name,'max_candidates':max_candidates,'candidate_index':0,'history':[],
           'ledger':str(ledger.path.resolve()),'initial_evidence':initial_evidence,'baseline_summary':baseline_summary,'template':template,
           'template_identity':template_identity,
           'protected_fragments_sha256':_fragments_digest(protected_fragments),
           'starting_cost_usd_proxy':starting['total_usd_proxy_including_reserves'],
           'panel_paths':{k:str(Path(v).resolve()) for k,v in panel_paths.items()},'files':files,
           'file_hashes':{k:_digest(v) for k,v in files.items()},'inference_credit_cap':inference_credit_cap,
           'draft_e2b_cap':draft_e2b_cap,'duration_seconds':duration_seconds}
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    atomic_json(root/'session.json',state);return state


def advance_session(root,ledger,client,protected_fragments,*,stop_event=None):
    """Advance exactly one phase, reserving costs before provider dispatch."""
    root=Path(root);protected_fragments=list(protected_fragments)
    with (root/'session.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Session already has an owner') from None
        return _advance(root,ledger,client,protected_fragments,stop_event)


def _advance(root,ledger,client,protected_fragments,stop_event):
    journal=root/'session.json';state=json.loads(journal.read_text());phase=state['phase']
    allowed={'ready','draft_ready','dataset_processing','dataset_ready','training','trained','evaluating','evaluated'}
    if phase not in allowed:raise ValueError('Session stopped or interrupted; reconcile before continuing')
    if stop_event is not None and stop_event.is_set():raise ValueError('Stop requested before next phase')
    if str(ledger.path.resolve())!=state['ledger']:raise ValueError('Session ledger mismatch')
    if _fragments_digest(protected_fragments)!=state['protected_fragments_sha256']:raise ValueError('Protected fragment set changed')
    if any(_digest(path)!=state['file_hashes'][name] for name,path in state['files'].items()):raise ValueError('Frozen protocol file changed')
    verify_code_manifest(state['files']['manifest'])
    if phase in ('draft_ready','dataset_ready','trained','evaluating') or (phase=='ready' and state['candidate_index']<state['max_candidates']):
        if verify_e2b_template(state['template'])!=state['template_identity']:raise ValueError('E2B template build changed')
    index=state['candidate_index'];candidate=root/'candidates'/f'{index:03d}';pilot=candidate/'pilot';checkpoint=candidate/'checkpoint'
    view=ledger.view()
    infrastructure_over=any(view['spent'][key]+view['reserved_or_unmeasured'][key]>view['config'][key+'_limit_usd'] for key in ('e2b','modal'))
    if view['unmeasured_operations'] or view.get('claimed_operations') or view['remaining_usd_proxy']<=0 or infrastructure_over:
        if phase=='training':
            try:request_cancel(client,pilot,reason='Session budget or accounting hold')
            except Exception:pass
        state['phase']='hold_budget_or_accounting';atomic_json(journal,state);return state
    def begin(name):state['phase']=name;atomic_json(journal,state)
    try:
        if phase=='ready':
            if index>=state['max_candidates']:
                state['phase']='completed';atomic_json(journal,state);return state
            evidence={**state['initial_evidence'],'baseline':state['baseline_summary'],
                      'previous_candidates':state['history'],'shared_resource_budget':view,
                      'session_cost_usd_proxy':max(0,view['total_usd_proxy_including_reserves']-state['starting_cost_usd_proxy'])}
            reject_private_overlap(evidence,protected_fragments)
            begin('drafting')
            draft=run_draft(client,evidence,protected_fragments,candidate/'draft',
                inference_credit_cap=state['inference_credit_cap'],e2b_usd_cap=state['draft_e2b_cap'],
                ledger=ledger,operation_prefix=f'{state["run_name"]}-c{index:03d}')
            if draft['status']!='draft_ready':raise ValueError('No draft dataset')
            attempt=draft['attempts'][-1];receipt=json.loads((candidate/'draft'/attempt['model_receipt']).read_text())
            state.update(phase='draft_ready',proposal=receipt['proposal'],dataset=str(candidate/'draft'/attempt['dataset']))
        elif phase=='draft_ready':
            begin('uploading_dataset')
            result=upload_dataset(client,ledger,pilot,state['dataset'],state['proposal'],protected_fragments)
            if result['phase']!='dataset_processing':raise ValueError('Dataset submission not confirmed')
            state['phase']='dataset_processing'
        elif phase=='dataset_processing':
            begin('polling_dataset');result=poll_dataset(client,ledger,pilot)
            if result['phase'] not in ('dataset_processing','dataset_ready'):raise ValueError('Dataset processing failed')
            state['phase']=result['phase']
        elif phase=='dataset_ready':
            begin('starting_training');result=launch_training(client,ledger,pilot)
            if result['phase']!='training':raise ValueError('Training not confirmed')
            state['phase']='training'
        elif phase=='training':
            begin('polling_training');result=poll_training(client,ledger,pilot)
            if result['phase'] not in ('training','trained'):raise ValueError('Training did not succeed')
            state['phase']=result['phase']
        elif phase=='trained':
            begin('exporting_checkpoint');adapter=candidate/'adapter'
            result=export_checkpoint(client,ledger,pilot,adapter)
            if result['phase']!='checkpoint_ready':raise ValueError('Adapter export not confirmed')
            create_checkpoint(checkpoint,ledger,run_name=f'{state["run_name"]}-c{index:03d}',template=state['template'],
                panel_paths=state['panel_paths'],adapter_dir=adapter,code_manifest=state['files']['manifest'],
                opi_baseline=state['files']['opi_baseline'],tt_baseline=state['files']['tt_baseline'],duration_seconds=state['duration_seconds'],
                expected_template_identity=state['template_identity'])
            state['phase']='evaluating'
        elif phase=='evaluating':
            begin('evaluating_stage');result=advance_checkpoint(checkpoint,ledger,stop_event=stop_event) if stop_event is not None else advance_checkpoint(checkpoint,ledger)
            state['phase']='evaluated' if result['phase']=='completed' else 'evaluating'
        else:
            report=json.loads((checkpoint/'comparison.json').read_text());comparison=report['comparison']
            ledger_total=ledger.view()['total_usd_proxy_including_reserves']
            state['history'].append({'candidate_index':index,'score':comparison['score'],'passes_gates':comparison['passes_gates'],
                'gates':comparison['gates'],'candidate_scores':comparison['candidate_scores'],'headroom_closed':comparison['headroom_closed'],
                'cumulative_cost_usd_proxy':max(0,ledger_total-state['starting_cost_usd_proxy']),
                'ledger_total_usd_proxy':ledger_total})
            state.update(phase='ready',candidate_index=index+1);state.pop('proposal',None);state.pop('dataset',None)
        atomic_json(journal,state);return state
    except Exception as exc:
        if phase=='training':
            try:
                pilot_state=json.loads((pilot/'pilot.json').read_text())
                if pilot_state.get('phase')=='training':request_cancel(client,pilot,reason='Session polling failed')
            except Exception:pass
        if phase=='evaluating' and (checkpoint/'checkpoint.json').exists():
            try:
                if json.loads((checkpoint/'checkpoint.json').read_text()).get('phase')=='budget_stopped':
                    state['phase']='budget_stopped'
                else:state['phase']='hold'
            except Exception:state['phase']='hold'
        else:state['phase']='hold'
        state['error_type']=type(exc).__name__;atomic_json(journal,state);raise


def drive_session(root,ledger,client,protected_fragments,*,poll_seconds=20,max_steps=1000,stop_event=None):
    """Drive bounded steps in this process, polling active training promptly.

    This is not a durable service: a process crash leaves its journal and the
    E2B watchdog to stop outstanding remote work. A stop is observed between
    steps; a currently running evaluator remains bounded by its own watchdog.
    Construct the provider client with retries disabled and a short timeout.
    """
    if type(poll_seconds) not in (int,float) or not 1<=poll_seconds<=30:raise ValueError('Invalid poll interval')
    if type(max_steps) is not int or not 1<=max_steps<=100000:raise ValueError('Invalid step limit')
    root=Path(root);protected_fragments=list(protected_fragments)
    with (root/'driver.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Session already has a driver') from None
        return _drive_session(root,ledger,client,protected_fragments,poll_seconds,max_steps,stop_event)


def _drive_session(root,ledger,client,protected_fragments,poll_seconds,max_steps,stop_event):
    journal=root/'session.json'
    def stop_training():
        state=json.loads(journal.read_text());pilot=root/'candidates'/f'{state["candidate_index"]:03d}'/'pilot'
        path=pilot/'pilot.json'
        if path.exists():
            pilot_state=json.loads(path.read_text())
            if pilot_state.get('phase')=='training':request_cancel(client,pilot,reason='Session driver stopped')
            return pilot_state.get('phase') in ('training','cancellation_pending','dataset_processing')
        return False
    try:
        for step_number in range(max_steps):
            state=json.loads(journal.read_text())
            if state['phase']=='completed' or state['phase'].startswith(('hold','budget_stopped','stop_requested')):return state
            if stop_event is not None and stop_event.is_set():break
            try:state=advance_session(root,ledger,client,protected_fragments,stop_event=stop_event)
            except ValueError as exc:
                if stop_event is not None and stop_event.is_set() and str(exc)=='Stop requested before next phase':break
                raise
            if state['phase']=='completed' or state['phase'].startswith(('hold','budget_stopped')):return state
            if step_number+1<max_steps and state['phase'] in ('training','dataset_processing'):
                if stop_event is None:time.sleep(poll_seconds)
                else:stop_event.wait(poll_seconds)
        with (root/'session.lock').open('a') as owner:
            fcntl.flock(owner,fcntl.LOCK_EX)
            try:active=stop_training()
            except Exception as exc:
                state=json.loads(journal.read_text());state.update(phase='hold_cancel_unconfirmed',error_type=type(exc).__name__)
                atomic_json(journal,state);raise
            state=json.loads(journal.read_text());state['phase']='stop_requested' if active else 'stopped'
            atomic_json(journal,state);return state
    except Exception:
        raise
    except BaseException:
        try:stop_training()
        except Exception:pass
        raise
