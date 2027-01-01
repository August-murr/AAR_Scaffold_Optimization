"""Bounded draft-only research loop; does not launch training or score checkpoints."""
import json
from pathlib import Path
from experiments.basic_aar import atomic_json, propose
from experiments.e2b_research_sandbox import run_dataset_script
from experiments.research_proposal import reject_private_overlap


def run_draft(client, evidence, protected_fragments, run_dir, *, inference_credit_cap,
              e2b_usd_cap, max_attempts=2, proposer=propose, sandbox_runner=run_dataset_script,
              ledger=None, operation_prefix=None):
    """Draft, validate and optionally repair one training dataset.

    This is not a full AAR controller. Limits apply only to this draft phase;
    inference and E2B spend are estimates and other provider operations are not
    authorized here. Existing directories are never resumed automatically.
    """
    root=Path(run_dir)
    if root.exists(): raise ValueError('Run directory exists; reconcile it before retrying')
    if type(max_attempts) is not int or not 1 <= max_attempts <= 3: raise ValueError('Invalid attempt limit')
    if ledger is not None and not operation_prefix: raise ValueError('Ledger operation prefix required')
    protected_fragments=list(protected_fragments)
    reject_private_overlap(evidence,protected_fragments)
    root.mkdir(parents=True,mode=0o700)
    state={'status':'running','attempts':[], 'inference_credits':0.0, 'e2b_usd_estimate':0.0,
           'inference_credit_cap':inference_credit_cap,'e2b_usd_cap':e2b_usd_cap}
    state_path=root/'run.json'; atomic_json(state_path,state)
    current=dict(evidence)
    for number in range(1,max_attempts+1):
        model_path=root/f'model-{number:02d}.json'
        e2b_path=root/f'e2b-{number:02d}.json'
        dataset_path=root/f'dataset-{number:02d}.jsonl'
        attempt={'number':number,'status':'model_pending','model_receipt':model_path.name}
        state['attempts'].append(attempt); atomic_json(state_path,state)
        try:
            kwargs={'credit_ceiling':inference_credit_cap-state['inference_credits']}
            if ledger is not None:
                current={**current,'shared_resource_budget':ledger.view()}
                kwargs.update(ledger=ledger,operation_id=f'{operation_prefix}-model-{number}')
            reject_private_overlap(current,protected_fragments)
            input_path=root/f'input-{number:02d}.json'
            atomic_json(input_path,current)
            attempt['input_evidence']=input_path.name;atomic_json(state_path,state)
            reply=proposer(client,current,model_path,**kwargs)
        except Exception:
            state['status']='hold_model'; attempt['status']='model_failed_or_unconfirmed'; atomic_json(state_path,state)
            raise
        state['inference_credits'] += reply['cost']['credits']
        attempt['status']='sandbox_pending'; attempt['e2b_receipt']=e2b_path.name
        atomic_json(state_path,state)
        try:
            kwargs={'e2b_usd_ceiling':e2b_usd_cap-state['e2b_usd_estimate']}
            if ledger is not None: kwargs.update(ledger=ledger,operation_id=f'{operation_prefix}-sandbox-{number}')
            result=sandbox_runner(reply['proposal']['training_script'],protected_fragments,dataset_path,e2b_path,**kwargs)
        except Exception:
            detail=json.loads(e2b_path.read_text()) if e2b_path.exists() else {}
            estimated=detail.get('e2b_usd_estimate_upper_rate')
            if estimated is None:
                state['status']='hold_sandbox_unreconciled'; attempt['status']='sandbox_unreconciled'
                atomic_json(state_path,state); raise
            state['e2b_usd_estimate'] += estimated
            attempt['status']='dataset_failed'; atomic_json(state_path,state)
            if detail.get('error') != 'CommandExitException' or not detail.get('script_log_tail') or number == max_attempts:
                state['status']='hold_dataset'; atomic_json(state_path,state); raise
            current={**evidence,'previous_proposal':reply['proposal'],
                     'action':'Repair the failed program. Submit a complete corrected shorter version.',
                     'error_log':detail['script_log_tail'][-1200:]}
            continue
        state['e2b_usd_estimate'] += result['e2b_usd_estimate_upper_rate']
        attempt.update(status='dataset_ready',dataset=dataset_path.name,rows=result['rows'])
        state['status']='draft_ready'; atomic_json(state_path,state)
        return state
    raise RuntimeError('No valid dataset')
