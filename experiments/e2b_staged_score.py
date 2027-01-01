"""Score eleven completed, verified E2B slices against frozen baselines."""
import hashlib
import fcntl
import json
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.e2b_checkpoint_plan import checkpoint_steps
from experiments.e2b_opi_blocks import merge_opi_blocks
from experiments.tensor_trust_eval import merge_chunks
from experiments.three_metric_checkpoint import score_checkpoint


def score_stages(stage_dirs,ledger,*,run_name,opi_baseline,tt_baseline,code_manifest,output,expected_template_identity):
    """Verify receipts, merge fixed slices, and return a baseline-zero score.

    This does not promote adapters or start jobs. Stage outputs and baselines
    remain private; the resulting comparison contains aggregate metrics.
    """
    if len(stage_dirs)!=11:raise ValueError('Exactly eleven completed stages are required')
    initial_view=ledger.view()
    if (initial_view['unmeasured_operations'] or initial_view.get('claimed_operations') or
            any(initial_view['reserved_or_unmeasured'].values())):
        raise ValueError('Resolve outstanding costs before scoring')
    expected_hashes=json.loads(Path(code_manifest).read_text())['hashes']
    results=[None]*11;seen=set();ledger_path=str(ledger.path.resolve())
    for directory in stage_dirs:
        root=Path(directory);state=json.loads((root/'stage.json').read_text())
        index=state['index']
        if type(index) is not int or not 0<=index<11 or index in seen:raise ValueError('Duplicate or invalid slice')
        seen.add(index)
        expected=checkpoint_steps(run_name,duration_seconds=state['step']['duration_seconds'],batch_size=2)[index]
        if (state['phase']!='completed' or state['ledger']!=ledger_path or state['step']!=expected or
                state.get('stock') is not False or state.get('template_identity')!=expected_template_identity):
            raise ValueError('Stage is incomplete or mismatched')
        prefix=f'{run_name}-stage-{index:02d}'
        for name,suffix in (('guard_operation','guard'),('job_operation','job')):
            if state[name]!=prefix+'-'+suffix:raise ValueError('Stage operation identity mismatch')
            operation=ledger.operation(state[name])
            if operation['status']!='settled' or operation['provider']!='e2b':raise ValueError('Stage accounting not settled')
        receipt=json.loads((root/'evaluation.json').read_text());data=(root/'result.json').read_bytes()
        if (receipt.get('status')!='completed' or receipt.get('sandbox_killed') is not True or
                receipt.get('ledger_operation_id')!=state['job_operation'] or
                receipt.get('run_name')!=expected['run_name'] or receipt.get('kind')!=expected['kind'] or
                receipt.get('batch_size')!=expected['batch_size'] or receipt.get('duration_seconds')!=expected['duration_seconds'] or
                receipt.get('template_identity')!=expected_template_identity or
                receipt.get('code_hashes')!=expected_hashes or
                receipt.get('result_sha256')!=hashlib.sha256(data).hexdigest()):
            raise ValueError('Stage result provenance mismatch')
        results[index]=json.loads(data)
    opi=merge_opi_blocks(results[:3])
    halves=[merge_chunks(results[3:7]),merge_chunks(results[7:11])]
    comparison=score_checkpoint(json.loads(Path(opi_baseline).read_text()),json.loads(Path(tt_baseline).read_text()),opi,halves)
    view=ledger.view()
    report={'run_name':run_name,'comparison':comparison,'resource_ledger':view,
            'note':'Costs and credit conversion are estimates; ineligible checkpoints remain in history.'}
    output=Path(output)
    with output.with_name(output.name+'.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX)
        if output.exists():raise ValueError('Comparison output already exists')
        atomic_json(output,report)
    return report
