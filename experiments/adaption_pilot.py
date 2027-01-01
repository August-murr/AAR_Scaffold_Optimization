"""One guarded Adaption training checkpoint, not an autonomous study controller.

Provider data-processing and training costs are provisional voucher-based
reserves until actual charges can be reconciled. Never retry an ambiguous
submission automatically. A watchdog attempts cancellation if monitoring stops.
"""
import hashlib
import json
import time
import uuid
from pathlib import Path
from experiments.adaption_guard import start_guard, heartbeat, finish_guard
from experiments.basic_aar import atomic_json, validate_proposal
from experiments.research_proposal import validate_dataset

BASE_MODEL='Qwen/Qwen3.5-2B'
OP_RESERVE_CREDITS=.1
TERMINAL={'succeeded','failed','cancelled'}


def balance(client,ledger,state,point):
    quote=client.datasets.invent(estimate=True,domains=['medical'],rows=10)
    value=quote.available_credits
    if quote.estimate is not True or quote.id is not None or value is None:
        raise ValueError('Adaption balance estimate unavailable')
    view=ledger.observe_balance(value)
    state.setdefault('balance_samples',[]).append({'point':point,'available_credits':value,'at_unix':time.time()})
    if view['remaining_usd_proxy']<0: raise ValueError('Shared budget exceeded after balance observation')
    return value


def upload_dataset(client,ledger,root,dataset_path,proposal,protected_fragments):
    root=Path(root)
    if root.exists():raise ValueError('Pilot exists; reconcile before retry')
    proposal=validate_proposal(proposal);payload=Path(dataset_path).read_bytes()
    rows=validate_dataset(payload,protected_fragments)
    root.mkdir(parents=True,mode=0o700);journal=root/'pilot.json';pilot='pilot-'+uuid.uuid4().hex
    state={'id':pilot,'phase':'initializing','dataset_sha256':hashlib.sha256(payload).hexdigest(),
           'rows':len(rows),'proposal':{'name':proposal['name'],'hypothesis':proposal['hypothesis'],
           'lora_rank':proposal['lora_rank'],'learning_rate':proposal['learning_rate']},'balance_samples':[]}
    atomic_json(journal,state)
    try:
        balance(client,ledger,state,'before-upload');atomic_json(journal,state)
        ledger.reserve(pilot+'-upload','adaption',OP_RESERVE_CREDITS)
        state['phase']='uploading';atomic_json(journal,state)
        dataset=client.datasets.upload_file(dataset_path,name='AAR baseline '+pilot,processing_mode='raw',
                    column_mapping={'prompt':'prompt','completion':'completion'})
        state.update(phase='dataset_processing',dataset_id=dataset.dataset_id);atomic_json(journal,state)
    except Exception:
        if state['phase']=='uploading':
            ledger.unmeasured(pilot+'-upload');state['phase']='upload_unconfirmed'
        else:state['phase']='hold'
        atomic_json(journal,state);raise
    return state


def poll_dataset(client,ledger,root):
    journal=Path(root)/'pilot.json';state=json.loads(journal.read_text())
    if state['phase']!='dataset_processing':raise ValueError('Pilot is not processing a dataset')
    remote=client.datasets.get_status(state['dataset_id'])
    if remote.status not in TERMINAL and remote.status!='succeeded':return state
    ledger.settle(state['id']+'-upload',OP_RESERVE_CREDITS,method='voucher_reserve')
    try:balance(client,ledger,state,'after-upload')
    except Exception:
        state['phase']='hold';atomic_json(journal,state);raise
    state['phase']='dataset_ready' if remote.status=='succeeded' else 'dataset_failed'
    atomic_json(journal,state);return state


def launch_training(client,ledger,root):
    root=Path(root);journal=root/'pilot.json';state=json.loads(journal.read_text())
    if state['phase']!='dataset_ready':raise ValueError('Dataset not ready or submission needs reconciliation')
    guard_path=root/'guard.json';guard=start_guard(state['dataset_id'],guard_path,ledger=ledger,operation_id=state['id']+'-guard')
    try:
        heartbeat(guard)
        ledger.reserve(state['id']+'-train','adaption',OP_RESERVE_CREDITS)
    except Exception:
        finish_guard(guard,ledger=ledger,receipt_path=guard_path);raise
    state.update(phase='training_submitting',guard_receipt=str(guard_path),training_idempotency=state['id']+'-train')
    atomic_json(journal,state)
    try:
        p=state['proposal'];remote=client.autoscientist.create(dataset_id=state['dataset_id'],model=BASE_MODEL,
          training_method='instruction',max_iterations=1,augmentation_domain_rows=0,augmentation_general_rows=0,
          hyperparams={'training_type':'lora','n_epochs':1,'lora_r':p['lora_rank'],'lora_alpha':2*p['lora_rank'],
                       'learning_rate':p['learning_rate'],'train_on_inputs':False},idempotency_key=state['training_idempotency'])
        state.update(phase='training',job_id=remote.id);atomic_json(journal,state)
        heartbeat(guard,job_id=remote.id)
    except Exception:
        # The provider may have accepted the request: do not resubmit or kill
        # the watchdog. It will discover jobs under the uniquely created dataset.
        ledger.unmeasured(state['id']+'-train')
        state['phase']='training_unconfirmed';atomic_json(journal,state)
        try:heartbeat(guard,job_id=state.get('job_id'),mode='cancel')
        except Exception:pass
        raise
    return state


def poll_training(client,ledger,root):
    root=Path(root);journal=root/'pilot.json';state=json.loads(journal.read_text())
    if state['phase'] not in ('training','cancellation_pending'):raise ValueError('No active training job')
    guard_path=Path(state['guard_receipt']);guard=json.loads(guard_path.read_text())
    try:
        heartbeat(guard,job_id=state['job_id'],mode='cancel' if state['phase']=='cancellation_pending' else 'running')
        state.setdefault('heartbeat_unix',[]).append(time.time())
    except Exception:
        # Loss of the guard must stop work, even if cancellation itself fails.
        state['phase']='cancellation_pending';atomic_json(journal,state)
        try:client.autoscientist.cancel(state['job_id'])
        finally:raise
    remote=client.autoscientist.get(state['job_id'])
    state['provider_status']=remote.status
    if remote.status=='succeeded' and not remote.download_available:
        # The provider can expose the result asynchronously after training.
        state['awaiting_download']=True;atomic_json(journal,state)
        return state
    if remote.status not in TERMINAL and state['phase']=='training':
        try:balance(client,ledger,state,'during-training')
        except Exception:
            state['phase']='cancellation_pending';state['cancel_reason']='Budget or Adaption balance unavailable'
            atomic_json(journal,state)
            try:client.autoscientist.cancel(state['job_id'])
            finally:
                try:heartbeat(guard,job_id=state['job_id'],mode='cancel')
                except Exception:pass
            raise
    if remote.status in TERMINAL:
        ledger.settle(state['id']+'-train',OP_RESERVE_CREDITS,method='voucher_reserve')
        try:balance(client,ledger,state,'after-training')
        except Exception:
            state['phase']='hold';atomic_json(journal,state)
            try:finish_guard(guard,ledger=ledger,receipt_path=guard_path)
            except Exception:pass
            raise
        state.update(phase='trained' if remote.status=='succeeded' and remote.download_available else 'training_terminal',
                     download_available=bool(remote.download_available),finished_unix=time.time())
        atomic_json(journal,state)
        finish_guard(guard,ledger=ledger,receipt_path=guard_path)
    atomic_json(journal,state);return state


def request_cancel(client,root,reason='Operator requested stop'):
    """Request cancellation while keeping the watchdog alive until confirmed."""
    root=Path(root);journal=root/'pilot.json';state=json.loads(journal.read_text())
    if state['phase'] not in ('training','cancellation_pending') or not state.get('job_id'):
        raise ValueError('No known active training job')
    state.update(phase='cancellation_pending',cancel_reason=reason)
    atomic_json(journal,state)
    guard=json.loads(Path(state['guard_receipt']).read_text())
    try:heartbeat(guard,job_id=state['job_id'],mode='cancel')
    except Exception:pass
    client.autoscientist.cancel(state['job_id'])
    return state


def export_checkpoint(client,ledger,root,target):
    """Fetch a terminal adapter without Modal, holding an explicit cost reserve."""
    from experiments.export_adaption_local import download_adapter
    root=Path(root);journal=root/'pilot.json';state=json.loads(journal.read_text())
    if state['phase']!='trained' or not state.get('download_available'):
        raise ValueError('No completed checkpoint is available')
    operation=state['id']+'-download'
    ledger.reserve(operation,'adaption',OP_RESERVE_CREDITS)
    state['phase']='exporting';atomic_json(journal,state)
    try:
        manifest=download_adapter(client,state['job_id'],target)
        ledger.settle(operation,OP_RESERVE_CREDITS,method='operator_reserve')
        state.update(phase='checkpoint_ready',adapter_path=str(Path(target)),adapter_manifest=manifest)
        balance(client,ledger,state,'after-export')
        atomic_json(journal,state)
        return state
    except Exception:
        # The provider may have processed a download; retain an unmeasured
        # reserve if no result was committed. Do not retry automatically.
        current=ledger.view()
        if operation not in current['unmeasured_operations']:
            try:ledger.unmeasured(operation)
            except ValueError:pass  # already settled; the journal still holds
        state['phase']='export_unconfirmed';atomic_json(journal,state)
        raise
