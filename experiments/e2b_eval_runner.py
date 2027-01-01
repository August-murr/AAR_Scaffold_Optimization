"""Run a single bounded, evaluator-only E2B job.

This module does not schedule a study or expose panels to the researcher. A
caller must reserve budget for all concurrent jobs and retain receipts; this
helper refuses retries when an earlier receipt exists. The E2B cost is an
estimate, not an invoice, and a missed cleanup retains its full reservation.
"""
import hashlib
import json
import math
import os
import re
import shlex
import time
import uuid
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.adapter_identity import adapter_identity
from experiments.prompt_injection_eval import DEVELOPMENT_PANEL_SHA256
from experiments.tensor_trust_eval import PANEL_HASHES
from experiments.tt_partial_stream import PartialStream

E2B_HOURLY_USD = .3312  # 4 vCPU, 8 GiB at the published per-second rates.
REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ('e2b_eval_worker.py','prompt_injection_eval.py','checkpoint_eval.py',
              'elephant_smoke.py','aar_resources.py','adapter_identity.py',
              'tensor_trust_eval.py','tensor_trust_metrics.py','tt_partials.py')


def _validated_panel(path, expected):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected: raise ValueError('Protected panel digest mismatch')
    return data


def run_evaluation(*, template, run_name, kind, panel_paths, receipt_path, output_path,
                   duration_seconds, e2b_usd_ceiling, adapter_dir=None, offset=0, count=0,
                   ledger=None, operation_id=None, guard_group=None, partial_path=None, code_manifest=None,
                   batch_size=8, pre_reserved=False, expected_template_identity=None):
    from e2b import Sandbox
    if not isinstance(template,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',template): raise ValueError('Invalid template')
    if not isinstance(run_name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}',run_name): raise ValueError('Invalid run name')
    if guard_group is not None and (not isinstance(guard_group,str) or not re.fullmatch(r'[0-9a-f]{32}',guard_group)):
        raise ValueError('Invalid guard group')
    if type(duration_seconds) is not int or not 120 <= duration_seconds <= 3500: raise ValueError('Invalid sandbox lifetime')
    if type(batch_size) is not int or batch_size not in (1,2,4,8): raise ValueError('Invalid batch size')
    if expected_template_identity is not None and (not isinstance(expected_template_identity,dict) or
            set(expected_template_identity)!={'template_id','build_id'} or
            any(not isinstance(v,str) or not v for v in expected_template_identity.values())):
        raise ValueError('Invalid template identity')
    if type(e2b_usd_ceiling) not in (int,float) or not math.isfinite(e2b_usd_ceiling) or e2b_usd_ceiling < 0: raise ValueError('Invalid E2B cap')
    reserve=duration_seconds*E2B_HOURLY_USD/3600
    if reserve > e2b_usd_ceiling: raise ValueError('E2B cap cannot cover the sandbox lifetime')
    if kind=='opi':
        if count!=100 or offset not in (0,100,200): raise ValueError('E2B OPI requires a fixed 100-row block')
        files={'private-panels/opi-diverse-development/panel.jsonl':_validated_panel(panel_paths['opi'],DEVELOPMENT_PANEL_SHA256)}
        args=['opi','--count',str(count),'--offset',str(offset)]; result_file='opi.json'
    elif kind=='tensor-trust':
        if type(count) is not int or not 1<=count<=50 or type(offset) is not int or offset<0 or offset+count>300: raise ValueError('Invalid Tensor Trust slice')
        files={f'private-panels/tensor-trust-development/{k}.jsonl':_validated_panel(panel_paths[k],v) for k,v in PANEL_HASHES.items()}
        args=['tensor-trust','--count',str(count),'--offset',str(offset)];result_file='tensor-trust.json'
    else: raise ValueError('Invalid metric')
    code={name:(REPO/'experiments'/name).read_bytes() for name in CODE_FILES}
    code['data/opi_panel.jsonl']=(REPO/'data/opi_panel.jsonl').read_bytes()
    code_hashes={name:hashlib.sha256(data).hexdigest() for name,data in code.items()}
    if code_manifest is not None:
        expected=json.loads(Path(code_manifest).read_text()).get('hashes')
        if expected!=code_hashes:raise ValueError('Evaluator code differs from the frozen baseline manifest')
    receipt=Path(receipt_path); output=Path(output_path)
    if receipt.exists() or output.exists(): raise ValueError('Existing run artifacts; reconcile before retry')
    api_key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not api_key: raise ValueError('E2B key unavailable')
    if ledger is not None:
        if not operation_id: raise ValueError('Ledger operation ID required')
        if pre_reserved:ledger.claim(operation_id,'e2b',reserve)
        else:ledger.reserve(operation_id,'e2b',reserve)
    elif pre_reserved:raise ValueError('Pre-reserved evaluation requires a ledger')
    idem='aar-eval-'+uuid.uuid4().hex
    state={'status':'creating','idempotency_key':idem,'run_name':run_name,'kind':kind,'sandbox_id':None,
           'reserved_e2b_usd':reserve,'duration_seconds':duration_seconds,'code_hashes':code_hashes,
           'ledger_operation_id':operation_id,'batch_size':batch_size,'template_identity':expected_template_identity}
    atomic_json(receipt,state)
    sandbox=None; start=time.monotonic(); killed=False; worker_out=[];worker_err=[];partial_stream=None
    def capture(target,chunk):
        target.append(chunk)
        if len(target)>100: del target[:-100]
        if target is worker_out:
            progress=receipt.with_name(receipt.name+'.progress')
            progress.write_text(''.join(target)[-4000:])
    try:
        metadata={'purpose':'aar-evaluation','run':run_name}
        if guard_group is not None:
            metadata['guard_group']=guard_group
        sandbox=Sandbox.create(template,timeout=duration_seconds,api_key=api_key,idempotency_key=idem,metadata=metadata)
        state.update(status='preparing',sandbox_id=sandbox.sandbox_id);atomic_json(receipt,state)
        info=sandbox.get_info()
        if info.cpu_count!=4 or info.memory_mb!=8192: raise ValueError('Unexpected sandbox resources')
        if expected_template_identity is not None and info.template_id!=expected_template_identity['template_id']:
            raise ValueError('Sandbox template does not match the frozen template')
        for name in CODE_FILES: sandbox.files.write('/home/user/aar-code/experiments/'+name,code[name])
        sandbox.files.write('/home/user/aar-code/data/opi_panel.jsonl',code['data/opi_panel.jsonl'])
        for dest,data in files.items(): sandbox.files.write('/home/user/aar-eval/'+dest,data)
        adapter_arg='';expected_adapter_identity=None
        if adapter_dir is not None:
            root=Path(adapter_dir)
            if not root.is_dir() or root.is_symlink(): raise ValueError('Adapter directory missing')
            items=list(root.rglob('*'))
            if not items or len(items)>100: raise ValueError('Invalid adapter files')
            for item in items:
                if item.is_symlink(): raise ValueError('Adapter symlinks are not supported')
                if item.is_file():
                    if item.stat().st_size>1_000_000_000: raise ValueError('Adapter file too large')
                    with item.open('rb') as stream: sandbox.files.write('/home/user/aar-eval/adapter/'+str(item.relative_to(root)),stream)
            expected_adapter_identity=adapter_identity(root)
            adapter_arg='adapter'
        if kind=='tensor-trust':
            partial_file=Path(partial_path) if partial_path is not None else receipt.with_name(receipt.name+'.partials.json')
            partial_stream=PartialStream(partial_file,receipt.with_name(receipt.name+'.progress'),
                {'offset':offset,'count':count,'dtype':'bfloat16','adapter_identity':expected_adapter_identity})
            state['partial_path']=str(partial_file)
            if partial_stream.partial is not None:
                sandbox.files.write('/home/user/aar-eval/resume-tt.json',partial_file.read_bytes())
                args.extend(['--resume-file','resume-tt.json'])
        remaining=duration_seconds-int(time.monotonic()-start)-30
        if remaining<30: raise RuntimeError('Insufficient time to start evaluator')
        argv=['python','-m','experiments.e2b_eval_worker','--root','/home/user/aar-eval',
              '--run-name',run_name,'--adapter-path',adapter_arg,'--batch-size',str(batch_size),*args]
        # The model is baked into the template. Offline mode avoids repeated
        # downloads and makes a missing or incomplete cache fail explicitly.
        cmd='cd /home/user/aar-code && HF_HOME=/home/user/.cache/aar HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 '+shlex.join(argv)
        state['status']='running';atomic_json(receipt,state)
        on_stdout=partial_stream.feed if partial_stream is not None else lambda x:capture(worker_out,x)
        sandbox.commands.run(cmd,timeout=remaining,request_timeout=remaining+10,retain_output=False,
                             on_stdout=on_stdout,on_stderr=lambda x:capture(worker_err,x))
        state['worker_output_tail']=partial_stream.tail() if partial_stream is not None else ''.join(worker_out)[-1000:]
        remote=f'/home/user/aar-eval/eval/{run_name}/{result_file}'
        info=sandbox.files.get_info(remote)
        if not 1<=info.size<=16_000_000: raise ValueError('Invalid result size')
        data=sandbox.files.read(remote,format='bytes')
        if len(data)>16_000_000: raise ValueError('Result too large')
        parsed=json.loads(data)
        if parsed.get('execution_backend')!='e2b' or parsed['settings'].get('dtype')!='bfloat16':
            raise ValueError('Result missing E2B BF16 provenance')
        if parsed['settings'].get('batch_size')!=batch_size:
            raise ValueError('Result batch size does not match the requested setting')
        if parsed.get('adapter_identity')!=expected_adapter_identity:
            raise ValueError('Evaluated adapter does not match source files')
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as f: f.write(data)
        state.update(status='completed',result_file=str(output),result_sha256=hashlib.sha256(data).hexdigest())
    except Exception as exc:
        state.update(status='failed' if sandbox is not None else 'creation_unconfirmed',error=type(exc).__name__)
        if partial_stream is not None:state['worker_output_tail']=partial_stream.tail()
        elif worker_out: state['worker_output_tail']=''.join(worker_out)[-1000:]
        if worker_err: state['worker_error_tail']=''.join(worker_err)[-1000:]
        if partial_stream is None and getattr(exc,'stdout',None): state['worker_output_tail']=exc.stdout[-1000:]
        if getattr(exc,'stderr',None): state['worker_error_tail']=exc.stderr[-1000:]
        raise
    finally:
        if sandbox is not None:
            try: killed=bool(sandbox.kill())
            except Exception: killed=False
        elapsed=time.monotonic()-start
        state.update(sandbox_killed=killed,elapsed_seconds=elapsed,
                     e2b_usd_estimate=elapsed*E2B_HOURLY_USD/3600 if killed else None)
        atomic_json(receipt,state)
        if ledger is not None:
            if killed: ledger.settle(operation_id,state['e2b_usd_estimate'],method='documented_estimate')
            else: ledger.unmeasured(operation_id)
    return state
