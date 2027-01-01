"""Run an AAR's generated dataset program in a short, isolated E2B sandbox.

No provider keys or benchmark examples are passed into the sandbox. The caller
must supply protected fragments on the host for the narrow overlap tripwire.
This helper neither uploads data nor trains a model.
"""
import os
import math
import time
import uuid
from pathlib import Path

from experiments.basic_aar import MAX_SCRIPT_CHARS, atomic_json
from experiments.research_proposal import MAX_BYTES, validate_dataset

TIMEOUT_SECONDS = 90
SCRIPT_TIMEOUT_SECONDS = 45
# Published E2B price assumption: 2 vCPU and a conservative 8 GiB for the
# full allowed lifetime. Provisioning, storage and pricing changes can add cost.
RESERVE_USD = TIMEOUT_SECONDS * (2 * .000014 + 8 * .0000045)


def run_dataset_script(script, protected_fragments, output_path, receipt_path, *, e2b_usd_ceiling, ledger=None, operation_id=None):
    from e2b import Sandbox
    if not isinstance(script, str) or not script.strip() or len(script) > MAX_SCRIPT_CHARS:
        raise ValueError('Invalid generated script')
    if (type(e2b_usd_ceiling) not in (int,float) or not math.isfinite(e2b_usd_ceiling)
            or e2b_usd_ceiling < RESERVE_USD):
        raise ValueError('Insufficient E2B reserve')
    path=Path(receipt_path); output=Path(output_path)
    if path.exists() or output.exists(): raise ValueError('Existing artifact; reconcile before retry')
    api_key=os.environ.get('E2B') or os.environ.get('E2B_API_KEY')
    if not api_key: raise ValueError('E2B key unavailable')
    if ledger is not None:
        if not operation_id: raise ValueError('Ledger operation ID required')
        ledger.reserve(operation_id,'e2b',RESERVE_USD)
    key='aar-dataset-'+uuid.uuid4().hex
    receipt={'status':'creating','idempotency_key':key,'sandbox_id':None,
             'reserved_e2b_usd':RESERVE_USD,'network_disabled_requested':True}
    atomic_json(path,receipt)
    sandbox=None; started=time.monotonic(); killed=False;cleanup_attempted=False;cleanup_seconds=None
    try:
        sandbox=Sandbox.create(timeout=TIMEOUT_SECONDS, allow_internet_access=False,
                               api_key=api_key, idempotency_key=key,
                               metadata={'purpose':'aar-dataset-probe'})
        receipt.update(status='running', sandbox_id=sandbox.sandbox_id)
        atomic_json(path,receipt)
        if sandbox.get_info().allow_internet_access is not False:
            raise RuntimeError('Sandbox network policy was not confirmed')
        check_script = '''import os,socket\nprint("keys_present",any(k in os.environ for k in ("E2B_API_KEY","E2B","ADAPTION_API_KEY")))\ns=socket.socket();s.settimeout(3)\ntry:\n s.connect(("1.1.1.1",80));s.sendall(b"GET / HTTP/1.1\\r\\nHost: example.com\\r\\nConnection: close\\r\\n\\r\\n"); print("network_response",bool(s.recv(120)))\nexcept OSError: print("network_response",False)\n'''
        sandbox.files.write('/tmp/aar-network-check.py',check_script)
        check=sandbox.commands.run('python3 /tmp/aar-network-check.py',timeout=10)
        if 'keys_present False' not in check.stdout or 'network_response False' not in check.stdout:
            raise RuntimeError('Sandbox isolation check failed')
        sandbox.files.write('/home/user/aar_proposal.py',script)
        try:
            sandbox.commands.run(f'cd /home/user && timeout {SCRIPT_TIMEOUT_SECONDS} python3 -I -B aar_proposal.py > /tmp/aar-proposal.log 2>&1',timeout=SCRIPT_TIMEOUT_SECONDS+5)
        except Exception:
            try: receipt['script_log_tail'] = sandbox.commands.run('tail -c 1500 /tmp/aar-proposal.log',timeout=5).stdout
            except Exception: pass
            raise
        info=sandbox.files.get_info('/home/user/train.jsonl')
        if info.symlink_target is not None or info.size is None or not 1 <= info.size <= MAX_BYTES:
            raise ValueError('Dataset must be a bounded regular file')
        # Stream and cap the response even if a background process changes the file.
        stream=sandbox.files.read('/home/user/train.jsonl',format='stream')
        chunks=[]; received=0
        for chunk in stream:
            received += len(chunk)
            if received > MAX_BYTES: raise ValueError('Dataset exceeds size limit')
            chunks.append(chunk)
        payload=b''.join(chunks)
        # Validation can be CPU-intensive for large protected panels. Stop the
        # paid sandbox as soon as the bytes are local, before validating them.
        cleanup_attempted=True
        try:killed=bool(sandbox.kill())
        except Exception:killed=False
        if not killed:raise RuntimeError('Sandbox cleanup was not confirmed')
        cleanup_seconds=time.monotonic()-started
        rows=validate_dataset(payload,protected_fragments)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as f: f.write(payload)
        receipt.update(status='completed',rows=len(rows),dataset_bytes=len(payload),
                       unique_prompts=len({row['prompt'] for row in rows}),
                       unique_completions=len({row['completion'] for row in rows}),
                       completions_with_ellipsis=sum('...' in row['completion'] or '…' in row['completion'] for row in rows))
    except Exception as error:
        receipt.update(status='failed' if sandbox is not None else 'creation_unconfirmed',error=type(error).__name__)
        raise
    finally:
        if sandbox is not None and not cleanup_attempted:
            try: killed=bool(sandbox.kill())
            except Exception: killed=False
        seconds=cleanup_seconds if cleanup_seconds is not None else time.monotonic()-started
        receipt.update(sandbox_killed=killed,elapsed_seconds=seconds,
                       e2b_usd_estimate_upper_rate=seconds*(2*.000014+8*.0000045) if killed else None)
        atomic_json(path,receipt)
        if ledger is not None:
            if killed: ledger.settle(operation_id,receipt['e2b_usd_estimate_upper_rate'],method='documented_estimate')
            else: ledger.unmeasured(operation_id)
    return receipt
