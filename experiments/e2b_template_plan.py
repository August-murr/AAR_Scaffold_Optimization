"""Offline plan for rebuilding the E2B CPU evaluator template.

No build or sandbox is started here. Build metering and cancellation behavior
must be verified before this plan can be used for a paid provisioner.
"""
from experiments.checkpoint_eval import BASE_MODEL,BASE_REVISION
from experiments.e2b_eval_runner import E2B_HOURLY_USD
from experiments.e2b_job_guard import RATE as GUARD_RATE

BUILD_SECONDS=900
GUARD_SECONDS=1020


def evaluator_template_definition():
    from e2b import Template
    return (Template().from_python_image('3.11')
        .run_cmd('pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu',user='root')
        .run_cmd('pip install --no-cache-dir transformers==5.27.1 peft==0.22.0 huggingface_hub safetensors pyarrow==20.0.0 modal==1.7.0',user='root')
        .run_cmd("python -c 'import torch; assert torch.version.cuda is None; print(torch.__version__)'",user='root')
        .run_cmd('mkdir -p /home/user/.cache/aar && chmod 777 /home/user/.cache/aar')
        .run_cmd('HF_HOME=/home/user/.cache/aar HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download; '
                 f"snapshot_download('{BASE_MODEL}',revision='{BASE_REVISION}',allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.tiktoken'])\""))


def template_build_plan(ledger_view):
    if ledger_view['unmeasured_operations'] or ledger_view.get('claimed_operations') or any(ledger_view['reserved_or_unmeasured'].values()):
        raise ValueError('Outstanding work must be reconciled before template provisioning')
    # Double the published sandbox runtime rate as a provisional build proxy;
    # E2B template build billing and storage may differ.
    builder_reserve=2*BUILD_SECONDS*E2B_HOURLY_USD/3600
    guard_reserve=GUARD_SECONDS*GUARD_RATE
    total=builder_reserve+guard_reserve
    if ledger_view['spent']['e2b']+total>ledger_view['config']['e2b_limit_usd']:raise ValueError('E2B infrastructure ceiling')
    if total>ledger_view['remaining_usd_proxy']:raise ValueError('Shared budget')
    return {'cpu':4,'memory_mb':8192,'minimum_disk_mb':15000,'build_timeout_seconds':BUILD_SECONDS,
            'guard_timeout_seconds':GUARD_SECONDS,'builder_reserve_usd_proxy':builder_reserve,
            'guard_reserve_usd_proxy':guard_reserve,'total_reserved_usd_proxy':total,
            'note':'Offline estimate only; build billing, storage and cancellation are unverified.'}
