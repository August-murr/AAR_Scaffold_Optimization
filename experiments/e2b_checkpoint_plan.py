"""Plan one matched E2B checkpoint; this module never launches paid work.

This is an advisory budget preflight, not an atomic reservation. It assumes all
jobs can be supervised by one watchdog before its deadline; extra watchdogs,
retries, inference, training, export, and other work require additional
reservations. The controller must reserve every sandbox and watchdog before
dispatch and preserve private panels.
"""
import math
import re

from experiments.e2b_eval_runner import E2B_HOURLY_USD
from experiments.e2b_job_guard import MAX_SECONDS as GUARD_SECONDS, RATE as GUARD_RATE


def checkpoint_steps(run_name, *, duration_seconds=3200, batch_size=2):
    if not isinstance(run_name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,75}',run_name):
        raise ValueError('Invalid run name')
    if type(duration_seconds) is not int or not 120<=duration_seconds<=3500:
        raise ValueError('Invalid sandbox lifetime')
    if batch_size!=2 or type(batch_size) is not int:raise ValueError('Matched baseline requires batch size two')
    steps=[]
    for offset in (0,100,200):
        steps.append({'run_name':f'{run_name}-opi-{offset}', 'kind':'opi','offset':offset,'count':100})
    for base in (0,50):
        for relative,count in ((0,12),(12,12),(24,12),(36,14)):
            offset=base+relative
            steps.append({'run_name':f'{run_name}-tt-{offset}', 'kind':'tensor-trust','offset':offset,'count':count})
    step_reserve=duration_seconds*E2B_HOURLY_USD/3600
    for step in steps:step.update(duration_seconds=duration_seconds,batch_size=batch_size,reserved_e2b_usd=step_reserve)
    return steps


def plan_checkpoint(run_name, ledger_view, *, duration_seconds=3200, batch_size=2):
    steps=checkpoint_steps(run_name,duration_seconds=duration_seconds,batch_size=batch_size)
    if ledger_view['unmeasured_operations']:raise ValueError('Unmeasured costs require reconciliation')
    guard_reserve=GUARD_SECONDS*GUARD_RATE
    reserve=sum(step['reserved_e2b_usd'] for step in steps)+guard_reserve
    config=ledger_view['config'];spent=ledger_view['spent']['e2b'];pending=ledger_view['reserved_or_unmeasured']['e2b']
    for value in (spent,pending,ledger_view['remaining_usd_proxy'],config['e2b_limit_usd']):
        if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Invalid ledger summary')
    if spent+pending+reserve>config['e2b_limit_usd']+1e-12:raise ValueError('E2B infrastructure ceiling')
    if reserve>ledger_view['remaining_usd_proxy']+1e-12:raise ValueError('Shared budget cannot cover checkpoint')
    return {'steps':steps,'guard_reserved_e2b_usd':guard_reserve,'total_reserved_e2b_usd':reserve,
            'note':'Advisory only: reserve all jobs and watchdog before dispatch; extra watchdogs or retries cost more.'}
