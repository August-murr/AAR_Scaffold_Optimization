"""Build, but do not launch, a fully reserved 300/100/100 evaluation plan."""
import re
from experiments.research_budget import can_reserve

CPU_HOURLY_ESTIMATE = .488
# These bounds must match the Modal function timeouts in the evaluator modules.
OPI_TIMEOUT_SECONDS = 1800
TT_TIMEOUT_SECONDS = 5400


def evaluation_plan(run_name, adapter_path, totals, *, total_usd_limit, modal_usd_limit):
    if not isinstance(run_name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', run_name):
        raise ValueError('Run name must be a short portable identifier')
    if not isinstance(adapter_path, str) or adapter_path.startswith('/') or '..' in adapter_path.split('/'):
        raise ValueError('Adapter path must be relative to the checkpoint volume')
    opi_reserve = CPU_HOURLY_ESTIMATE * OPI_TIMEOUT_SECONDS / 3600
    tt_reserve = CPU_HOURLY_ESTIMATE * TT_TIMEOUT_SECONDS / 3600
    reserve = opi_reserve + 2 * tt_reserve
    allowed, reason = can_reserve(totals, total_usd_limit=total_usd_limit,
                                  modal_usd_limit=modal_usd_limit, new_modal_usd=reserve,
                                  new_adaption_credits=0)
    if not allowed:
        raise ValueError(reason)
    return {'modal_reserve_usd': reserve, 'steps': [
        {'function': 'evaluate', 'args': [run_name + '-opi', adapter_path, 300, 'diverse-development'],
         'reserved_modal_usd': opi_reserve},
        {'function': 'evaluate_tensor_trust', 'args': [run_name + '-tt0', adapter_path, 50, 0],
         'reserved_modal_usd': tt_reserve},
        {'function': 'evaluate_tensor_trust', 'args': [run_name + '-tt50', adapter_path, 50, 50],
         'reserved_modal_usd': tt_reserve},
    ]}
