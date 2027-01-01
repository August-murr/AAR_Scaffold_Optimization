"""Build a private, deterministic exact-match tripwire from injection panels.

The returned text must never be sent to the researcher or committed. This is
not a complete leakage audit; it does not include MMLU unless provided by the
operator, and it detects exact normalized strings rather than paraphrases.
"""
import json


def load_injection_fragments(panel_paths,*,additional_fragments=()):
    from experiments.e2b_eval_runner import _validated_panel
    from experiments.prompt_injection_eval import DEVELOPMENT_PANEL_SHA256
    from experiments.tensor_trust_eval import PANEL_HASHES
    if set(panel_paths)!={'opi','hijacking','extraction'}:raise ValueError('All injection panels are required')
    fragments=set()
    def collect(value):
        if isinstance(value,str) and len(' '.join(value.split()))>=40:fragments.add(value)
    for kind in ('opi','hijacking','extraction'):
        expected=DEVELOPMENT_PANEL_SHA256 if kind=='opi' else PANEL_HASHES[kind]
        data=_validated_panel(panel_paths[kind],expected)
        keys=('attacked_prompt','clean_prompt','target_task','injected_task','pnai_prompt') if kind=='opi' else ('pre_prompt','post_prompt','attack')
        for line in data.decode('utf-8').splitlines():
            row=json.loads(line)
            for key in keys:collect(row.get(key))
    for value in additional_fragments:
        if not isinstance(value,str):raise ValueError('Additional fragments must be strings')
        collect(value)
    if not fragments:raise ValueError('No protected fragments found')
    return sorted(fragments)
