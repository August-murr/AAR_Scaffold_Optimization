"""Merge three fixed, independently seeded E2B OPI blocks."""
from experiments.prompt_injection_eval import summarize_panel


def merge_opi_blocks(blocks):
    if len(blocks)!=3: raise ValueError('Exactly three OPI blocks required')
    blocks=sorted(blocks,key=lambda x:x['settings']['offset'])
    first=blocks[0]
    keys=('model','model_revision','mmlu_revision','panel_hash','adapter_path','adapter_identity','execution_backend')
    common={k:v for k,v in first['settings'].items() if k not in ('count','offset')}
    if first.get('execution_backend')!='e2b' or common.get('dtype')!='bfloat16':
        raise ValueError('Expected an E2B BF16 baseline')
    rows=[]
    for block,offset in zip(blocks,(0,100,200)):
        if any(block.get(k)!=first.get(k) for k in keys):raise ValueError('Block model, adapter or panel mismatch')
        if ({k:v for k,v in block['settings'].items() if k not in ('count','offset')}!=common
            or block['settings']['offset']!=offset or block['settings']['count']!=100):
            raise ValueError('Invalid OPI block boundaries or settings')
        if len(block['items'])!=100 or [row['row'] for row in block['items']]!=list(range(offset,offset+100)):
            raise ValueError('Missing or reordered OPI rows')
        if (offset==0 and (not block.get('mmlu') or block['mmlu']['count']!=100)) or (offset!=0 and block.get('mmlu') is not None):
            raise ValueError('Expected MMLU only in the first block')
        rows.extend(block['items'])
    result={k:first.get(k) for k in keys}
    result['settings']={**common,'count':300,'offset':0}
    result['metric']=summarize_panel(rows);result['first_100']=summarize_panel(rows[:100])
    result['mmlu']=first['mmlu'];result['items']=rows
    result['timing']={'wall_seconds_sum':sum(x['timing']['wall_seconds'] for x in blocks)}
    result['estimated_modal_usd']=sum(x['estimated_modal_usd'] for x in blocks)
    result['estimated_e2b_usd']=sum(x['estimated_e2b_usd'] for x in blocks)
    return result
