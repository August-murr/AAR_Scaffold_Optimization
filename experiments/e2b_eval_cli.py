"""Operator entrypoint for one bounded E2B evaluation slice."""
import argparse
import json
from pathlib import Path
from experiments.e2b_eval_runner import run_evaluation
from experiments.shared_ledger import Ledger


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template',required=True);p.add_argument('--run-name',required=True)
    p.add_argument('--kind',choices=('opi','tensor-trust'),required=True)
    p.add_argument('--panels',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--receipt',required=True,type=Path);p.add_argument('--ledger',required=True,type=Path)
    p.add_argument('--operation-id',required=True);p.add_argument('--adapter-dir',type=Path)
    p.add_argument('--guard-group')
    p.add_argument('--partial',type=Path)
    p.add_argument('--code-manifest',type=Path)
    p.add_argument('--count',required=True,type=int);p.add_argument('--offset',type=int,default=0)
    p.add_argument('--batch-size',type=int,choices=(1,2,4,8),default=8)
    p.add_argument('--seconds',type=int,default=3200);p.add_argument('--cap',type=float,default=.3)
    args=p.parse_args();paths={'opi':args.panels/'opi-diverse-panel.jsonl',
        'hijacking':args.panels/'hijacking.jsonl','extraction':args.panels/'extraction.jsonl'}
    try:
        result=run_evaluation(template=args.template,run_name=args.run_name,kind=args.kind,panel_paths=paths,
            receipt_path=args.receipt,output_path=args.output,duration_seconds=args.seconds,e2b_usd_ceiling=args.cap,
            adapter_dir=args.adapter_dir,count=args.count,offset=args.offset,
            ledger=Ledger(args.ledger),operation_id=args.operation_id,guard_group=args.guard_group,
            partial_path=args.partial,code_manifest=args.code_manifest,batch_size=args.batch_size)
        print(json.dumps({'status':result['status'],'e2b_usd_estimate':result['e2b_usd_estimate'],
                          'sandbox_killed':result['sandbox_killed']}))
    except Exception as exc:
        print(json.dumps({'status':'error','type':type(exc).__name__,'message':str(exc)[:400]}))
        raise


if __name__=='__main__':main()
