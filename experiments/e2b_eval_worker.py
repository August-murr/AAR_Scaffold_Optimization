"""E2B entrypoint for the existing evaluators using a separate BF16 baseline.

Panels and optional adapters must already be copied into an evaluator-only
working directory. This is not a scheduler; callers must enforce budgets,
short E2B lifetimes, persist call IDs and retrieve results before shutdown.
"""
import argparse
import os
from pathlib import Path


class LocalVolume:
    def reload(self): pass
    def commit(self): pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--run-name',required=True)
    p.add_argument('--adapter-path',default='')
    p.add_argument('--batch-size',type=int,choices=(1,2,4,8),default=8)
    sub=p.add_subparsers(dest='metric',required=True)
    opi=sub.add_parser('opi'); opi.add_argument('--count',type=int,default=100);opi.add_argument('--offset',type=int,default=0)
    tt=sub.add_parser('tensor-trust'); tt.add_argument('--count',type=int,required=True); tt.add_argument('--offset',type=int,required=True)
    tt.add_argument('--resume-file',default='')
    args=p.parse_args()
    root=args.root.resolve()
    if not root.is_dir(): raise ValueError('Evaluator root must already exist')
    os.environ['AAR_EVAL_ROOT']=str(root)
    if args.metric=='opi':
        from experiments import prompt_injection_eval as evaluator
        from experiments import checkpoint_eval
        evaluator.volume=LocalVolume()
        evaluator.BATCH_SIZE=args.batch_size
        checkpoint_eval.BATCH_SIZE=args.batch_size
        result=evaluator.evaluate.local(args.run_name,args.adapter_path,args.count,'diverse-development','bfloat16','e2b',
                                        args.offset,args.offset==0)
    else:
        from experiments import tensor_trust_eval as evaluator
        evaluator.volume=LocalVolume()
        evaluator.BATCH_SIZE=args.batch_size
        result=evaluator.evaluate.local(args.run_name,args.adapter_path,args.count,args.offset,'bfloat16','e2b',args.resume_file)
    print(result,flush=True)


if __name__=='__main__': main()
