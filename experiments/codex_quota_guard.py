"""Local, bounded non-LLM watcher for the verified Modal-side Codex quota.

Poll once per minute for safety, emit a progress line every five minutes, and
pause at 20% remaining to leave margin above the user's 10% buffer. This cannot
interrupt a model response already in progress; callers must check before work.
The watcher stops after six hours or when its stop file appears.
"""
import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from experiments.basic_aar import atomic_json

POLL_SECONDS=60
PRINT_SECONDS=300
MAX_STATUS_AGE=150
PAUSE_REMAINING_PERCENT=20
MAX_WATCH_SECONDS=6*3600


def decide(response,expected_fingerprint,now):
    if (not isinstance(response,dict) or response.get('account_type')!='chatgpt' or
            response.get('account_fingerprint')!=expected_fingerprint or response.get('error_code') is not None or
            response.get('quota_read') is not True or response.get('account_read') is not True):
        raise ValueError('Quota account or response could not be verified')
    windows=response.get('five_hour_windows')
    if not isinstance(windows,list) or not windows:raise ValueError('Five-hour window unavailable')
    normalized=[]
    for window in windows:
        if not isinstance(window,dict):raise ValueError('Invalid five-hour window')
        used=window.get('used_percent');reset=window.get('resets_at')
        if (type(used) not in (int,float) or not math.isfinite(used) or not 0<=used<=100 or
                type(reset) not in (int,float) or not math.isfinite(reset) or reset<=now):
            raise ValueError('Five-hour window is invalid or expired')
        normalized.append((100-used,reset))
    remaining,reset=min(normalized,key=lambda x:x[0])
    return {'state':'pause' if remaining<=PAUSE_REMAINING_PERCENT else 'safe',
            'remaining_percent':remaining,'reset_unix':reset,'checked_unix':now,
            'pause_at_remaining_percent':PAUSE_REMAINING_PERCENT}


def fetch():
    import modal
    if os.environ.get('CODEX_PROXY_CERT') and not os.environ.get('MODAL_EXTRA_CA_CERT_FILE'):
        os.environ['MODAL_EXTRA_CA_CERT_FILE']=os.environ['CODEX_PROXY_CERT']
    return modal.Function.from_name('aar-codex-quota-monitor','inspect').remote()


def initialize(root,response,*,confirmed_account_hint):
    if not isinstance(response,dict) or response.get('account_hint')!=confirmed_account_hint:
        raise ValueError('Quota account does not match the confirmed account')
    fingerprint=response.get('account_fingerprint')
    if not isinstance(fingerprint,str) or not re.fullmatch(r'[0-9a-f]{64}',fingerprint):
        raise ValueError('Account fingerprint unavailable')
    status=decide(response,fingerprint,time.time())
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=False)
    atomic_json(root/'config.json',{'account_fingerprint':fingerprint,'account_hint':confirmed_account_hint,'created_unix':time.time()})
    atomic_json(root/'status.json',status);return status


def watch(root,expected_fingerprint,*,fetcher=None,poll_seconds=POLL_SECONDS,max_seconds=MAX_WATCH_SECONDS):
    if not isinstance(expected_fingerprint,str) or not re.fullmatch(r'[0-9a-f]{64}',expected_fingerprint):
        raise ValueError('Expected account fingerprint required')
    if type(poll_seconds) is not int or not 1<=poll_seconds<=300 or type(max_seconds) is not int or not 1<=max_seconds<=MAX_WATCH_SECONDS:
        raise ValueError('Invalid watcher bounds')
    root=Path(root);root.mkdir(parents=True,mode=0o700,exist_ok=True);status_file=root/'status.json'
    if fetcher is None:
        def fetcher():
            result=subprocess.run([sys.executable,'-m','experiments.codex_quota_guard','fetch'],capture_output=True,text=True,timeout=80)
            if result.returncode!=0:raise RuntimeError('Quota fetch failed')
            return json.loads(result.stdout)
    with (root/'watch.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Quota watcher already active') from None
        deadline=time.monotonic()+max_seconds;next_report=0;previous=None
        while time.monotonic()<deadline and not (root/'stop.request').exists():
            started=time.monotonic()
            try:status=decide(fetcher(),expected_fingerprint,time.time())
            except Exception as exc:status={'state':'unavailable','error_type':type(exc).__name__,'checked_unix':time.time()}
            atomic_json(status_file,status)
            if started>=next_report or status['state']!=previous:
                print(json.dumps(status),flush=True);next_report=started+PRINT_SECONDS
            previous=status['state']
            if status['state']=='pause':return status
            remaining=min(poll_seconds-(time.monotonic()-started),deadline-time.monotonic())
            while remaining>0 and not (root/'stop.request').exists():
                time.sleep(min(remaining,1));remaining=min(poll_seconds-(time.monotonic()-started),deadline-time.monotonic())
        status={'state':'stopped','checked_unix':time.time()};atomic_json(status_file,status);return status


def check(root,*,now=None):
    root=Path(root);status=json.loads((root/'status.json').read_text());now=time.time() if now is None else now
    if status.get('state')=='pause':return status
    if (status.get('state')!='safe' or type(status.get('checked_unix')) not in (int,float) or
            not 0<=now-status['checked_unix']<=MAX_STATUS_AGE or status.get('reset_unix',0)<=now):
        raise ValueError('Quota snapshot is unavailable or stale; pause work')
    with (root/'watch.lock').open('a') as owner:
        try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return status
        raise ValueError('Quota watcher is not running; pause work')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('fetch');i=sub.add_parser('initialize');i.add_argument('--root',type=Path,required=True);i.add_argument('--confirmed-account-hint',required=True)
    w=sub.add_parser('watch');w.add_argument('--root',type=Path,required=True)
    c=sub.add_parser('check');c.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='fetch':print(json.dumps(fetch()))
    elif args.action=='initialize':print(json.dumps(initialize(args.root,fetch(),confirmed_account_hint=args.confirmed_account_hint)))
    elif args.action=='watch':watch(args.root,json.loads((args.root/'config.json').read_text())['account_fingerprint'])
    else:print(json.dumps(check(args.root)))


if __name__=='__main__':main()
