"""E2B-side watchdog for one uniquely created Adaption training dataset.

No researcher code runs in this sandbox. If the operator stops refreshing the
control file, cancel active AutoScientist jobs associated with that unique
dataset. Failure to reach Adaption remains an explicitly unverified outcome.
"""
import json
import os
import time
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

BASE='https://api.prod.adaptionlabs.ai/api/v1'


def eligible_ids(dataset_id, known_id, runs):
    ids={known_id} if known_id else set()
    for run in runs:
        if run.get('dataset_id')==dataset_id and run.get('status') in ('pending','running') and run.get('id'):
            ids.add(run['id'])
    return sorted(ids)


def request_json(path,method='GET'):
    key=os.environ['ADAPTION_API_KEY']
    req=Request(BASE+path,method=method,headers={'Authorization':'Bearer '+key})
    with urlopen(req,timeout=8) as response: return json.load(response)


def cancel_until_terminal(control,seconds=60):
    dataset=control['dataset_id'];known=control.get('job_id');end=time.monotonic()+seconds
    while time.monotonic()<end:
        try:
            response=request_json('/autoscientist?'+urlencode({'dataset_id':dataset,'limit':10}))
            runs=response.get('runs',[])
            for job in eligible_ids(dataset,known,runs):
                try: request_json('/autoscientist/'+quote(job,safe='')+'/cancel',method='POST')
                except Exception: pass
            # Even if no job has appeared yet, continue polling until the grace
            # period ends: a timed-out submission may still become visible.
        except Exception: pass
        time.sleep(5)


def main():
    path=Path('/home/user/aar-guard-control.json')
    last_valid=None; last_valid_mtime=None
    while True:
        try:
            control=json.loads(path.read_text())
            if not control.get('dataset_id') or not isinstance(control.get('hard_deadline_unix'),(int,float)):
                raise ValueError('Invalid control file')
            last_valid=control;last_valid_mtime=path.stat().st_mtime
            mode=control.get('mode')
        except Exception:
            # Retain the last valid dataset and heartbeat if a write is interrupted.
            control=last_valid;mode=None
        if control is not None:
            if mode=='done': return
            stale=time.time()-last_valid_mtime > 120
            expired=time.time() >= control['hard_deadline_unix']
            if mode=='cancel' or stale or expired:
                print('guard_cancel_started',flush=True)
                cancel_until_terminal(control)
                print('guard_cancel_attempts_finished',flush=True)
                return
        time.sleep(5)


if __name__=='__main__':main()
