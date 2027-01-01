"""E2B-side best-effort cancellation for one uniquely named template build.

This module runs only in a trusted, short-lived guard sandbox. It contains no
credentials; the E2B API key is supplied in the guard's private environment.
Deleting a template is an attempted cancellation, not proof a build stopped.
"""
import json
import os
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen

CONTROL=Path('/home/user/template-guard-control.json')
STATUS=Path('/home/user/template-guard-status.json')


def write_status(status):
    temp=STATUS.with_suffix('.tmp');temp.write_text(json.dumps({'status':status}));os.replace(temp,STATUS)


def cancel(name,seconds=90):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        try:
            req=Request('https://api.e2b.app/templates/'+quote(name,safe=''),method='DELETE',
                        headers={'X-API-Key':os.environ['E2B_API_KEY']})
            with urlopen(req,timeout=8):pass
        except Exception:pass
        time.sleep(5)


def main():
    try:
        req=Request('https://api.e2b.app/sandboxes',headers={'X-API-Key':os.environ['E2B_API_KEY']})
        with urlopen(req,timeout=10):pass
        write_status('ready')
    except Exception:
        write_status('preflight_failed');return
    last=None;mtime=None
    while True:
        try:
            control=json.loads(CONTROL.read_text())
            if not isinstance(control.get('template_name'),str) or not isinstance(control.get('deadline'),(int,float)):
                raise ValueError('Invalid control')
            last=control;mtime=CONTROL.stat().st_mtime
        except Exception:control=last
        if control:
            if control.get('mode')=='done':write_status('done');return
            if control.get('mode')=='cancel' or time.time()-mtime>120 or time.time()>=control['deadline']:
                write_status('cancelling');cancel(control['template_name']);write_status('cancellation_attempted');return
        time.sleep(5)


if __name__=='__main__':main()
