"""Read the existing Modal-side Codex account and quota without starting an AAR.

The Modal volume keeps the existing managed login private. Only a masked
account hint, plan and five-hour quota fields are returned. This one-off probe
does not install a recurring monitor or change any run controller.
"""
import modal

app=modal.App('aar-codex-quota-monitor')
session=modal.Volume.from_name('aar-codex-dev-session')
image=(modal.Image.from_registry('node:22-bookworm',add_python='3.11')
       .apt_install('bubblewrap').run_commands('npm install -g @openai/codex@0.180.0'))


@app.function(image=image,volumes={'/session':session},timeout=60,max_containers=1,scaledown_window=2)
def inspect():
    import hashlib,json,os,selectors,subprocess,time
    session.reload()
    env=os.environ.copy();env['CODEX_HOME']='/session/private'
    requests=[{'id':1,'method':'initialize','params':{'clientInfo':{'name':'aar-quota-probe','version':'1'}}},
              {'method':'initialized'}, {'id':2,'method':'account/read','params':{'refreshToken':False}},
              {'id':3,'method':'account/rateLimits/read'}]
    process=subprocess.Popen(['codex','app-server'],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    responses={};pending=b''
    try:
        for request in requests:process.stdin.write((json.dumps(request)+'\n').encode())
        process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout,selectors.EVENT_READ);deadline=time.monotonic()+35
            while time.monotonic()<deadline and len(responses)<2:
                if not selector.select(max(0,deadline-time.monotonic())):break
                chunk=os.read(process.stdout.fileno(),65536)
                if not chunk:break
                *lines,pending=(pending+chunk).split(b'\n')
                for line in lines:
                    item=json.loads(line)
                    if item.get('id') in (2,3):responses[item['id']]=item
    finally:
        process.terminate()
        try:process.wait(timeout=3)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        session.commit()
    account=((responses.get(2) or {}).get('result') or {}).get('account') or {}
    email=account.get('email');hint=None
    if isinstance(email,str) and '@' in email:
        local,domain=email.rsplit('@',1);hint=(local[:2]+'***@'+domain) if local else None
    fingerprint=hashlib.sha256(email.strip().casefold().encode()).hexdigest() if isinstance(email,str) and '@' in email else None
    result=(responses.get(3) or {}).get('result') or {};buckets=result.get('rateLimitsByLimitId') or {'default':result.get('rateLimits')}
    windows=[]
    for name,bucket in buckets.items():
        if not isinstance(bucket,dict):continue
        for key in ('primary','secondary'):
            window=bucket.get(key) or {}
            if window.get('windowDurationMins')==300:
                windows.append({'bucket':name,'used_percent':window.get('usedPercent'),'resets_at':window.get('resetsAt')})
    return {'account_hint':hint,'account_fingerprint':fingerprint,'account_type':account.get('type'),'plan':account.get('planType'),
            'five_hour_windows':windows,'error_code':((responses.get(3) or {}).get('error') or {}).get('code'),
            'account_read':2 in responses,'quota_read':3 in responses}


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(inspect.remote()))
