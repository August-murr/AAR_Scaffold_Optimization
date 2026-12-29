"""Entrypoint for a disposable Codex research sandbox."""

import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

POLICY = '''
approval_policy = "never"
cli_auth_credentials_store = "file"
default_permissions = "aar-workspace"

[permissions.aar-workspace]
extends = ":workspace"

[permissions.aar-workspace.filesystem]
":root" = "deny"
":minimal" = "read"
"/session/private" = "deny"

[permissions.aar-workspace.filesystem.":workspace_roots"]
"." = "write"

[permissions.aar-workspace.network]
enabled = false
'''
ROOT = Path(os.environ.get("AAR_SESSION_ROOT", "/session"))
PLANNER_MODEL = "gpt-6-luna"


def write_json(path, value):
    scratch = path.with_suffix(path.suffix + ".tmp")
    scratch.write_text(json.dumps(value, indent=2) + "\n")
    scratch.replace(path)


def read_limits(env):
    messages = (
        {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "aar-runner", "version": "0.1"}}},
        {"method": "initialized"},
        {"id": 2, "method": "account/rateLimits/read"},
    )
    process = subprocess.Popen(["codex", "app-server"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
    try:
        for message in messages:
            process.stdin.write((json.dumps(message) + "\n").encode())
        process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + 18
            pending = b""
            while selector.select(max(0, deadline - time.monotonic())):
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    message = json.loads(line)
                    if message.get("id") == 2:
                        result = message.get("result", {})
                        buckets = result.get("rateLimitsByLimitId") or {"codex": result.get("rateLimits", {})}
                        return {
                            name: {key: value for key, value in bucket.items()
                                   if key in {"primary", "secondary", "rateLimitReachedType"}}
                            for name, bucket in buckets.items() if isinstance(bucket, dict) and bucket
                        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
    return {}


def pause_until(limits, five_hour, weekly, now):
    blocked = []
    for bucket in limits.values():
        for key in ("primary", "secondary"):
            window = bucket.get(key) or {}
            cap = {300: five_hour, 10080: weekly}.get(window.get("windowDurationMins"))
            if cap is not None and (window.get("usedPercent") or 0) >= cap:
                reset = window.get("resetsAt") or now + 1800
                blocked.append(max(reset + 60, now + 60))
    return max(blocked, default=0)


def main(turn, five_hour, weekly, probe=False, run_id=None):
    started = time.monotonic()
    os.umask(0o077)
    private = ROOT / "private"
    work = ROOT / "runs" / run_id / "work" if run_id else ROOT / "work"
    attempts = ROOT / "attempts"
    for path in (private, work, attempts):
        path.mkdir(parents=True, exist_ok=True)
    seed = os.environ.pop("AAR_CODEX_AUTH", "")
    auth_file = private / "auth.json"
    if not auth_file.is_file() and seed:
        auth_file.write_text(seed)
    if not auth_file.is_file():
        raise RuntimeError("Codex managed authentication has not been seeded")
    auth_file.chmod(0o600)
    (private / "config.toml").write_text(POLICY)
    env = os.environ | {"CODEX_HOME": str(private)}
    destination = attempts / turn
    destination.mkdir(exist_ok=True)
    limits = read_limits(env)
    write_json(destination / "limits-before.json", limits)
    wake = pause_until(limits, five_hour, weekly, time.time())
    if not limits or (wake and not probe):
        write_json(destination / "result.json", {"status": "paused", "wake": wake or time.time() + 300,
                                                "model": PLANNER_MODEL, "generation_started": False,
                                                "wall_seconds": time.monotonic() - started, "limits_before": limits,
                                                "reason": "quota threshold" if limits else "usage snapshot unavailable"})
        os.sync()
        return

    if not (work / ".git").exists():
        subprocess.run(["git", "init", "-q", str(work)], check=True)
    thread_file = private / (f"thread-id-{run_id}" if run_id else "thread-id")
    command = ["codex", "-m", PLANNER_MODEL, "-a", "never", "exec", "--json"]
    resumed = thread_file.exists()
    if resumed:
        command.extend(["resume", thread_file.read_text().strip()])
    command.append("-")
    prompt = (destination / "prompt.txt").read_text()
    receipt = {"status": "failed", "usage": {}, "message": "", "turn_failed": False, "resumed": resumed,
               "model": PLANNER_MODEL, "generation_started": True, "limits_before": limits}
    process = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, bufsize=1)
    try:
        process.stdin.write(prompt)
        process.stdin.close()
        for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                thread_file.write_text(event["thread_id"])
            elif kind == "turn.completed":
                receipt["usage"] = event.get("usage", {})
                write_json(destination / "usage.json", {"model": PLANNER_MODEL, "usage": receipt["usage"]})
                os.sync()
            elif kind == "turn.failed":
                receipt["turn_failed"] = True
                error = str(event.get("error", "")).lower().replace("_", " ")
                receipt["quota_error"] = receipt.get("quota_error", False) or any(
                    value in error for value in ("usage limit", "rate limit")
                )
            elif kind == "item.completed" and event.get("item", {}).get("type") == "agent_message":
                message = event["item"].get("text", "")
                if message.startswith("OPERATOR:"):
                    write_json(destination / "activity.json", {"note": message[9:].strip()[:1000]})
                    os.sync()
                else:
                    receipt["message"] = message[-12000:]
            elif kind == "error":
                error = str(event.get("message", ""))
                receipt["quota_error"] = receipt.get("quota_error", False) or any(
                    x in error.lower() for x in ("usage limit", "rate limit")
                )
        receipt["exit_code"] = process.wait()
    finally:
        if process.poll() is None:
            process.kill()
    after = read_limits(env)
    write_json(destination / "limits-after.json", after)
    receipt.update(limits_after=after, wall_seconds=time.monotonic() - started)
    if receipt["exit_code"] == 0 and not receipt["turn_failed"]:
        receipt["status"] = "completed"
    elif receipt.get("quota_error") or pause_until(after, five_hour, weekly, time.time()):
        receipt.update(status="paused", wake=pause_until(after, five_hour, weekly, time.time()) or time.time() + 300)
    write_json(destination / "result.json", receipt)
    os.sync()


if __name__ == "__main__":
    options = sys.argv[4:]
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--probe" in options,
         next((arg for arg in options if not arg.startswith("--")), None))
