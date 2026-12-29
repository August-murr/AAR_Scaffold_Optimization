"""Local operator controls for the development AAR."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
from dotenv import dotenv_values

from experiments.aar_controller import APP_NAME, SECRET_NAME, STATE_NAME, checkpoints, session
from experiments.aar_resources import resource_summary, validate_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start")
    start.add_argument("baseline_path")
    start.add_argument("--budget", type=Path, help="JSON file with resource limits and reserves")
    start.add_argument("--archive-completed", action="store_true", help="Archive the completed run before starting")
    commands.add_parser("status")
    resources = commands.add_parser("resources")
    resources.add_argument("--run-id", help="Read the current run or a previously archived run by ID")
    audit = commands.add_parser("audit", help="Audit a run's saved planner trajectory")
    audit.add_argument("run_id")
    audit.add_argument("--output", type=Path, required=True)
    commands.add_parser("artifacts")
    commands.add_parser("tick")
    setup = commands.add_parser("setup")
    setup.add_argument("--codex-auth", type=Path, default=Path.home() / ".codex" / "auth.json")
    commands.add_parser("deploy")
    message = commands.add_parser("message")
    message.add_argument("text")
    resume = commands.add_parser("resume")
    resume.add_argument("text")
    args = parser.parse_args()
    config = dotenv_values(".env")
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if config.get(key):
            os.environ.setdefault(key, config[key])
    if args.action == "setup":
        keys = ("ADAPTION_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")
        credentials = {key: os.environ.get(key) or config.get(key) for key in keys}
        if not all(credentials.values()):
            raise SystemExit("The controller needs Adaption and Telegram credentials in .env or the environment.")
        credentials["AAR_CODEX_AUTH"] = args.codex_auth.read_text()
        modal.Secret.objects.create(SECRET_NAME, credentials, allow_existing=True)
        print("Controller credential storage is configured.")
        return
    if args.action == "deploy":
        subprocess.run([sys.executable, "-m", "modal", "deploy", "-m", "experiments.aar_controller"], check=True)
        return
    state = modal.Dict.from_name(STATE_NAME)
    if args.action == "audit":
        import re
        from adaption import Adaption
        from experiments.aar_audit import audit_records, transcript_records

        if not re.fullmatch(r"dev-[A-Za-z0-9-]+", args.run_id):
            raise SystemExit("Invalid run ID")
        pointer = f"private/thread-id-{args.run_id}"
        try:
            thread_id = b"".join(session.read_file(pointer)).decode().strip()
        except FileNotFoundError:
            raise SystemExit("No run-specific thread pointer. Older runs need manual reconciliation.")
        if not re.fullmatch(r"[0-9a-fA-F-]{16,64}", thread_id):
            raise SystemExit("Invalid thread identifier")
        matches = [entry.path for entry in session.listdir("private/sessions", recursive=True)
                   if entry.path.endswith(f"{thread_id}.jsonl")]
        if len(matches) != 1:
            raise SystemExit(f"Expected one trajectory; found {len(matches)}")
        records = transcript_records(b"".join(session.read_file(matches[0])).decode())
        if not records:
            raise SystemExit("No auditable trajectory records")
        result = audit_records(records, Adaption(timeout=60, max_retries=1))
        result["run_id"] = args.run_id
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Audit saved to {args.output}")
    elif args.action == "start":
        budget = validate_budget(json.loads(args.budget.read_text()) if args.budget else None)
        print(modal.Function.from_name(APP_NAME, "start_development").remote(
            args.baseline_path, budget, args.archive_completed))
    elif args.action == "resources":
        run = state.get("run")
        if args.run_id and (not run or run["id"] != args.run_id):
            run = state.get(f"archive:{args.run_id}")
        if not run:
            raise SystemExit("No matching AAR run")
        print(json.dumps({"id": run["id"], "phase": run["phase"], "budget": run.get("budget"),
                          "stop_reason": run.get("stop_reason"), **resource_summary(run)}, indent=2))
    elif args.action == "tick":
        modal.Function.from_name(APP_NAME, "tick").remote()
    elif args.action == "status":
        print(json.dumps(state.get("run"), indent=2))
    elif args.action == "artifacts":
        run = state.get("run") or {}
        if run.get("phase") != "done" or not run.get("artifacts"):
            raise SystemExit("The development report is still pending.")
        folder = Path("reports") / run["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for path in run["artifacts"]:
            target = folder / Path(path).name
            target.write_bytes(b"".join(checkpoints.read_file(path)))
            print(target)
    else:
        run = state.get("run") or {}
        if args.action == "resume" and run.get("phase") != "hold":
            raise SystemExit("The development run is not on hold.")
        if args.action == "resume" and run.get("held_phase") not in {"plan", "planning", "training", "export", "dataset", "reporting"}:
            raise SystemExit("This stage needs provider job reconciliation before resuming.")
        notes = state.get("operator_messages", [])
        state["operator_messages"] = [*notes[-9:], args.text[:1200]]
        if args.action == "resume":
            run["phase"] = "plan" if run["held_phase"] == "planning" else run["held_phase"]
            if run["phase"] == "reporting":
                run.pop("report_call", None)
            state["run"] = run
        print("Operator note saved.")


if __name__ == "__main__":
    main()
