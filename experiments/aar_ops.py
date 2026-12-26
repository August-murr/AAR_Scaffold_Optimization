"""Local operator controls for the development AAR."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
from dotenv import dotenv_values

from experiments.aar_controller import APP_NAME, SECRET_NAME, STATE_NAME, checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start")
    start.add_argument("baseline_path")
    commands.add_parser("status")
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
    if args.action == "start":
        print(modal.Function.from_name(APP_NAME, "start_development").remote(args.baseline_path))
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
