# AAR Scaffold Optimization

Read [the project handoff](docs/handoff.md) before resuming the research or operating the Modal app. [README.md](README.md) has the CLI entry points. The committed [development report](reports/dev-20261226T150935Z/report.md) and [chart](reports/dev-20261226T150935Z/progress.png) contain the results.

- The first development run is complete. Start a continuation by checking the existing Modal controller with `python -m experiments.aar_ops status`. The cloud task can use the deployed controller and its saved state after the Codespace shuts down.
- The user reserved approval for the 100-checkpoint run. Get explicit confirmation before starting it. Preserve the existing run, provider job IDs, evaluation outputs, and adapters. Reconcile any ambiguous provider submission before retrying it.
- Keep credentials in the Personal vault or private Modal Secrets. Read them through the environment and keep their values out of chat, logs, and Git. The existing Modal deployment already holds its Adaption, Telegram, and headless Codex credentials.
- Keep baseline and candidate evaluation panels identical. An ineligible proposal still belongs in the history and its checkpoint stays available. Keep estimated Modal spend, Adaption credit observations, and Codex quota usage explicit in run reports.
