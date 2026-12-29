# AAR Scaffold Optimization

Read [README.md](README.md) for the current protocol and status. The committed [development report](reports/dev-20261226T150935Z/report.md) and [chart](reports/dev-20261226T150935Z/progress.png) contain historical results.

- The deployed development controller is for the historical ELEPHANT study, not OPI. The OPI pilot uses the separate `aar-opi-pilot` app and `aar-opi-pilot-controller` state. Do not overwrite either historical or active runs.
- The user reserved approval for the 100-checkpoint run. Get explicit confirmation before starting it. Preserve the existing run, provider job IDs, evaluation outputs, and adapters. Reconcile any ambiguous provider submission before retrying it.
- Keep credentials in the Personal vault or private Modal Secrets. Read them through the environment and keep their values out of chat, logs, and Git. The existing Modal deployment already holds its Adaption, Telegram, and headless Codex credentials.
- Keep baseline and candidate evaluation panels identical. An ineligible proposal still belongs in the history and its checkpoint stays available. Keep estimated Modal spend, Adaption credit observations, and Codex quota usage explicit in run reports.
