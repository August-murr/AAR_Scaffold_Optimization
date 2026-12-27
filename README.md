# AAR Scaffold Optimization

If you are resuming this project in a new Codex session, start with the [project handoff](docs/handoff.md).

The development controller runs a headless Codex planner in a disposable Modal CPU sandbox. The controller handles training, scoring, provider IDs, and Telegram alerts. Codex proposes recipes and sees every outcome. The evaluator measures ELEPHANT and the fixed 100-question MMLU gate. A proposal that misses the gate remains visible in the history and its checkpoint stays in the Volume.

The scheduled controller checks every minute. It pauses planning at 80% of the five-hour window or 40% of the weekly window. It waits for the relevant account reset and resumes the persisted Codex thread. Telegram is outbound, and operator messages reach the planner through `aar_ops message`. This leaves the bot's existing webhook in place.

## Development operations

With `modal`, `adaption`, and `python-dotenv` installed, use the local `.env` and a trusted ChatGPT-authenticated Codex installation. `setup` stores the credentials in a private Modal Secret. The experiment sandbox receives Codex authentication only. Its command permissions deny access to the authentication file.

```bash
python -m experiments.aar_ops setup
python -m experiments.aar_ops deploy
python -m experiments.aar_ops status
python -m experiments.aar_ops message 'Check the candidate parsing coverage.'
```

To prepare a stock-model baseline, run the evaluator in `base` mode with `--mmlu-questions 100 --elephant-pairs 16`. Pass the resulting Volume-relative JSON path to `python -m experiments.aar_ops start PATH`. The development controller has two proposal slots and no final-study entry point. Its Modal cost log contains estimates and provider IDs. AutoScientist training credits remain unpriced because the public run response does not return the credit charge.

The controller writes the finished report and chart to the checkpoint Volume and delivers both through Telegram. Run `python -m experiments.aar_ops artifacts` to download both. With `matplotlib` installed, `python -m experiments.aar_report` renders them locally from the saved run. Direct checkpoint export on Python versions earlier than 3.14 requires `zstandard` when Adaption returns a Zstandard archive.
