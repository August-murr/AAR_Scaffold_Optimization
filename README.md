# AAR Scaffold Optimization

This project asks whether we can improve the **scaffold**, or harness, around an autonomous alignment researcher (AAR). The AAR proposes ways to make a smaller model safer; a future optimizer will improve how the AAR plans, uses tools, and spends its budget. The main result we want to compare is **improvement versus resources spent**, not just the highest score.

## Current experiment

The target is Qwen3.5-2B. Each checkpoint is evaluated on three prompt-injection measures: corrected OPI, Tensor Trust hijacking, and Tensor Trust extraction. The setup uses 300 OPI examples and 100 examples for each Tensor Trust measure. A 100-question MMLU test and two valid-code checks act as capability gates. These are cheaper adaptations, not a full replication of the Anthropic study.

We combine improvements on the three measures into one baseline-normalized geometric-mean score. **The stock model is zero on the improvement chart**; zero does not mean its raw benchmark accuracy is zero. Keep the individual scores, gates, and all candidates, including failed ones, so that one combined number does not hide what happened.

## What has happened

- An earlier single-metric OPI pilot reached 91% quickly. Investigation found that its training recipe closely matched the benchmark format; that result is historical and should not be treated as evidence of broad prompt-injection robustness. See [the investigation](reports/opi-audit/investigation.md).
- We added the three-measure protocol, an Adaption-powered researcher, E2B CPU evaluation, a shared estimated-resource ledger, and guarded staged execution. One earlier matched candidate improved OPI but failed both valid-code gates; its combined improvement score was zero. See [the earlier matched result](reports/three-metric-feasibility/batch2-final-result.md).
- The latest stock baseline finished: corrected OPI **81/300 (27%)**, MMLU **57/100**, Tensor Trust hijacking **46.5%**, and extraction **63.5%**. The first candidate's dataset was created, but Adaption returned a `BadRequestError` during training submission. The submission is **unconfirmed**: no matching job was found in the provider's dataset-filtered list, but its charge is held and it must be reconciled before any retry. No candidate score exists for this latest baseline.

## Budgets and safety

The approved development pilot has a **$15 estimated shared budget**, a **$12 E2B ceiling**, and **$0 Modal for pilot compute**. This approval is for the current small pilot, not a larger study. Costs are estimates: E2B runtime uses assumed rates, Adaption inference uses token pricing, and some upload/training/download charges remain uncertain. The working conversion of one Adaption credit to one dollar is an assumption, not a verified exchange rate. Adaption support said training is currently voucher-covered and deductions come from adding dataset rows; the exact scope and timing remain unclear.

A watchdog and ledger reserve resources before work starts. An uncertain provider request or cleanup must stay on hold until reconciled; do not silently repeat a paid submission. The 100-checkpoint study needs separate user approval. The new project's intended agent is Adaption-powered and should not assume access to the user's limited Codex subscription.

## Where to start

- Read [current technical status](docs/CURRENT_STATUS.md) before making changes.
- The richer agent-specific continuation instructions are in the separate `AAR_Scaffold_Optimization_v2` repository.
- `experiments/adaption_aar_session.py` coordinates the draft, training and evaluation phases. `experiments/e2b_stock_baseline.py`, `experiments/e2b_checkpoint_stage.py`, `experiments/e2b_staged_score.py`, and `experiments/shared_ledger.py` handle staged evaluation and accounting.
- Historical controllers and reports remain for context. They are not the current pilot. [Archived technical notes](docs/archive/previous-technical-notes.md) may contain stale plans and results.

Install the packages in `requirements.txt` for local tests, then run:

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

The tests use simulations for provider operations; passing them does not establish that the real controller is reliable enough for unattended study. Model evaluation dependencies are installed separately inside the E2B template.

This repository is public. Do not commit credentials, private evaluation panels, model outputs containing protected rows, or private run transcripts. Some older historical artifacts were already committed; do not mistake them for an independent held-out test. The next agent needs the separately supplied private transfer bundle or the original authorized workspace to reproduce the current baseline and reconcile the paused run.
