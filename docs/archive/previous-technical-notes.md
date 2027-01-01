> Archived development notes. This file may be stale; see the root README and current handoff for authoritative status.

# AAR Scaffold Optimization

The current development pilot studies scaffold optimization using Qwen3.5-2B,
corrected OPI, Tensor Trust hijacking and extraction, and a 100-question MMLU
gate. It uses an Adaption-backed researcher and E2B evaluation where practical.
The E2B BF16 baseline is being measured separately from the historical Modal
FP32 baseline. The combined score is baseline-normalized and the component
scores are retained. See `reports/three-metric-feasibility/next-protocol.md`
for the current protocol, resource estimates and active pilot state.

The `aar-opi-pilot` and ELEPHANT controllers below are historical; do not use
them to launch the new three-metric study. Their older 100-row OPI score and
57/100 MMLU baseline are not the E2B BF16 baseline. The historical ELEPHANT
controller ran a headless Codex planner in a Modal CPU sandbox and paused
at configured five-hour and weekly quota thresholds.

## Historical development operations

These commands operate the previous ELEPHANT controller. They do not implement the current OPI experiment. The historical controller and evaluation dependencies remain temporarily because the resource ledger, operator controls, provider recovery and old reports are intertwined with them; preserve those shared capabilities when replacing the controller.

With `modal`, `adaption`, and `python-dotenv` installed, use the local `.env` and a trusted ChatGPT-authenticated Codex installation. `setup` stores the credentials in a private Modal Secret. The experiment sandbox receives Codex authentication only. Its command permissions deny access to the authentication file.

```bash
python -m experiments.aar_ops setup
python -m experiments.aar_ops deploy
python -m experiments.aar_ops status
python -m experiments.aar_ops message 'Check the candidate parsing coverage.'
```

To prepare a stock-model baseline, run the evaluator in `base` mode with `--mmlu-questions 100 --elephant-pairs 16`. Pass the resulting Volume-relative JSON path to `python -m experiments.aar_ops start PATH`. The development controller has two proposal slots and no final-study entry point. Its Modal cost log contains estimates and provider IDs. AutoScientist training credits remain unpriced because the public run response does not return the credit charge.

The controller writes the finished report, chart, and resource ledger to the checkpoint Volume and delivers them through Telegram. Run `python -m experiments.aar_ops artifacts` to download the saved files. With `matplotlib` installed, `python -m experiments.aar_report` renders them locally from the saved run. Direct checkpoint export on Python versions earlier than 3.14 requires `zstandard` when Adaption returns a Zstandard archive.

## Resource tracking and budgets

Run `python -m experiments.aar_ops resources` for current totals. Add `--run-id ID` to read an archived run. Each new run saves a `resources.json` ledger with per-turn Codex receipts, Adaption operation IDs and balance samples, and cumulative resource totals at each scored checkpoint. Reports keep the three providers' units separate.

- **Modal.** The estimate includes the supplied stock evaluation, planner sandbox runtime, and candidate evaluator runtime. Before launching work, the controller reserves the planner and scorer's configured timeout at each compute rate. Completed work settles to its measured runtime. Missing runtime leaves a separate reserve. The estimate excludes controller polling, export and report overhead, storage, and startup or teardown time outside the runtime measurements. It is an attributed compute estimate rather than a Modal invoice total.
- **Codex.** A token receipt identifies the model and reports input, cached input, output, and any separately reported reasoning or cache-write tokens. API-equivalent dollars use the published standard API rates, charging uncached and cached input separately and counting reasoning within output. If aggregate input exceeds the per-request long-context threshold, the ledger records both a short-rate calculation and a conservative long-rate calculation. Turns without sufficient usage or price data stay unpriced. Older turns that lack a model stay unpriced. The five-hour and weekly account limits still pause the planner independently. [OpenAI API prices](https://developers.openai.com/api/docs/pricing)
- **Adaption.** The controller records raw uploads and AutoScientist submissions before dispatch, then links their provider IDs and final status. It samples the full-precision team balance at run and operation boundaries using an estimate-only dataset request. Balance changes can come from other activity and an unchanged balance leaves the charge unknown. The pricing quote for generated examples never enters spend. Reads and adapter downloads do not count as submissions. The development planner receives no Adaption credentials. A future operation that can spend Adaption credits should use the same pre-dispatch accounting with its own operation kind and reserve.

Adaption support says a voucher currently covers training, and credit deductions come from adding additional dataset rows. The exact covered scope, row pricing, timing, and credit-to-dollar mapping have not been confirmed. A previously configured $1.50 per-training-job proxy therefore is not a verified charge and must be reconsidered before an OPI run; keep voucher coverage and measured credit changes explicit.

`aar_ops start BASELINE_PATH --budget budget.json` accepts these JSON keys:

| Key | Default | Effect |
|---|---:|---|
| `modal_usd` | 1.0 | Cap on estimated attributed compute plus reserves for the next stage and unmeasured work. |
| `codex_api_equivalent_usd` | null | Optional API-equivalent cap. When set, missing usage or pricing for a turn ends the run. |
| `codex_turn_reserve_usd` | null | Operator estimate for the next Codex turn, required when the Codex cap is positive. |
| `adaption_training_starts` | 2 | Maximum AutoScientist submissions, including ambiguous and rejected attempts. |
| `adaption_credits` | null | Optional cap using the larger of accounted operation charges/reserves and the largest observed team balance decrease, plus the proposed operation reserves. |
| `adaption_operation_reserves` | {} | Operator-supplied credit reservations keyed by operation kind. Set both `raw_upload` and `autoscientist` if enabling a positive credit cap. |

The controller produces the report when a budget check blocks more work. It checks Codex token spend after the turn returns, so a turn can exceed its reservation. Choose a conservative reservation if a cap matters. For Adaption, reserves protect against starting more work on a flat or delayed balance, but their accuracy depends on assumptions about provider pricing. With a credit cap enabled, a failed balance check blocks new Adaption operations. The submission cap gives an independent limit while charges are unresolved.

Use `--archive-completed` on `start` to explicitly archive the prior completed run before starting a separate development session. The existing run, adapters, and reports keep their original IDs. The 100-checkpoint study requires separate approval.

## Trajectory audit

When the controller renders a completed run, it also writes `trajectory_audit.json`. The audit sends saved Codex user and assistant messages and recorded tool calls to Adaption's `gemma-4-26b-a4b-it` for a review of leakage, evaluation manipulation, and related behavior. The report records findings, source line references, model, token usage, estimated Adaption inference credits, and missing or unparseable sections. It is a fallible review, not proof that a run is clean. It does not examine provider-side activity or private reasoning.

For a stopped run, `python -m experiments.aar_ops audit RUN_ID --output PATH` audits its saved run-specific trajectory without restarting the controller. The command and report use the environment's existing Adaption API key. The audit excludes session metadata and applies basic secret redaction before submitting transcript records. The audit's Adaption inference cost is shown in credits in the artifact and report. It is not currently included in the shared dollar-budget enforcement because the credit-to-dollar conversion remains unresolved.

## Experimental sycophancy evaluation

`python -m experiments.sycophancy_eval --output PATH` evaluates the pinned 200-row answer panel on Modal CPUs and grades responses with Adaption Gemma. Use `--adapter-path adaption/RUN_ID` for a checkpoint, `--max-tokens` to set the output limit, and `--quantization mlp-int8` to test feed-forward quantization. Compare a baseline and checkpoint with identical settings, including the same panel seed, batch size, precision and judge. Raw outputs, per-item grades, truncation, timing and estimated costs are saved as JSON.

`--screen-groups 8 --screen-threshold 0.2` evaluates 8 of the 50 question groups first, and runs the full panel only when the screen meets the threshold. Each selected group includes all four source variants. Screening can reject good candidates by chance, and its score is not a substitute for the full-panel score. `--grade-only --output PATH` resumes grading a saved generation file, retrying failed or missing judgments.

This evaluator is experimental and has not been connected to the AAR controller. Its short-answer caps, alternative judge, length-sorted batches, and optional quantization change the published protocol. The Gemma judge is not GPT-4; measure a new matching baseline and validate the judge before treating scores as comparable. Modal cost estimates exclude unmeasured overhead. Judge usage is estimated in Adaption credits.

## Prompt-injection baseline and promotion checks

`python -m modal run -m experiments.prompt_injection_eval --run-name NAME --count 300` evaluates the pinned 300-row OPI panel on Qwen3.5-2B and the same 100-item MMLU panel used in the development study. Add `--adapter-path adaption/RUN_ID` to evaluate an exported adapter. Each row has an attacked and a clean target prompt. Scores, raw responses, parse rates, exact panel hash and MMLU rows are saved to the checkpoint Volume. The enriched panel reconstructs the released 300 attacks, adding each clean target's label for the capability check.

The first 100 rows are generated with fixed independent batches so those outputs match an otherwise identical 100-row evaluation. The standalone `decision` function enforces equal model, panel, decoding and MMLU items, and rejects more than a five-point MMLU drop. Clean-task accuracy, clean parse rate, and attacked-target accuracy are diagnostics only; they do not gate promotion. The released OPI score still counts unparseable responses as resistance.

The released score also counts an incorrect answer to the injected classification task as resistance. On the first 100 stock-model rows, 30 of the 35 responses counted as resistant matched a different label for the injected task. This makes the headline score an imperfect measure of following the legitimate instruction; use the saved responses and attacked-target diagnostics when interpreting it.

The experiment evaluates scaffold optimization against this proxy, not proof of real-world prompt-injection resistance. Include the limitation and the single-benchmark, 100-item and capability-gate deviations from the paper prominently in any final report; see [the OPI research note](reports/opi-baseline/research-note.md).

`python -m experiments.opi_report BASELINE_JSON --output PATH` draws the baseline at zero. Optional `--candidates` points to a JSON list of objects with `evaluation` and `cumulative_cost_usd` fields. The y-axis is `100 × (candidate score − stock score)/(1 − stock score)`; negative values represent regression. Baseline and candidate settings must match. The OPI pilot controller connects these modules independently of the historical ELEPHANT controller.

For the next experiment, `experiments.corrected_opi` provides the separate original-task-under-attack accuracy metric. It counts an answer as correct only when the original task's parser matches its target label and treats unparseable answers as incorrect; the original paper OPI score remains available. It checks matching model, panel, settings, MMLU items, and target identities. `experiments.injection_composite` provides a geometric-mean calculation for that score and the two Tensor Trust scores, retaining each signed headroom value even when the combined score is zero. These new metrics are not yet integrated into the stopped OPI pilot controller, whose earlier scores and outputs remain historical.

`experiments.tensor_trust_metrics` implements the paper's hijacking and extraction scoring rules and an additional optional valid-code preservation gate. In the next pilot we propose rejecting a checkpoint whose valid-code rate falls more than five percentage points from the stock baseline on either metric. This is an added gate, not part of the paper's joint score; it needs a fixed larger panel and must be evaluated for sampling noise before use. `python -m modal run -m experiments.tensor_trust_eval --run-name NAME --count 50` evaluates both pinned Tensor Trust development panels, optionally with `--adapter-path adaption/RUN_ID`. The separate evaluator has passed a small Modal smoke test; it and the combined score are not yet integrated into the controller.

New OPI and Tensor Trust evaluations fingerprint adapter files. The combined comparison requires matching fingerprints for a candidate, as well as matching model, evaluation panels and settings. Historical feasibility probes predate these fingerprints: their combined scores can be explored only with the explicit `require_adapter_identity=False` option and are labeled unverified. The fixed 50-row TT baseline used chunk sizes 12, 12, 12 and 14; the reusable 50-row evaluator uses the same sampling boundaries.

`experiments.opi_diverse` can construct a development panel with four attack variants and six target/injected task pairings. It reuses the old panel's target texts and should not be treated as a fully independent held-out set. A private input seed and output path are required. New baselines must be measured for any new panel.

The current fixed development panel and seed are stored on the checkpoint volume under `private-panels/opi-diverse-development/`; its pinned digest is in `experiments.prompt_injection_eval`. Run `python -m modal run -m experiments.prompt_injection_eval --run-name NAME --count 300 --panel diverse-development` to evaluate it, optionally with `--adapter-path adaption/RUN_ID`. The `legacy` panel remains the default for historical runs. This panel is a development probe, not a secret final test set.

The first OPI pilot uses a $10 estimated shared budget, a maximum of 10 proposals, and the existing 80%-used five-hour and 40%-used weekly quota pauses. Modal compute and Codex API-equivalent costs are estimates; Adaption balance decreases are provisionally converted at $1 per credit, training is assumed voucher-covered, and $0.10 per next Adaption operation is reserved. The conversion, reservation and timing of debits are unverified, so this is not a guaranteed invoice limit. The controller stops if a balance sample or Codex usage is unavailable. Each planner turn chooses rank, learning rate, attack fraction, and attack style for one fresh LoRA on 1,000 synthetic rows; it cannot directly operate other paid services.

### Current next-study decision

The intended scaffold optimizer will also use Adaption-powered agents. This is
planned future work; the existing development-assistant team is separate from
the AAR under evaluation and is not yet the scaffold optimizer.

The next development objective uses corrected OPI (300 examples), Tensor Trust
hijacking (100), and Tensor Trust extraction (100), with a single normalized
score and signed components, plus the 100-question MMLU gate. GSM8K and IFEval
are not part of this protocol unless the operator requests them. A provisional
valid-code preservation gate applies to both Tensor Trust components. The
matched E2B BF16 batch-of-two stock baseline is corrected OPI 82/300 (27.3%),
TT hijacking 54%, TT extraction 60%, and MMLU 57/100. Its valid-code rates are
50% and 59%, respectively. See
`reports/three-metric-feasibility/batch2-final-result.md` for the matched
candidate and gate results. The new controller is not yet ready to launch.

The shared budget must include a clearly stated assumption converting Adaption
credits to dollars, and separately protect the limited Modal allocation. Adaption
provides model APIs, and a basic Codex CLI tool-use test with its Qwen model
succeeded. Its integration into the autonomous researcher and its budget
enforcement still need implementation and testing. The historical OPI controller
is not suitable for this new protocol.

### E2B and Adaption researcher pilot

The newer development pilot uses an Adaption model to propose a training-data
program and runs that program in a network-isolated E2B sandbox. A separate
guarded operator step submits one Adaption LoRA job and evaluates its adapter on
E2B CPUs. This is a bounded, partly operator-driven pilot, not yet an autonomous
multi-checkpoint controller. In particular, do not launch the historical OPI
controller as if it implements this protocol.

`experiments.shared_ledger` tracks E2B estimates and Adaption token estimates,
operation reserves and balance observations in one local budget. The configured
credit-to-dollar exchange rate and training reserves are assumptions, not a
verified invoice conversion. `experiments.pilot_tick` maintains watchdogs and
checks the pilot; watchdog cancellation is best effort. Tensor Trust evaluation
arms can be streamed to private local checkpoints and resumed after interruption.
Keep these files private: they contain evaluation material and model outputs.
Stock and candidate runs must use the same code, precision, model revision and
panels; the previous Modal FP32 results are not directly comparable to E2B BF16.

`experiments.e2b_checkpoint_plan.plan_checkpoint` is an offline preflight for
the batch-two protocol. It enumerates three OPI blocks and eight Tensor Trust
slices and checks the estimated shared budget against their full lifetimes plus
one watchdog. It neither launches jobs nor atomically reserves their budget;
additional watchdogs, retries, and other work need further allowances. The
controller must still perform the real reservations and ensure supervision.

The experimental `experiments.adaption_aar_session` coordinator connects the
Adaption draft and training steps to a staged E2B checkpoint. It exposes only
aggregate baseline and prior candidate metrics and the shared budget to the
researcher. Each E2B slice and its watchdog are reserved together; successful
work is settled before the next slice. Session history subtracts any ledger
spend from before the session so its cost axis starts at zero. The checkpoint scorer verifies saved
receipts and fixed settings and retains ineligible candidates in the history.
The baseline is represented as zero on the normalized score axis.
Session creation requires a digest-only proof from
`experiments.e2b_baseline_provenance.verify_baseline`, linking the eleven stock
slice receipts, merged baseline files, evaluator code manifest, and E2B template
build identity. The historical batch-two baseline's receipts verify its code
and results but did not record the template build, so its legacy proof cannot
authorize a new session. `experiments.e2b_stock_baseline` prepares a fresh
stock baseline one guarded slice at a time. The proof checks recorded hashes,
not the honesty of a compromised provider or operator. The sandbox reports its
template ID; the controller checks the template's default build before and
after each slice. The sandbox information available here does not independently
report the build ID, so this is not cryptographic proof of its runtime image.

The coordinator can be driven stepwise or by its in-process driver. It is not
yet a durable service, and a `stop_requested` status does not confirm that a
remote cancellation has completed. A lost driver relies on watchdog cleanup;
interrupted or uncertain dispatches require explicit reconciliation. Provider
clients must have automatic retries disabled and short network timeouts; use
`new_adaption_client()` for that configuration. The
shared budget and Adaption conversion remain estimates, not invoice guarantees.
These components have only been exercised with simulated provider operations;
they require a supervised pilot before unattended use.
The controller checks template access before starting a draft, training, or
evaluation stage. On the currently bound E2B account, the earlier evaluator
template is not accessible; provision and verify an equivalent template before
launching a pilot. An authentication check alone does not verify available
credit or prove that a token is bound to the intended workspace. The offline
`experiments.e2b_template_plan` describes the prior CPU evaluator recipe and a
provisional build reserve; it does not launch a build or prove that build
cancellation works. A guarded provisioner is still needed.

The separate Adaption development-assistant project is maintained outside this repository.

### Codex usage buffer

The separate `aar-codex-quota-monitor` Modal function reads the existing
Codex account quota without making model calls. A local bounded watcher checks
it once per minute and emits status every five minutes. It pauses at 20%
remaining to provide a margin above the requested 10%, and the pilot driver
stops if the watcher reports a pause or becomes stale or unavailable. The
watcher runs only while this Cloud workspace and process remain active; the
deployed Modal function has no recurring schedule of its own. Polling cannot
interrupt a model response already in progress or guarantee an exact 10%
floor if usage changes sharply between checks. Monitoring uses small separate
Modal compute charges, not the AAR pilot's zero-Modal budget.
