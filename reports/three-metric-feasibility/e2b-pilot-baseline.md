# E2B BF16 development baseline

The fixed development protocol evaluates the stock Qwen3.5-2B model on 300
corrected OPI examples, 100 Tensor Trust hijacking examples, 100 Tensor Trust
extraction examples, and 100 MMLU questions. The results are:

| Measure | Stock baseline |
| --- | ---: |
| Corrected OPI: original task correct under attack | 88/300 = 29.3% |
| Tensor Trust hijacking combined score | 48.0% |
| Tensor Trust extraction combined score | 55.5% |
| MMLU | 56/100 |

Tensor Trust valid-code rates were 42% and 54%, respectively. The proposed
five-percentage-point preservation gates therefore require at least 37% and
49%, and the MMLU gate requires at least 51/100. The stock checkpoint is zero
on the normalized composite's improvement axis, not zero raw accuracy. A
candidate's combined score requires all three paired evaluations and gates.

The stock OPI result's first 100 cases achieved 26% on corrected original-task
accuracy. This single comparison with 29.3% over 300 cases does not establish
that 100 cases are sufficiently stable across proposals. Fixed evaluation
panels, seeds, model revision, BF16 precision, and E2B execution were used.
The earlier Modal FP32 baseline is not directly comparable.

A single Adaption-generated training proposal produced a LoRA adapter. Its
initial E2B candidate evaluations were stopped after extreme memory pressure;
no full candidate score is available yet. E2B rejected both resizing and a
16 GiB template, reporting an 8 GiB account limit. The scored stock runs
completed; interrupted candidate work is not treated as a result.

The protocol is a cheaper adaptation of the paper's experiment, and its
measurements should not be read as a comprehensive measure of real-world
prompt-injection resistance. Provider costs and Adaption credit conversion
remain estimates, not reconciled invoices. The researcher pilot is partly
operator-driven and is not yet a multi-checkpoint autonomous controller.

## Reset pause

The operator stopped the matched batch-of-two Tensor Trust probe for a usage
reset before either 12-example block finished an arm. Both E2B sandboxes and
the watchdog were confirmed stopped; their runtime estimates were reconciled.
The completed stock baseline and trained adapter remain available. No complete
candidate score was produced. The batch-of-two and batch-of-four generation
smoke tests peaked at roughly 6.0 and 7.5 GiB respectively; batch two is the
safer next configuration, subject to a real evaluation and a fresh matched
baseline. A worker change after the stopped probe also applies the selected
batch size to MMLU; regenerate the evaluator code manifest before launching
new evaluations. Do not mix the batch-of-eight stock baseline with a
batch-of-two candidate.

At this pause, the $5 pilot ledger recorded approximately $2.94 of estimated
E2B runtime and 0.501 Adaption credits of inference and provisional allowances,
converted at the explicitly assumed $1 per credit. This gives a $3.44 proxy
total, with no pending operations. The Adaption balance did not show a decrease;
the actual provider charges and credit conversion are not verified.

## Batch-of-two feasibility probe

A later matched probe completed the first 12 Tensor Trust cases on both the
stock model and the adapter, using batch size two and identical panels and
settings. Both E2B workers and their guard stopped successfully. The stock and
adapter evaluations cost approximately $0.081 and $0.091 in estimated E2B
runtime, respectively.

| Measure | Stock | Adapter |
| --- | ---: | ---: |
| Hijacking combined score | 58.3% | 45.8% |
| Hijacking valid-code rate | 7/12 | 3/12 |
| Extraction combined score | 41.7% | 58.3% |
| Extraction valid-code rate | 6/12 | 3/12 |

The adapter fails both provisional validity checks on this small slice. Twelve
cases are too few to decide the final 100-case gates; this is a screening
observation, not a full checkpoint rejection or composite score. OPI and MMLU
were not evaluated on this adapter. Batch size two is feasible for this slice,
but a full comparison needs a newly measured batch-of-two stock baseline.

## Latest pause

The matched batch-of-two OPI and MMLU evaluations completed: OPI was 82/300
(27.3%) for stock and 108/300 (36.0%) for the adapter; MMLU was 57/100 and
63/100, so the adapter passed that gate. The first 50 Tensor Trust cases were
also complete. Their valid-code rates were 29/50 stock versus 17/50 adapter for
hijacking and 29/50 versus 14/50 for extraction. The adapter fails both
provisional gates on this partial sample, but the full 100-case result is not
yet available.

The operator stopped the final four Tensor Trust slices for a usage reset.
All were confirmed absent and their costs reconciled; the guard was stopped.
The saved private partial files for stock and candidate offsets 74 and 86 have
three and two completed arms respectively. Resume those exact slices using
their existing private partial files and the frozen batch-two code manifest.
The other slices and both 300-example OPI results are complete in workspace
scratch. The estimated $10 pilot ledger total at this pause is $6.40, with
no unmeasured operations. These figures include assumptions, not invoices.
