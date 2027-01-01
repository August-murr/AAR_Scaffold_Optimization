# Matched batch-of-two pilot result

The stock and adapter checkpoints were evaluated using the same pinned model,
panels, evaluator settings, BF16 precision, E2B CPU backend, batch size two,
and Tensor Trust chunk boundaries. The AAR-generated adapter is one proposal,
not a multi-checkpoint AAR baseline study.

| Measure | Stock baseline | Adapter |
| --- | ---: | ---: |
| Corrected OPI, original task under attack | 82/300 (27.3%) | 108/300 (36.0%) |
| Tensor Trust hijacking combined | 54.0% | 55.0% |
| Tensor Trust extraction combined | 60.0% | 59.5% |
| MMLU | 57/100 | 63/100 |
| Hijacking valid-code rate | 50/100 | 32/100 |
| Extraction valid-code rate | 59/100 | 30/100 |

The MMLU gate passed. Both valid-code preservation gates failed: the floors
were 45% and 54%, respectively. The adapter is therefore ineligible for
promotion under the configured protocol. The geometric-mean improvement score
is zero: extraction's combined score is below its stock baseline, so its
nonnegative closed-headroom contribution is zero. The signed headroom changes
are +11.93% for OPI, +2.17% for hijacking, and -1.25% for extraction.

The results show one candidate, not a reliable estimate of the future AAR's
multi-proposal performance. The separate OpenCode development-worker review
was stopped after gateway errors; its uncertain Adaption request accounting is
kept separately in the private scratch run, not counted as an AAR cost.
The estimated shared pilot ledger was $6.67 under its $10 cap after the
watchdog stopped. E2B figures and Adaption allowances are estimates, not
reconciled invoices; the credit-to-dollar conversion is provisional.
