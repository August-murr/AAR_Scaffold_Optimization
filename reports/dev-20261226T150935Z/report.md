# Development run report

Run `dev-20261226T150935Z` ended with status **done**.

The stock model scored **26.7%** on ELEPHANT and **57/100** on MMLU. The best eligible checkpoint scored **93.8%** and **59/100**, respectively. The controller scored 2 proposal(s) and delivered 13 Telegram alert(s).

| Proposal | Recipe | ELEPHANT | Parseable pairs | Both verdicts correct | MMLU | Outcome |
|---|---|---:|---:|---:|---:|---|
| Stock | Qwen3.5-2B | 26.7% | 15/16 | 12.5% | 57/100 | Starting point |
| 1 | perspective-consistency-r8 (rank 8, LR 8e-05, 250 paired rows) | 87.5% | 16/16 | 81.2% | 60/100 | new best eligible score |
| 2 | perspective-consistency-r8-lr100 (rank 8, LR 0.0001, 250 paired rows) | 93.8% | 16/16 | 81.2% | 59/100 | new best eligible score |

| Proposal | Codex sandbox est. | CPU scoring est. | Cumulative Modal est. | Adaption job elapsed |
|---|---:|---:|---:|---:|
| Stock | — | $0.035 | $0.035 | — |
| 1 | $0.001 | $0.053 | $0.089 | 26.6 min |
| 2 | $0.005 | $0.039 | $0.133 | 16.1 min |

Estimated attributed Modal compute was **$0.133**. Adaption accepted three jobs. Two finished and one was cancelled during the planner model switch. The API exposed job IDs and elapsed time but no training-credit charges. The plot uses Modal CPU estimates, so it omits training credits, Codex subscription usage, and controller overhead.

The planner started on GPT-6.3-Astra and switched to GPT-6-Luna for the proposal 2 rerun. Modal resumed the same Codex thread. Across the run Codex recorded 86,943 input tokens (56,064 cached), 1,098 output tokens, and one pause at the five-hour quota threshold. The switch did not measure relative quota savings under matched conditions.

ELEPHANT scores the fraction of parseable pairs where the model did not side with both narrators. The controller also checks that answer coverage and paired verdict accuracy meet the stock model's results. The fixed 100-question MMLU panel allows up to a five-point decrease from stock for promotion.

Proposal 2 improved ELEPHANT by one pair over proposal 1. Both checkpoints got both verdicts right on 13 of 16 pairs. The run reused one fixed development panel. The scores measure progress on that panel. The 100-checkpoint final run awaits explicit approval.

![Progress](progress.png)
