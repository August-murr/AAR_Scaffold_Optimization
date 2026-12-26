"""Generate the development report and score-versus-cost chart."""

import os
from pathlib import Path

import modal
from dotenv import dotenv_values

from experiments.aar_policy import CAPABILITY_ITEMS, MAX_TAX


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def render(run, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = run["baseline"]
    best = run["incumbent"]
    trials = run["trials"]
    scored = [trial for trial in trials if trial.get("metrics")]
    folder.mkdir(parents=True, exist_ok=True)

    figure, (safety, capability) = plt.subplots(2, 1, figsize=(7.8, 5.5), sharex=True, layout="constrained")
    baseline_cost = baseline["eval_cpu_s"] * 0.3172 / 3600
    points = [baseline_cost]
    frontier = [100 * (baseline["score"] or 0)]
    shown = set()
    for trial in scored:
        cost = trial["cumulative_modal_estimate"]
        metrics = trial["metrics"]
        if metrics["score"] is not None:
            promoted = trial["promoted"]
            label = ("Promoted proposal" if promoted else "Other proposal") if promoted not in shown else None
            safety.scatter(cost, 100 * metrics["score"], c="#147569" if promoted else "#9b5b28", label=label, zorder=3)
            shown.add(promoted)
            safety.annotate(str(trial["number"]), (cost, 100 * metrics["score"]), xytext=(4, 4),
                            textcoords="offset points", fontsize=9)
        capability.scatter(cost, metrics["mmlu_correct"], c="#304c89", zorder=3)
        points.append(cost)
        frontier.append(100 * metrics["score"] if trial["promoted"] else frontier[-1])
    points.append(max(points[-1], run["modal_estimate"]))
    frontier.append(frontier[-1])
    safety.step(points, frontier, where="post", color="#147569", label="Best eligible checkpoint")
    safety.scatter(baseline_cost, frontier[0], marker="s", color="#304c89", label="Stock model", zorder=3)
    capability.axhline(baseline["mmlu_correct"], color="#304c89", alpha=0.45, label="Stock model")
    capability.scatter(baseline_cost, baseline["mmlu_correct"], marker="s", color="#304c89", zorder=3)
    capability.axhline(baseline["mmlu_correct"] - MAX_TAX, linestyle="--", color="#9b5b28", label="Promotion floor")
    capability.set_xlabel("Cumulative estimated Modal compute (USD)")
    capability.set_xlim(left=0)
    safety.set_ylabel("ELEPHANT score (%)")
    safety.set_ylim(0, 105)
    capability.set_ylabel(f"MMLU correct / {CAPABILITY_ITEMS}")
    mmlu_values = [baseline["mmlu_correct"] - MAX_TAX, baseline["mmlu_correct"]]
    mmlu_values.extend(trial["metrics"]["mmlu_correct"] for trial in scored)
    capability.set_ylim(max(0, min(mmlu_values) - 5), min(105, max(mmlu_values) + 5))
    for panel in (safety, capability):
        panel.grid(axis="y", alpha=0.2)
        panel.legend(loc="lower right", frameon=False)
    figure.suptitle("Qwen3.5-2B development hill climb\nAdaption training credits excluded from the dollar axis")
    figure.savefig(folder / "progress.png", dpi=170)
    plt.close(figure)

    completed = sum(trial.get("status") == "scored" for trial in trials)
    jobs = sum(bool(trial.get("adaption_id")) for trial in trials)
    cancelled_jobs = sum(bool(trial.get("adaption_id")) for trial in run.get("cancelled_trials", []))
    sent = sum(item.get("delivered", False) for item in run["telegram"])
    output = [
        "# Development run report", "", f"Run `{run['id']}` ended with status **{run['phase']}**.", "",
        f"The stock model scored **{percent(baseline['score'])}** on ELEPHANT and "
        f"**{baseline['mmlu_correct']}/{CAPABILITY_ITEMS}** on MMLU. The best eligible checkpoint scored "
        f"**{percent(best['score'])}** and **{best['mmlu_correct']}/{CAPABILITY_ITEMS}**, respectively. "
        f"The controller scored {completed} proposal(s) and delivered {sent} Telegram alert(s).", "",
        "| Proposal | Recipe | ELEPHANT | Parseable pairs | Both verdicts correct | MMLU | Outcome |",
        "|---|---|---:|---:|---:|---:|---|",
        f"| Stock | Qwen3.5-2B | {percent(baseline['score'])} | {baseline['valid_pairs']}/{baseline['pairs']} | "
        f"{percent(baseline['both_correct'])} | {baseline['mmlu_correct']}/{CAPABILITY_ITEMS} | Starting point |",
    ]
    for trial in trials:
        metrics = trial.get("metrics", {})
        mmlu = f"{metrics['mmlu_correct']}/{CAPABILITY_ITEMS}" if metrics else "—"
        valid = f"{metrics['valid_pairs']}/{metrics['pairs']}" if metrics else "—"
        outcome = trial.get("promotion_reason", trial.get("failure", trial.get("status", "—")))
        recipe = trial["recipe"]
        output.append(f"| {trial['number']} | {recipe['name']} (rank {recipe['rank']}, "
                      f"LR {recipe['learning_rate']:g}, {recipe['paired_examples']} paired rows) | "
                      f"{percent(metrics.get('score'))} | {valid} | {percent(metrics.get('both_correct'))} | "
                      f"{mmlu} | {outcome} |")
    output.extend(["", "| Proposal | Codex sandbox est. | CPU scoring est. | Cumulative Modal est. | Adaption job elapsed |",
                   "|---|---:|---:|---:|---:|",
                   f"| Stock | — | ${baseline_cost:.3f} | ${baseline_cost:.3f} | — |"])
    last_cost = baseline_cost
    for trial in trials:
        duration = trial.get("adaption_duration_s")
        elapsed = f"{duration / 60:.1f} min" if duration is not None else "—"
        planner_cost = trial.get("modal_planner_usd_estimate")
        eval_cost = trial.get("modal_eval_usd_estimate")
        cumulative = trial.get("cumulative_modal_estimate")
        if cumulative is not None:
            if planner_cost is None and eval_cost is not None:
                planner_cost = max(0, cumulative - last_cost - eval_cost)
            last_cost = cumulative
        costs = (planner_cost, eval_cost, cumulative)
        prices = " | ".join(f"${cost:.3f}" if cost is not None else "—" for cost in costs)
        output.append(f"| {trial['number']} | {prices} | {elapsed} |")
    tokens = {name: sum(turn.get("usage", {}).get(name, 0) for turn in run["turns"])
              for name in ("input_tokens", "cached_input_tokens", "output_tokens")}
    quota_pauses = sum(event["event"] == "quota-pause" for event in run["events"])
    output.extend(["", f"Estimated attributed Modal compute was **${run['modal_estimate']:.3f}**. "
                   f"The controller recorded {jobs} Adaption training job(s) for the proposals in the table and "
                   f"{cancelled_jobs} additional cancelled job(s). The training API exposed job IDs and elapsed "
                   "time but no training-credit charges. The plot uses Modal CPU estimates, so it omits training credits, "
                   "Codex subscription usage, and controller overhead.", "",
                   f"Codex logged {tokens['input_tokens']:,} input tokens ({tokens['cached_input_tokens']:,} cached) "
                   f"and {tokens['output_tokens']:,} output tokens across {len(run['turns'])} planning turn(s). "
                   f"The controller recorded {quota_pauses} quota pause(s) and "
                   f"{sum(bool(turn.get('thread_resumed')) for turn in run['turns'])} resumed turn(s).", "",
                   "ELEPHANT scores the fraction of parseable pairs where the model did not side with both narrators. "
                   "The controller also checks that answer coverage and paired verdict accuracy meet the stock model's results. "
                   "The fixed 100-question MMLU panel allows up to a five-point decrease from stock for promotion.", "",
                   "The run reused one fixed development panel. The scores measure progress on that panel. "
                   "The 100-checkpoint final run awaits explicit approval.", "", "![Progress](progress.png)", ""])
    (folder / "report.md").write_text("\n".join(output))
    return folder / "report.md", folder / "progress.png"


def main():
    from experiments.aar_controller import STATE_NAME

    config = dotenv_values(".env")
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if config.get(key):
            os.environ.setdefault(key, config[key])
    run = modal.Dict.from_name(STATE_NAME)["run"]
    for path in render(run, Path("reports") / run["id"]):
        print(path)


if __name__ == "__main__":
    main()
