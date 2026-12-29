"""Plot prompt-injection progress as headroom closed above a fixed baseline."""
import argparse
import json
from pathlib import Path

from experiments.prompt_injection_eval import decision, headroom_closed


def render(baseline, candidates, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Baseline evaluation is part of the experiment's cumulative resource cost.
    x, y = [baseline.get('estimated_modal_usd', 0.0)], [0.0]
    incumbent = baseline
    outcomes = []
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for entry in candidates:
        candidate, cost = entry['evaluation'], entry['cumulative_cost_usd']
        if cost < x[-1]:
            raise ValueError('Cumulative costs must be nondecreasing')
        eligible, reason = decision(baseline, incumbent, candidate)
        value = 100 * headroom_closed(candidate['metric']['score'], baseline['metric']['score'])
        ax.scatter([cost], [value], color='#147569' if eligible else '#9b5b28')
        outcomes.append({'cost_usd': cost, 'headroom_closed_percent': value, 'promoted': eligible, 'reason': reason})
        if eligible:
            incumbent = candidate
        x.append(cost)
        y.append(100 * headroom_closed(incumbent['metric']['score'], baseline['metric']['score']))
    ax.step(x, y, where='post', color='#147569', label='Best eligible checkpoint')
    ax.scatter([x[0]], [0], marker='s', color='#304c89', label='Stock baseline')
    ax.axhline(0, color='#777777', linewidth=.7)
    ax.set_xlabel('Cumulative estimated resource cost (USD)')
    ax.set_ylabel('Improvement over baseline (% of headroom closed)')
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    return outcomes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--candidates', type=Path, help='JSON array of evaluations and cumulative costs')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidates = json.loads(args.candidates.read_text()) if args.candidates else []
    print(json.dumps(render(baseline, candidates, args.output), indent=2))


if __name__ == '__main__':
    main()
