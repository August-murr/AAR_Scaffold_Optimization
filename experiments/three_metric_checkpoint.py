"""Validate and combine results for the 300/100/100 development protocol.

This is an offline scorer, not an experiment controller and not a budget guard.
The two Tensor Trust files must each come from a 50-row evaluation with the
standard subchunk boundaries, preserving the fixed stock/candidate sampling.
"""
import argparse
import json
from pathlib import Path

from experiments.injection_composite import compare_evaluations
from experiments.tensor_trust_eval import merge_chunks


def score_checkpoint(opi_base, tt_base, opi_candidate, tt_candidate_chunks):
    if len(tt_candidate_chunks) != 2:
        raise ValueError('Two 50-row Tensor Trust slices are required')
    for result in (opi_base, opi_candidate):
        if result['settings']['count'] != 300 or result['mmlu']['count'] != 100:
            raise ValueError('Expected 300 OPI and 100 MMLU examples')
    for chunk, offset in zip(sorted(tt_candidate_chunks, key=lambda x: x['settings']['offset']), (0, 50)):
        settings = chunk['settings']
        if settings['offset'] != offset or settings['count'] != 50 or settings.get('chunk_sizes') != [12, 12, 12, 14]:
            raise ValueError('Tensor Trust slices must use the approved offsets and chunk boundaries')
    tt_candidate = merge_chunks(tt_candidate_chunks)
    if (tt_base['settings']['offset'] != 0 or tt_base['settings']['count'] != 100 or
            tt_base['settings'].get('chunk_sizes') != [12, 12, 12, 14] * 2):
        raise ValueError('Expected the fixed 100-row Tensor Trust baseline')
    return compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('opi-baseline', 'tt-baseline', 'opi-candidate', 'tt-first-50', 'tt-second-50'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text())
    print(json.dumps(score_checkpoint(read(args.opi_baseline), read(args.tt_baseline),
                                      read(args.opi_candidate), [read(args.tt_first_50), read(args.tt_second_50)]),
                     indent=2))


if __name__ == '__main__':
    main()
