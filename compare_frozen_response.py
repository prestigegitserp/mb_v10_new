"""Re-score paired frozen MovieLens runs using the same response correction."""

import argparse
from pathlib import Path

import torch

from v10.frozen_response import DATASET_SHAPES, compare, find_archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASET_SHAPES, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--predictions', action='append', type=Path,
                        help='Folder of archived forecasts for a retrospective comparison')
    source.add_argument('--study', type=Path, help='Dataset folder of a locked --paired-response study')
    parser.add_argument('--output', type=Path, help='Report folder for --predictions')
    parser.add_argument('--protocol', choices=['common', 'aemc-paper', 'autorec-paper', 'aemc-mcar', 'aemc-mnar'])
    parser.add_argument('--phase', choices=['primary', 'refit', 'all'], default='primary')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--nested', action='store_true', help='Cross-fit the validation penalty selection as well')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    if args.study:
        if not args.protocol or args.output:
            parser.error('--study requires --protocol and writes to the dataset folder')
        from v10.paired_response import report_study
        for result in report_study(args.study, args.dataset, args.protocol, phase=args.phase, plots=not args.no_plots):
            print(result)
        return
    if not args.output:
        parser.error('--predictions requires --output')
    groups = find_archives(args.dataset, args.predictions)
    print(compare(args.dataset, groups, args.output, nested=args.nested).to_string(index=False))


if __name__ == '__main__':
    main()
