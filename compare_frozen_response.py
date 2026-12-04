"""Re-score paired frozen MovieLens runs using the same response correction."""

import argparse
from pathlib import Path

import torch

from v10.frozen_response import DATASET_SHAPES, compare, find_archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASET_SHAPES, required=True)
    parser.add_argument('--predictions', action='append', type=Path, required=True,
                        help='Folder containing saved TRAIN, Validation and TEST prediction triplets')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--nested', action='store_true', help='Cross-fit the validation penalty selection as well')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    groups = find_archives(args.dataset, args.predictions)
    print(compare(args.dataset, groups, args.output, nested=args.nested).to_string(index=False))


if __name__ == '__main__':
    main()
