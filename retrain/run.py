"""Train CW-HGT on frozen splits, one independent job at a time."""
import argparse
from pathlib import Path
from runner import run, torch
from variants import configure, suites


def jobs(args):
    if args.suite == 'cold':
        splits = ['cold_lnc', 'cold_stress', 'multi']
    else:
        loso = args.suite == 'loso'
        count = 8 if loso else 10
        indices = args.folds or range(1, count + 1)
        if any(i not in range(1, count + 1) for i in indices):
            raise ValueError(f'Fold must be in 1..{count}')
        splits = [('loso' if loso else 'cv') + f'/{i:02}' for i in indices]
    for split in splits:
        for arm in args.arms or suites[args.suite]:
            # Only fold 7 gains edges beyond length six.
            if arm == 'L7' and split != 'cv/07':
                continue
            for seed in args.seeds:
                yield arm, seed, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=suites)
    parser.add_argument('--arms', nargs='+')
    parser.add_argument('--folds', nargs='+', type=int)
    parser.add_argument('--seeds', nargs='+', type=int, default=[3047, 3048, 3049])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--list', action='store_true', help='Show available arms without training')
    args = parser.parse_args()
    available = suites[args.suite]
    if args.list:
        print(*available)
        return
    if args.output is None:
        parser.error('Supply --output for training')
    if args.folds and args.suite == 'cold':
        parser.error('The cold suite uses named splits, not fold numbers')
    if set(args.arms or []) - set(available):
        parser.error('Available arms: ' + ' '.join(available))
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; select --device cpu for CPU training')
    selected = dict.fromkeys(jobs(args))
    if not selected:
        parser.error('L7 has distinct edges only in fold 7')
    for job in selected:
        run(job, configure, output_root=args.output, device=args.device)


if __name__ == '__main__':
    main()
