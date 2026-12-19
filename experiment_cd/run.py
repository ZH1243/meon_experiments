"""Experiments C/D. Replay Meon's NVLink forwarding on eight local GPUs."""

import argparse
from pathlib import Path
import random
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nvlink import Plan, Segment, add_run_arguments, run


GPUS = 8


def peer_bit(rank, peer):
    # Meon's x4 places rank+1 in the high bit and reserves bit 0 for self.
    return 1 << ((rank - peer) % GPUS)


def forwarding_masks(args, rank):
    # Mask to 64 bits so negative seeds cannot alias their positive neighbors.
    rng = random.Random((args.seed + rank) % (1 << 64))
    # Draw in fixed GPU order so changing submission order preserves the workload.
    bits = [peer_bit(rank, peer) for peer in range(GPUS) if peer != rank]
    masks = [sum(bit for bit in bits if rng.random() < args.p)
             for _ in range(args.num_of_input_tokens)]
    if args.reorder:
        # Stable descending x4 order across the whole staging buffer. A row
        # with no peer destinations still occupies a local staging slot.
        masks.sort(reverse=True)
    return masks


def make_plan(args, rank):
    masks = forwarding_masks(args, rank)
    row_bytes = 2 * args.token_dimension  # BF16
    capacity = args.num_of_input_tokens * row_bytes
    if args.cyclic_order:
        peers = [(rank + i) % GPUS for i in range(1, GPUS)]
    else:
        peers = [peer for peer in range(GPUS) if peer != rank]

    # The source is already staged. Scan physical rows in x4 order and pack
    # each peer's selected rows into its own contiguous slice across batches.
    offsets = {peer: 0 for peer in peers}
    batches = []
    for start in range(0, len(masks), args.batch_size):
        end = min(start + args.batch_size, len(masks))
        batch = {}
        for peer in peers:
            bit = peer_bit(rank, peer)
            segments = []
            row = start
            while row < end:
                if not masks[row] & bit:
                    row += 1
                    continue
                first = row
                while row < end and masks[row] & bit:
                    row += 1
                size = (row - first) * row_bytes
                segments.append(Segment(0, first * row_bytes, 0, offsets[peer], size))
                offsets[peer] += size
            if segments:
                batch[peer] = segments
        batches.append(batch)  # All ranks participate even in empty rounds.
    return Plan(inputs=[capacity], receives={peer: [capacity] for peer in peers}, batches=batches)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--num_of_input_tokens", type=int, default=8192, help="rows per GPU (default 8192)")
    parser.add_argument("--token_dimension", type=int, default=7168, help="BF16 elements per row (default 7168)")
    parser.add_argument("--batch_size", type=int, default=1024, help="input tokens per batch (default 1024)")
    parser.add_argument("--p", type=float, default=0.5, help="probability per token and peer (default 0.5)")
    parser.add_argument("--seed", type=int, default=1234, help="mask seed plus sender rank (default seed 1234)")
    parser.add_argument("--reorder", action=argparse.BooleanOptionalAction, default=True,
                        help="sort masks in descending Meon x4 order before batching")
    parser.add_argument("--batch-barrier", action=argparse.BooleanOptionalAction, default=True,
                        help="synchronize all senders before each batch")
    parser.add_argument("--cyclic-order", action=argparse.BooleanOptionalAction, default=True,
                        help="start with the next GPU and wrap around (disabled uses ascending GPU IDs)")
    add_run_arguments(parser)
    args = parser.parse_args(argv)
    if min(args.num_of_input_tokens, args.token_dimension, args.batch_size) <= 0:
        parser.error("--num_of_input_tokens, --token_dimension and --batch_size must be positive")
    if not 0 <= args.p <= 1:
        parser.error("--p must be between 0 and 1")
    return args


def main():
    args = parse_args()
    run(GPUS, args, make_plan, batch_barrier=args.batch_barrier)


if __name__ == "__main__":
    main()
