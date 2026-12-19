"""Experiments A/B. Send one contiguous or segmented copy batch from GPU 0 to GPU 1."""

import argparse
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nvlink import Plan, Segment, add_run_arguments, run


def byte_count(value):
    match = re.fullmatch(r"([0-9]+)(B|KiB|MiB|GiB)?", value, re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError("expected bytes or an integer with KiB, MiB or GiB")
    unit = (match[2] or "B").lower()
    return int(match[1]) * {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3}[unit]


def segment_size(args):
    inputs = args.num_separate_input_buffers
    outputs = args.num_separate_output_buffers
    if min(args.copy_size, inputs, outputs) <= 0:
        raise ValueError("copy size and buffer counts must be positive")
    if inputs > 1 and outputs > 1 and inputs != outputs:
        raise ValueError("buffer counts must match when both sides are split")
    size, remainder = divmod(args.copy_size, max(inputs, outputs))
    if remainder:
        raise ValueError("copy size in bytes must be divisible by the number of segments")
    return size


def make_plan(args, rank):
    size = segment_size(args)
    inputs = args.num_separate_input_buffers
    outputs = args.num_separate_output_buffers
    if rank == 1:
        return Plan(inputs=[], receives={0: [args.copy_size // outputs] * outputs}, batches=[])

    def address(count, i):
        # Each address is a buffer index and a byte offset within that buffer.
        return (0, i * size) if count == 1 else (i, 0)

    segments = [
        Segment(*address(inputs, i), *address(outputs, i), size)
        for i in range(max(inputs, outputs))
    ]
    return Plan(inputs=[args.copy_size // inputs] * inputs, receives={}, batches=[{1: segments}])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--copy_size", type=byte_count, default=2 * 1024**2,
                        help="total bytes per iteration, e.g. 2097152, 2048KiB or 2MiB (default)")
    parser.add_argument("--num_separate_input_buffers", type=int, default=1,
                        help="source buffer count (default 1)")
    parser.add_argument("--num_separate_output_buffers", type=int, default=1,
                        help="destination buffer count (default 1). If both counts exceed 1 they must match")
    add_run_arguments(parser)
    args = parser.parse_args()
    try:
        segment_size(args)
    except ValueError as error:
        parser.error(str(error))
    run(2, args, make_plan)


if __name__ == "__main__":
    main()
