"""Copy plans and single-node torchrun setup shared by the experiments."""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import random
import tempfile
from typing import NamedTuple


class Segment(NamedTuple):
    """Buffer numbers are local to the sender/receiver pair. Units are bytes."""

    src_buffer: int
    src_offset: int
    dst_buffer: int
    dst_offset: int
    size: int


@dataclass
class Plan:
    inputs: list[int]                       # local allocation sizes
    receives: dict[int, list[int]]          # sender -> local allocation sizes
    batches: list[dict[int, list[Segment]]]  # peers in submission order


def _positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("expected a positive number of iterations")
    return int(value)


def _nonnegative(value):
    if int(value) < 0:
        raise argparse.ArgumentTypeError("warmup must be nonnegative")
    return int(value)


def add_run_arguments(parser):
    parser.add_argument("--warmup", type=_nonnegative, default=5, help="warmup iterations (default 5)")
    parser.add_argument("--iterations", type=_positive, default=50, help="measured iterations (default 50)")
    parser.add_argument("--check", action="store_true", help="check final receive buffers after measurement")


def _payload(rank, index, size):
    # Treat BF16 as opaque bits. The receiver can reproduce the exact input
    # without exchanging data or launching a GPU initialization kernel.
    rng = random.Random((index << 8) | rank)
    # Some Python versions require the bit count in randbytes to fit an int.
    chunk = 8 * 1024**2
    return b"".join(rng.randbytes(min(chunk, size - start)) for start in range(0, size, chunk))


def _check(proxy, rank, args, make_plan, receives):
    for sender, sizes in receives.items():
        plan = make_plan(args, sender)
        sources = [memoryview(_payload(sender, i, size)) for i, size in enumerate(plan.inputs)]
        expected = [bytearray(size) for size in sizes]
        for batch in plan.batches:
            for src, a, dst, b, size in batch.get(rank, ()):
                expected[dst][b:b + size] = sources[src][a:a + size]
        for i, data in enumerate(expected):
            if proxy.read(sender, i) != data:
                raise RuntimeError(f"data mismatch from rank {sender} in receive buffer {i}")


def _collective(fn):
    """Finish a setup or run phase on every rank before any can proceed."""
    import torch.distributed as dist

    try:
        result = (None, fn())
    except Exception as exc:
        result = (f"{type(exc).__name__}: {exc}", None)
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, result)
    for rank, (error, _) in enumerate(results):
        if error:
            raise RuntimeError(f"rank {rank}: {error}")
    return [value for _, value in results]


@contextmanager
def _barrier_storage(rank, size):
    """Map one zeroed arrival slot per local process when coordination is on."""
    if not size:
        yield None
        return

    import torch.distributed as dist

    # A file mapping avoids independent shared_memory resource trackers in
    # torchrun workers. Rank 0 holds the file until all workers finish.
    with ExitStack() as stack:
        names = [None]
        if rank == 0:
            directory = "/dev/shm" if Path("/dev/shm").is_dir() else None
            backing = stack.enter_context(tempfile.NamedTemporaryFile(dir=directory))
            backing.truncate(size)
            names[0] = backing.name
        dist.broadcast_object_list(names, src=0)
        if rank != 0:
            backing = stack.enter_context(open(names[0], "r+b"))
        with mmap.mmap(backing.fileno(), size) as shared:
            yield shared


def _execute(module, rank, world_size, args, make_plan, shared):
    plan = make_plan(args, rank)
    proxy = module.Proxy(rank, world_size)

    def allocate():
        proxy.allocate(plan.inputs, plan.receives)
        for i, size in enumerate(plan.inputs):
            proxy.write(i, _payload(rank, i, size))
        return proxy.export_handles()

    exports = _collective(allocate)
    handles = {peer: table[rank] for peer, table in enumerate(exports) if rank in table}
    # Keep dict insertion order even when converting to C++ containers.
    batches = [list(batch.items()) for batch in plan.batches]
    try:
        _collective(lambda: proxy.prepare(handles, batches))
        if args.warmup:
            _collective(lambda: proxy.replay("warmup", args.warmup, shared))
        _collective(lambda: proxy.replay("measure", args.iterations, shared))
    finally:
        # No owner may free an exported allocation while a peer still maps it.
        _collective(proxy.close_imports)
    if args.check:
        _collective(lambda: _check(proxy, rank, args, make_plan, plan.receives))


def run(world_size, args, make_plan, *, batch_barrier=False):
    rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if (int(os.environ.get("WORLD_SIZE", 0)) != world_size
            or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != world_size
            or rank != int(os.environ.get("RANK", "-1")) or not 0 <= rank < world_size):
        raise SystemExit(f"launch with torchrun --standalone --nproc_per_node={world_size} on one node")

    import torch.distributed as dist
    from torch.utils.cpp_extension import load

    module = load(name="meon_experiment_copies", sources=[str(Path(__file__).with_name("copies.cpp"))],
                  extra_cflags=["-O3", "-std=c++17"], with_cuda=True)
    dist.init_process_group("gloo")
    try:
        if rank == 0:
            print(f"{world_size} GPUs, {vars(args)}", flush=True)
        size = world_size * module.slot_bytes if batch_barrier else 0
        with _barrier_storage(rank, size) as shared:
            _execute(module, rank, world_size, args, make_plan, shared)
        if rank == 0:
            print("Completed" + (" and verified final buffers" if args.check else ""), flush=True)
    finally:
        dist.destroy_process_group()
