# Meon NVLink forwarding experiments

Run from this directory on one Linux node. Use Python 3.9+, CUDA-enabled PyTorch
with Gloo, Ninja, a C++17 compiler, and the CUDA 12.9 or 13.x toolkit matching
PyTorch. Set `CUDA_HOME` if needed. All workers should see the same ordered
list of GPUs. Local rank selects the CUDA device. Use NVLink-connected GPUs
with peer access. The code checks P2P availability, which alone does not
identify the physical link.

PyTorch builds and caches [the shared CUDA helper](nvlink/copies.cpp) on first
use. No Meon checkout, NIC or model weights are required. Run once with
`--check` before profiling to build the extension and verify the final receive
buffers, including unused tails. For example,

```bash
torchrun --standalone --nproc_per_node=2 experiment_ab/run.py --iterations=2 --check
torchrun --standalone --nproc_per_node=8 experiment_cd/run.py --iterations=2 --check
```

Both drivers accept `--warmup` (default 5) and `--iterations` (default 50).
The NVTX ranges `warmup` and `measure` cover just the replay loops. Python
prepares descriptors once. Gloo exchanges CUDA IPC handles and coordinates
phase boundaries outside these loops. All payload copies use the CUDA runtime
`cudaMemcpyBatchAsync` with `cudaMemcpySrcAccessOrderStream`. The profiled GPU
copy records are left to CUDA and Nsight Systems.

## A and B · Two GPUs

[experiment_ab/run.py](experiment_ab/run.py) sends from GPU 0 to GPU 1.
Each iteration submits exactly one batch and immediately synchronizes the
sender's nonblocking stream. GPU 1 holds its buffers open throughout.

```bash
# A. One contiguous segment. Change the size and report name for each run.
nsys profile --trace=cuda,nvtx -o a_2MiB \
  torchrun --standalone --nproc_per_node=2 experiment_ab/run.py --copy_size=2MiB

# B. Four separate inputs, one packed output.
nsys profile --trace=cuda,nvtx -o b_2MiB_4in_1out \
  torchrun --standalone --nproc_per_node=2 experiment_ab/run.py \
  --copy_size=2MiB --num_separate_input_buffers=4 --num_separate_output_buffers=1
```

`--copy_size` is the total per iteration in bytes (default 2097152). Integer
KiB, MiB and GiB suffixes are accepted. Both buffer counts default to 1.

| Input count | Output count | Segments in one call |
| --- | --- | --- |
| 1 | 1 | One contiguous copy |
| N | 1 | Separate sources into consecutive output slices |
| 1 | N | Consecutive input slices into separate destinations |
| N | N | Input i to output i |

The total must divide evenly into N segments. When both sides are split, the
counts must match. Each separate buffer has its own `cudaMalloc` with an unused
256-byte tail to prevent adjacent payload addresses. The tail is never copied.

## C and D · Eight GPUs

[experiment_cd/run.py](experiment_cd/run.py) allocates one source and seven
receive buffers per GPU, each with room for `--num_of_input_tokens` rows
(8192) of `--token_dimension` BF16 elements (7168). `--batch_size` counts
input tokens (1024), including a possible shorter final batch. Data is copied
as opaque bits. Each token independently selects each peer with probability
`--p` (0.5). The mask is generated once per sender from `--seed` (1234)
plus rank and reused across iterations.

```bash
# Shared baseline for C and D. All three switches default to on.
nsys profile --trace=cuda,nvtx -o cd_baseline \
  torchrun --standalone --nproc_per_node=8 experiment_cd/run.py \
  --num_of_input_tokens=8192 --token_dimension=7168 --batch_size=1024 --p=0.5 \
  --reorder --batch-barrier --cyclic-order

# C. Keep coordination and disable mask reordering.
nsys profile --trace=cuda,nvtx -o c_unsorted \
  torchrun --standalone --nproc_per_node=8 experiment_cd/run.py --no-reorder

# D. Keep reordering and disable both coordination mechanisms.
nsys profile --trace=cuda,nvtx -o d_uncoordinated \
  torchrun --standalone --nproc_per_node=8 experiment_cd/run.py \
  --no-batch-barrier --no-cyclic-order
```

- `--reorder` sorts masks stably in descending Meon x4 order before batching.
  Peer d at source s uses bit `(s - d) % 8`. Only the masks move. The input
  stays in physical row order, as if already staged. A row selecting no peers
  still occupies its input slot.
- `--batch-barrier` makes every sender enter a shared-memory CPU barrier
  before each batch, even when it has nothing to send. With it off, senders
  progress independently through all iterations of each phase.
- `--cyclic-order` visits peers from rank + 1 through rank + 7 modulo 8.
  With it off, every sender visits ascending GPU IDs and skips itself.
  Either coordination switch can be changed independently.

As in Meon's prepared forwarder, each peer gets one segment per consecutive
run of selected source rows. Its receive cursor advances across batches and
resets each iteration. The sender submits one call per nonempty peer on a
single nonblocking stream, then synchronizes once for the entire batch.
These experiments omit the H800 profile's optional padding transfers, RDMA,
and compute to isolate the routed NVLink traffic.

### Plot the forwarding mask

[plot_forwarding_mask.py](experiment_cd/plot_forwarding_mask.py) runs with
Python 3.9+ on a CPU, using only the standard library. It draws the original
and reordered masks side by side. Each column represents a destination GPU,
starting at the next GPU and wrapping around. To reproduce a C/D run, match
the token count, sender rank, probability and seed. The plot uses the
benchmark's mask generator and sorts the entire mask before batching.

#### Heatmap for the full experiment

```bash
python3 experiment_cd/plot_forwarding_mask.py --mode=heatmap \
  --num_of_input_tokens=8192 --rank=0 --p=0.4 --seed=1234 \
  --bin-size=64 --output=forwarding_mask_heatmap_8192.svg
```

Both panels use the same 0–100% color scale. Each cell shows the fraction
of tokens forwarded to that GPU within a group of consecutive positions.
For example, 16 selected tokens out of 64 give 25%. The vertical axis shows
token offsets in each panel's own order. A shorter final group uses its
actual token count. Use an `.html` output and hover over a cell to see the
position range, count and percentage.

Heatmap mode defaults to 8,192 tokens. It picks a group size of
`ceil(num_of_input_tokens / 128)`, giving 128 rows of 64 tokens for this run.
Use a smaller `--bin-size` for finer detail or a larger one for more smoothing.
This setting affects only the plot, independently of the benchmark's
`--batch_size`.

#### Circles for individual tokens

The default `--mode=circles` draws one row per token. A filled circle means
forward (1) and a hollow circle means skip (0). **From row** gives the
original index of each mask. The input token data stays in place.

```bash
# Small static figure
python3 experiment_cd/plot_forwarding_mask.py --num_of_input_tokens=32 \
  --rank=0 --p=0.4 --seed=1234 --output=forwarding_mask_32.svg

# Full experiment with a fixed header. Click any row to find its match.
python3 experiment_cd/plot_forwarding_mask.py --num_of_input_tokens=8192 \
  --rank=0 --p=0.4 --seed=1234 --output=forwarding_mask_8192.html
```

With no arguments the script writes
`forwarding_mask.svg` for 32 tokens on GPU 0 with `p=0.5` and seed 1234.

Run the CPU-only planning tests with `python -m unittest discover -v`.
