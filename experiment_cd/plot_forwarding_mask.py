"""Draw the C/D forwarding mask before and after Meon's stable x4 sort."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_cd.run import GPUS, forwarding_masks, peer_bit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("circles", "heatmap"), default="circles",
                        help="draw individual bits or forwarding density (default circles)")
    parser.add_argument("--num_of_input_tokens", type=int,
                        help="tokens per panel (default 32 for circles, 8192 for heatmap)")
    parser.add_argument("--bin-size", "--bin_size", type=int,
                        help="consecutive tokens per heatmap row (default rounds up tokens / 128)")
    parser.add_argument("--rank", type=int, choices=range(GPUS), default=0, help="sending GPU (default 0)")
    parser.add_argument("--p", type=float, default=0.5, help="forwarding probability (default 0.5)")
    parser.add_argument("--seed", type=int, default=1234, help="same seed as experiment_cd/run.py")
    parser.add_argument("--output", type=Path, help="write a .svg or standalone .html file")
    parser.set_defaults(reorder=False)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = Path("forwarding_mask_heatmap.svg" if args.mode == "heatmap" else "forwarding_mask.svg")
    if args.num_of_input_tokens is None:
        args.num_of_input_tokens = 8192 if args.mode == "heatmap" else 32
    if args.num_of_input_tokens < 1:
        parser.error("--num_of_input_tokens must be positive")
    if args.bin_size is None:
        args.bin_size = (args.num_of_input_tokens + 127) // 128
    elif args.bin_size < 1:
        parser.error("--bin-size must be positive")
    elif args.mode != "heatmap":
        parser.error("--bin-size requires --mode=heatmap")
    if not 0 <= args.p <= 1:
        parser.error("--p must be between 0 and 1")
    if args.output.suffix.lower() not in (".svg", ".html"):
        parser.error("--output must end in .svg or .html")
    return args


def mask_rows(args):
    peers = [(args.rank + i) % GPUS for i in range(1, GPUS)]
    masks = forwarding_masks(args, args.rank)
    # Sort indices so equal masks retain their original row IDs for the plot.
    order = sorted(range(len(masks)), key=masks.__getitem__, reverse=True)
    return peers, masks, order


def density_bins(masks, peers, rank, bin_size):
    """Yield half-open position ranges and per-peer hit counts in display order."""
    bits = [peer_bit(rank, peer) for peer in peers]
    for start in range(0, len(masks), bin_size):
        group = masks[start:start + bin_size]
        counts = [sum(bool(mask & bit) for mask in group) for bit in bits]
        yield start, start + len(group), counts


WIDTH, HEADER, PITCH = 920, 170, 24
PANELS = (36, 488)
INK, MUTED, TEAL = "#152f42", "#516578", "#007f83"
PALETTE = ("#edf4f7", "#a4ded9", "#39aba8", "#096885", "#102c50")


def density_color(fraction):
    # Interpolate in sRGB using the same evenly spaced stops as the legend.
    pos = fraction * (len(PALETTE) - 1)
    i = min(int(pos), len(PALETTE) - 2)
    left, right = (bytes.fromhex(color[1:]) for color in PALETTE[i:i + 2])
    return "#" + bytes(round(a + (b - a) * (pos - i)) for a, b in zip(left, right)).hex()


def text(x, y, value, size=14, *, bold=False, color=INK, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
            f'text-anchor="{anchor}" fill="{color}">{value}</text>')


def dot(x, y, selected):
    paint = f'fill="{TEAL}"' if selected else 'fill="white" stroke="#b1c1ce" stroke-width="1.4"'
    return f'<circle cx="{x}" cy="{y}" r="7" {paint}/>'


def density_legend():
    yield text(598, 30, "Share of tokens forwarded", 15, bold=True)
    yield '<defs><linearGradient id="density">'
    for i, color in enumerate(PALETTE):
        yield f'<stop offset="{i / (len(PALETTE) - 1):.0%}" stop-color="{color}"/>'
    yield '</linearGradient></defs>'
    yield '<rect x="598" y="40" width="264" height="14" fill="url(#density)"/>'
    for i in range(5):
        yield text(598 + i * 66, 73, f"{i * 25}%", 13, color=MUTED, anchor="middle")


def header(args, peers):
    heatmap = args.mode == "heatmap"
    yield text(36, 44, "Forwarding density" if heatmap else "Forwarding mask", 30, bold=True)
    unit = "token" if args.num_of_input_tokens == 1 else "tokens"
    details = [f"Source GPU {args.rank}", f"{args.num_of_input_tokens:,} {unit}"]
    if heatmap:
        details.append(f"{min(args.bin_size, args.num_of_input_tokens):,} per row")
        yield from density_legend()
    else:
        yield dot(659, 40, True)
        yield text(675, 45, "1  Forward", 15)
        yield dot(801, 40, False)
        yield text(817, 45, "0  Skip", 15)
        if args.output.suffix.lower() == ".html":
            yield text(652, 72, "Click a row to find its match.", 15, color=MUTED)
    details.extend([f"p = {args.p:g}", f"Seed {args.seed}"])
    caption = "  ·  ".join(details)
    yield text(36, 72, caption, min(16, 1000 / len(caption)), color=MUTED)
    labels = ("Offset", "Offset") if heatmap else ("Row", "From row")
    for x, title, label in zip(PANELS, ("Before reordering", "After reordering"), labels):
        yield text(x, 118, title, 21, bold=True)
        yield text(x + 29, 152, label, 13, bold=True, color=MUTED, anchor="middle")
        for j, peer in enumerate(peers):
            yield text(x + 86 + 48 * j, 152, f"GPU {peer}", 13, bold=True, color=MUTED, anchor="middle")
        if not heatmap:
            yield f'<path d="M{x} 164h396" stroke="#91a9b9" stroke-width="1.5"/>'


def heatmap_panel(x, side, masks, peers, args, height):
    n = len(masks)
    yield f'<g id="{side}" transform="translate({x} {HEADER})">'
    # Offsets label boundaries in this panel's order. The bottom is exclusive.
    step = ((n - 1) // (8 * args.bin_size) + 1) * args.bin_size
    for offset in [*range(0, n, step), n]:
        y = height * offset / n
        if offset != n and height - y < 20:
            continue  # Leave space for the final label when the last group is short.
        yield text(46, y + 5, f"{offset:,}", 14, color=MUTED, anchor="end")
        yield f'<path d="M51 {y}h8" stroke="#91a9b9"/>'
    for start, stop, counts in density_bins(masks, peers, args.rank, args.bin_size):
        size = stop - start
        y = height * start / n
        for j, (peer, count) in enumerate(zip(peers, counts)):
            density = count / size
            yield (f'<rect x="{63 + 48 * j}" y="{y:.4f}" width="46" height="{height * size / n:.4f}" '
                   f'fill="{density_color(density)}" shape-rendering="crispEdges">'
                   f'<title>GPU {peer} · Positions {start}–{stop - 1} · {count}/{size} ({density:.1%})</title>'
                   '</rect>')
    yield '</g>'


def rows(peers, masks, order, rank):
    # Reuse the same seven circles wherever the same mask occurs. There are
    # at most 128 distinct masks, even for a full 8192-token experiment.
    yield "<defs>"
    for mask in sorted(set(masks)):
        dots = "".join(dot(86 + 48 * j, 0, mask & peer_bit(rank, peer)) for j, peer in enumerate(peers))
        yield f'<g id="mask-{mask}">{dots}</g>'
    yield "</defs>"
    for pos, original in enumerate(order):
        y = pos * PITCH + PITCH // 2
        if pos and pos % 8 == 0:
            yield f'<path d="M36 {pos * PITCH}h396 M488 {pos * PITCH}h396" stroke="#dce5eb"/>'
        for x, side, token in zip(PANELS, ("before", "after"), (pos, original)):
            yield f'<g id="{side}-{token}" transform="translate({x} {y})">'
            yield f'<title>Position {pos} · Original row {token}</title>'
            yield '<rect y="-11" width="396" height="22" rx="4" fill="white"/>'
            yield text(29, 5, token, color=MUTED, anchor="middle")
            yield f'<use xlink:href="#mask-{masks[token]}"/></g>'


def svg(height, contents):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
            'font-family="Arial, sans-serif">\n'
            f'<rect width="{WIDTH}" height="{height}" fill="white"/>\n'
            + contents + '\n</svg>\n')


def render(args):
    peers, masks, order = mask_rows(args)
    headings = "\n".join(header(args, peers))
    if args.mode == "heatmap":
        bins = len(range(0, len(masks), args.bin_size))
        height = min(512, 32 * bins)
        sorted_masks = [masks[i] for i in order]
        before = heatmap_panel(PANELS[0], "before", masks, peers, args, height)
        after = heatmap_panel(PANELS[1], "after", sorted_masks, peers, args, height)
        chart = svg(HEADER + height + 32, "\n".join([headings, *before, *after]))
        if args.output.suffix.lower() == ".svg":
            return chart
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Forwarding density · GPU {args.rank}</title>
<style>
body {{ margin: 0 auto; max-width: {WIDTH}px; }}
svg {{ display: block; width: 100%; height: auto; max-height: 100vh; }}
g rect:hover {{ stroke: #ed8a21; stroke-width: 2; }}
</style></head><body>{chart}</body></html>
"""

    grid = "\n".join(rows(peers, masks, order, args.rank))
    height = len(masks) * PITCH + 24
    if args.output.suffix.lower() == ".svg":
        return svg(HEADER + height, headings + f'\n<g transform="translate(0 {HEADER})">\n{grid}\n</g>')

    # Separate the headings so they stay in view when scrolling large masks.
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Forwarding mask · GPU {args.rank}</title>
<style>
body {{ margin: 0 auto; max-width: {WIDTH}px; min-width: 650px; background: #f3f6f8; }}
svg {{ display: block; width: 100%; height: auto; }}
header {{ position: sticky; top: 0; z-index: 1; }}
main g[id] {{ cursor: pointer; }}
g:target rect, main g:hover > rect {{ fill: #d8f2f0; }}
</style></head><body>
<header>{svg(HEADER, headings)}</header>
<main>{svg(height, grid)}</main>
<script>
document.querySelector("main").onclick = event => {{
    const row = event.target.closest("g[id]");
    if (!row) return;
    const [side, token] = row.id.split("-");
    const other = (side === "before" ? "after-" : "before-") + token;
    location.hash = other;
    document.getElementById(other).scrollIntoView({{block: "center"}});
}};
</script></body></html>
"""


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(args), encoding="utf-8")
    step = args.bin_size if args.mode == "heatmap" else 1
    row_count = len(range(0, args.num_of_input_tokens, step))
    print(f"Wrote {args.output} ({row_count} × {GPUS - 1} per panel)")


if __name__ == "__main__":
    main()
