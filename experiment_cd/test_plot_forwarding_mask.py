import contextlib
import io
import unittest
import xml.etree.ElementTree as ET

from experiment_cd.plot_forwarding_mask import density_bins, mask_rows, parse_args, render
from experiment_cd.run import forwarding_masks


class MaskPlotTest(unittest.TestCase):
    def test_wrapped_peers_and_benchmark_order(self):
        args = parse_args(["--rank=6", "--num_of_input_tokens=9", "--p=0.5", "--seed=1234"])
        peers, masks, order = mask_rows(args)
        self.assertEqual(peers, [7, 0, 1, 2, 3, 4, 5])
        self.assertEqual(masks, [166, 0, 244, 204, 104, 36, 100, 12, 188])
        self.assertEqual(order, [2, 3, 8, 0, 4, 6, 5, 7, 1])
        args.reorder = True
        self.assertEqual([masks[i] for i in order], forwarding_masks(args, args.rank))

    def test_equal_masks_preserve_all_token_ids(self):
        for probability, mask in [(0, 0), (1, 254)]:
            with self.subTest(p=probability):
                args = parse_args(["--num_of_input_tokens=5", f"--p={probability}"])
                _, masks, order = mask_rows(args)
                self.assertEqual(masks, [mask] * 5)
                self.assertEqual(order, list(range(5)))

    def test_rendered_masks_in_both_panels(self):
        args = parse_args(["--rank=6", "--num_of_input_tokens=9"])
        svg = ET.fromstring(render(args))
        groups = {g.get("id"): g for g in svg.iterfind(".//{*}g") if g.get("id")}
        for side in ("before", "after"):
            rows = [key for key in groups if key.startswith(side + "-")]
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[0], "before-0" if side == "before" else "after-2")
            for token, expected in [(0, "1010011"), (1, "0000000"), (2, "1111010")]:
                row = groups[f"{side}-{token}"]
                ref = row.find("{*}use").get("{http://www.w3.org/1999/xlink}href")
                dots = groups[ref[1:]].findall("{*}circle")
                bits = "".join("0" if dot.get("fill") == "white" else "1" for dot in dots)
                self.assertEqual(bits, expected)

    def test_heatmap_defaults_for_full_experiment(self):
        self.assertEqual(parse_args([]).mode, "circles")
        args = parse_args(["--mode=heatmap", "--num_of_input_tokens=8192"])
        self.assertEqual(args.bin_size, 64)
        peers, masks, _ = mask_rows(args)
        bins = list(density_bins(masks, peers, args.rank, args.bin_size))
        self.assertEqual(len(bins), 128)
        self.assertEqual(bins[-1][:2], (8128, 8192))

    def test_heatmap_sorts_before_binning_and_normalizes_partial_bin(self):
        args = parse_args(["--mode=heatmap", "--rank=6", "--num_of_input_tokens=3", "--bin-size=2"])
        peers, masks, _ = mask_rows(args)
        self.assertEqual(list(density_bins(masks, peers, args.rank, args.bin_size)), [
            (0, 2, [1, 0, 1, 0, 0, 1, 1]),
            (2, 3, [1, 1, 1, 1, 0, 1, 0]),
        ])
        svg = ET.fromstring(render(args))

        def colors(side):
            panel = svg.find(f".//{{*}}g[@id='{side}']")
            return [cell.get("fill") for cell in panel.findall(".//{*}rect")]

        before, after = colors("before"), colors("after")
        # One out of one in the last bin must match two out of two after sorting.
        empty, half, full = before[1], before[0], before[7]
        self.assertEqual(len({empty, half, full}), 3)
        self.assertEqual(before[7:], [full, full, full, full, empty, full, empty])
        self.assertEqual(after, [full, half, full, half, empty, full, half] + [empty] * 7)

    def test_invalid_arguments(self):
        for flag in ("--rank=-1", "--rank=8", "--num_of_input_tokens=0",
                     "--p=-0.1", "--p=1.1", "--p=nan", "--output=mask.txt",
                     "--mode=unknown", "--bin-size=0", "--bin-size=-1"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args([flag])


if __name__ == "__main__":
    unittest.main()
