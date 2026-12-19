import contextlib
import io
import unittest

from experiment_cd.run import forwarding_masks, make_plan, parse_args, peer_bit
from nvlink import Segment


def options(*flags):
    return parse_args(["--num_of_input_tokens=9", "--token_dimension=4", "--batch_size=4",
                       "--seed=1234", *flags])


class ForwardingTest(unittest.TestCase):
    def test_meon_mask_order(self):
        peers = [7, 0, 1, 2, 3, 4, 5]
        self.assertEqual([peer_bit(6, peer) for peer in peers], [128, 64, 32, 16, 8, 4, 2])
        original = forwarding_masks(options("--no-reorder"), 6)
        self.assertEqual(original, [166, 0, 244, 204, 104, 36, 100, 12, 188])
        self.assertEqual(forwarding_masks(options(), 6), sorted(original, reverse=True))

    def test_runs_and_compaction(self):
        # Peer 7 selects rows 0, 2, 3 and 8. Row 1 has no destinations.
        plan = make_plan(options("--no-reorder"), 6)
        first, middle, last = plan.batches
        self.assertEqual(first[7], [Segment(0, 0, 0, 0, 8), Segment(0, 16, 0, 8, 16)])
        self.assertNotIn(7, middle)
        self.assertEqual(last[7], [Segment(0, 64, 0, 24, 8)])
        # Reordering puts all four rows at the front of the staging buffer.
        ordered = make_plan(options(), 6)
        self.assertEqual(ordered.batches[0][7], [Segment(0, 0, 0, 0, 32)])
        self.assertEqual(ordered.batches[-1], {})

    def test_order_and_barrier_preserve_copies(self):
        plan = make_plan(options(), 6)
        flat = make_plan(options("--no-cyclic-order", "--no-batch-barrier"), 6)
        self.assertEqual(plan.batches, flat.batches)
        self.assertEqual(list(plan.batches[0]), [7, 0, 1, 2, 3, 4, 5])
        self.assertEqual(list(flat.batches[0]), [0, 1, 2, 3, 4, 5, 7])

    def test_probability_extremes_and_partial_batch(self):
        self.assertEqual(make_plan(options("--p=0"), 3).batches, [{}, {}, {}])
        full = make_plan(options("--p=1"), 3)
        peers = [0, 1, 2, 4, 5, 6, 7]
        self.assertEqual(full.inputs, [72])
        self.assertEqual(full.receives, {peer: [72] for peer in peers})
        for i, batch in enumerate(full.batches):
            segment = Segment(0, i * 32, 0, i * 32, 8 if i == 2 else 32)
            self.assertEqual(batch, {peer: [segment] for peer in peers})

    def test_invalid_arguments(self):
        for flag in ("--num_of_input_tokens=0", "--token_dimension=-2", "--batch_size=0",
                     "--p=-0.1", "--p=1.1", "--p=nan"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    options(flag)


if __name__ == "__main__":
    unittest.main()
