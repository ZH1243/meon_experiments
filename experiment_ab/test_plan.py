import argparse
import unittest

from experiment_ab.run import byte_count, make_plan


def options(size, inputs, outputs):
    return argparse.Namespace(copy_size=size, num_separate_input_buffers=inputs,
                              num_separate_output_buffers=outputs)


class CopyPlanTest(unittest.TestCase):
    def test_contiguous(self):
        args = options(2048, 1, 1)
        self.assertEqual(make_plan(args, 0).batches, [{1: [(0, 0, 0, 0, 2048)]}])

    def test_segmented(self):
        piece = 512 * 1024
        total = 4 * piece
        contiguous = [(0, i * piece) for i in range(4)]
        separate = [(i, 0) for i in range(4)]
        for inputs, outputs in ((4, 1), (1, 4), (4, 4)):
            with self.subTest(inputs=inputs, outputs=outputs):
                args = options(total, inputs, outputs)
                sender = make_plan(args, 0)
                receiver = make_plan(args, 1)
                self.assertEqual(sender.inputs, [total // inputs] * inputs)
                self.assertEqual(sender.receives, {})
                self.assertEqual(receiver.inputs, [])
                self.assertEqual(receiver.receives, {0: [total // outputs] * outputs})
                self.assertEqual(receiver.batches, [])
                source = separate if inputs == 4 else contiguous
                target = separate if outputs == 4 else contiguous
                segments = [(*src, *dst, piece) for src, dst in zip(source, target)]
                self.assertEqual(sender.batches, [{1: segments}])

    def test_invalid_layouts(self):
        for layout in ((0, 1, 1), (8, -1, 1), (8, 1, 0), (8, 2, 4), (9, 2, 1), (9, 1, 2)):
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                make_plan(options(*layout), 0)

    def test_size_units(self):
        for text in ("2097152", "2048KiB", "2MiB"):
            self.assertEqual(byte_count(text), 2097152)
        with self.assertRaises(argparse.ArgumentTypeError):
            byte_count("2.5MiB")


if __name__ == "__main__":
    unittest.main()
