"""python local-gpu/tests/test_gpu_config.py   (no GPU needed)"""
import sys, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_config as gc

RTX3050 = "8.6, 6144, 4800, NVIDIA GeForce RTX 3050 6GB Laptop GPU"
RTX5060 = "12.0, 8151, 7899, NVIDIA GeForce RTX 5060 Laptop GPU"


class GpuConfigTest(unittest.TestCase):
    def test_6_gb_card_keeps_what_was_tested(self):
        s = gc.read(RTX3050)
        self.assertEqual((s["shape_limit_gb"], s["torch_wsl"], s["cuda_wsl"], s["kaolin"], s["spconv"], s["cuda_win"]),
                         (5.0, "2.5.1", "cu121", "0.17.0", "spconv-cu121", "cu126"))
        self.assertTrue(s["shapes"] and s["word_list"])

    def test_rtx_50_gets_its_own_software_and_more_memory(self):
        s = gc.read(RTX5060)
        self.assertEqual((s["shape_limit_gb"], s["cuda_win"], s["cuda_wsl"]), (7.0, "cu128", "cu128"))
        self.assertFalse(s["low_memory"])

    def test_limit_follows_free_memory(self):
        self.assertEqual(gc.shape_limit_gb(8, 6.5), 6.2)         # a browser holds some
        self.assertEqual(gc.shape_limit_gb(24, 23), 22.7)
        self.assertEqual(gc.shape_limit_gb(8, 1), 5.0)           # never below what a 6 GB card gets
        self.assertTrue(gc.settings("x", 12.0, 8, 1)["low_memory"])

    def test_limit_never_exceeds_the_card(self):
        for total in (2, 4, 5.5, 6, 8, 12, 16, 24):
            for free in (0, total / 2, total):
                self.assertLess(gc.shape_limit_gb(total, free), total)

    def test_small_card_skips_the_big_models(self):
        s = gc.read("8.6, 4096, 3800, NVIDIA GeForce RTX 3050 Laptop GPU")
        self.assertFalse(s["shapes"] or s["word_list"])
        self.assertIn("simple shapes", gc.describe(s))

    def test_no_gpu(self):
        with mock.patch.object(gc.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(gc.detect())
        for text in ("", "[N/A], 1, 1, x"):
            with mock.patch.object(gc.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=text)):
                self.assertIsNone(gc.detect())


if __name__ == "__main__":
    unittest.main()
