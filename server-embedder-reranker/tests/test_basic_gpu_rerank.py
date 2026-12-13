"""Regression tests for the CUDA BGE microbatch policy without a GPU."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import basic_gpu_rerank as gpu  # noqa: E402


class GpuRerankTests(unittest.TestCase):
    """Cover reordering, padded lengths, deadlines and memory pressure."""

    policy = [
        {"max_tokens": 128, "batch_size": 4},
        {"max_tokens": 512, "batch_size": 2},
        {"max_tokens": 8192, "batch_size": 1},
    ]

    def test_padding_never_pushes_a_batch_past_its_length_limit(self):
        lengths = [600, 32, 200, 17, 15, 400, 23]
        rows = [{"input_ids": range(n)} for n in lengths]
        calls = []

        def run(model, batch):
            sizes = [len(row["input_ids"]) for row in batch]
            calls.append(sizes)
            return sizes

        with patch.object(gpu, "forward", run):
            self.assertEqual(gpu.score(None, rows, self.policy), lengths)
        self.assertEqual(calls, [[15, 17, 23, 32], [200, 400], [600]])

    def test_oom_shrinks_remaining_batches_and_checks_deadline(self):
        rows = [{"input_ids": [i]} for i in range(5)]
        deadline = Mock()
        halved = Mock()
        failure = gpu.vram_budget.VramExhausted(
            batch_items=4, batch_tokens=4, estimated_bytes=0, original="test"
        )
        with patch.object(
            gpu, "forward", side_effect=[failure, [0, 1], [2, 3], [4]]
        ) as fn:
            self.assertEqual(
                gpu.score(None, rows, self.policy, deadline, halved), list(range(5))
            )
            halved.assert_called_once_with()
            self.assertEqual([len(c.args[1]) for c in fn.call_args_list], [4, 2, 2, 1])
            self.assertEqual(deadline.check.call_count, 4)
        with patch.object(gpu, "forward", side_effect=failure):
            with self.assertRaises(gpu.vram_budget.VramExhausted):
                gpu.score(None, rows[:1], self.policy, on_halving=halved)
            with self.assertRaises(gpu.vram_budget.VramExhausted):
                gpu.score(None, rows, self.policy)
            halved.assert_called_once_with()

    def test_bad_quality_blocks_larger_batches_and_long_inputs_stay_single(self):
        config = Mock(mode="quick", objective="throughput")
        rows = [{"input_ids": [1]}, {"input_ids": [2]}]
        results = []

        def logits(model, batch):
            return [row["input_ids"][0] for row in reversed(batch)]

        with (
            patch.object(gpu.bge, "encode", return_value=rows),
            patch.object(gpu, "forward", logits),
            patch.object(gpu.time, "perf_counter", side_effect=range(200)),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=20),
            patch("torch.cuda.mem_get_info", return_value=(70, 100)),
        ):
            policy = gpu.calibrate(Mock(), config, float("inf"), results)
            with patch("torch.cuda.mem_get_info", return_value=(5, 100)):
                self.assertEqual(gpu.calibrate(Mock(), config, float("inf"), []), [])
        self.assertTrue(all(b["batch_size"] == 1 for b in policy))
        self.assertEqual(policy[-1]["max_tokens"], 8192)
        self.assertEqual(max(r["batch_size"] for r in results), 2)
        self.assertFalse(results[-1]["quality_pass"])
