"""CPU rerank scheduling, quality gates and scoring invariants."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import basic_cpu_rerank as cpu  # noqa: E402
import basic_autotune as autotune  # noqa: E402


class BasicCpuRerankTest(unittest.TestCase):
    """Check CPU-only behavior without a model download."""

    def test_long_pairs_and_extreme_scores(self):
        rows = [{"input_ids": range(n)} for n in (8192, 128, 1024, 512)]
        self.assertEqual(list(cpu.batches(rows, 4)), [[1, 3], [2], [0]])
        self.assertEqual([cpu.sigmoid(x) for x in (-1000, 0, 1000)], [0, 0.5, 1])

    def test_full_calibration_excludes_fast_inaccurate_int8(self):
        clock = 0

        def measure(model, rows, size, session=None):
            nonlocal clock
            clock += {None: 10, "onnx-fp32": 5, "onnx-int8": 1}[session]
            if size != 2:
                clock += 2
            # INT8 wins the first batch but fails on a later shape.
            return [1, 0] if session == "onnx-int8" and size == 2 else [0, 1]

        results = []
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                sys.modules, torch=Mock(), FlagEmbedding=Mock(), huggingface_hub=Mock()
            ),
            patch.object(cpu, "encode", return_value=[]),
            patch.object(cpu, "score", side_effect=measure),
            patch.object(cpu, "time", SimpleNamespace(monotonic=lambda: clock)),
            patch.object(cpu, "export_graphs", return_value=["onnx-fp32", "onnx-int8"]),
            patch.object(cpu, "open_session", side_effect=lambda d, name, n: name),
            self.assertLogs(level="WARNING"),
        ):
            path = Path(root) / "profile"
            for attempt in range(2):
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    stage = Path(tmp)
                    (stage / "onnx-fp32.onnx").write_text(str(attempt))
                    chosen = cpu.calibrate("full", 4, clock + 1000, results, stage)
                    self.assertEqual(chosen["rerank_runtime"], "onnx-fp32")
                    self.assertEqual(chosen["rerank_batch_size"], 2)
                    self.assertFalse(results[-1]["quality_pass"])
                    autotune.save_profile_locked(
                        path,
                        {
                            "schema_version": autotune.AUTOTUNE_SCHEMA_VERSION,
                            "selected": chosen,
                        },
                        rerank_stage=stage,
                    )
                active = (
                    Path(root)
                    / autotune.load_profile(path)["selected"]["rerank_directory"]
                )
                self.assertEqual(list(Path(root).glob("bge-*")), [active])
                self.assertEqual((active / "onnx-fp32.onnx").read_text(), str(attempt))

    def test_quality_gate(self):
        self.assertTrue(cpu.acceptable([1, 2], [1.01, 2.01]))
        self.assertFalse(cpu.acceptable([1, 2], [1.3, 2]))
        self.assertFalse(cpu.acceptable([1, 1.01], [1.01, 1]))
        self.assertFalse(cpu.acceptable([1], [float("nan")]))

    def test_pair_layout_and_limits(self):
        def tokenize(texts, max_length, **kwargs):
            return {"input_ids": [list(text[:max_length]) for text in texts]}

        class Tokenizer:
            """Build dummy XLM-R inputs."""

            bos_token_id = 0
            eos_token_id = 2
            __call__ = staticmethod(tokenize)

        rows = cpu.encode(Tokenizer(), [["ab", "cdef"]], 8)
        self.assertEqual(rows[0]["input_ids"], [0, "a", "b", 2, 2, "c", "d", 2])

    def test_sorted_batches_return_scores_in_request_order(self):
        import numpy as np

        seen = []

        def pad(rows, **kwargs):
            lengths = [len(r["input_ids"]) for r in rows]
            seen.append(lengths)
            return {"lengths": lengths}

        model = SimpleNamespace(tokenizer=SimpleNamespace(pad=pad))
        session = SimpleNamespace(run=lambda _, data: [np.array(data["lengths"])])
        rows = [{"input_ids": range(n)} for n in (100, 1, 90, 2)]
        with patch.dict(sys.modules, torch=SimpleNamespace()):
            self.assertEqual(cpu.score(model, rows, 2, session), [100, 1, 90, 2])
        self.assertEqual(seen, [[1, 2], [90, 100]])
