"""Tests for the advanced autotuner's isolated benchmark worker.

The worker runs each candidate in its own process; these checks pin the
quality invariants it must report back to the runner.
"""

import asyncio
import io
import json
import os
import sys
import threading
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import advanced_autotune_worker as worker  # noqa: E402


class WorkerQualityInvariantTests(unittest.TestCase):
    """Invariants the isolated worker must report back to the runner."""

    def test_offline_runtime_import_has_private_auth_without_changing_environment(self):
        source = (
            "import os\n"
            "token, label = os.environ['API_TOKENS'].split(':')\n"
            "assert len(token) >= 32 and label == 'autotune'\n"
            "assert os.environ.get('SMART_EMBEDDER_ALLOW_UNAUTHENTICATED_LOCAL') "
            "!= 'true'\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "smart-embedder.py").write_text(source, encoding="utf-8")
            with patch.dict(os.environ, {"API_TOKENS": ""}, clear=True):
                first = worker._load_server(root)
                second = worker._load_server(root)
                self.assertNotEqual(first.token, second.token)
                self.assertEqual(dict(os.environ), {"API_TOKENS": ""})

    def test_failed_runtime_import_restores_missing_auth_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "smart-embedder.py").write_text(
                "raise RuntimeError('model load failed')\n", encoding="utf-8"
            )
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "model load failed"):
                    worker._load_server(root)
                self.assertEqual(dict(os.environ), {})

    def test_dense_requires_1024_finite_dimensions(self):
        valid = np.ones((2, 1024), dtype=np.float32)
        invalid = np.ones((2, 512), dtype=np.float32)
        invalid[0, 0] = np.nan

        self.assertEqual(worker._validate_dense(valid, 2), [])
        self.assertGreaterEqual(len(worker._validate_dense(invalid, 2)), 2)

    def test_sparse_requires_positive_qdrant_values_and_lexecho_source_index(self):
        valid = [{"12": 0.5, "30523": 0.25}]
        no_source = [{"12": 0.5}]
        invalid = [{"-1": -0.5}]

        self.assertEqual(
            worker._validate_sparse(
                valid,
                expected_rows=1,
                source_view=True,
                english_vocab_size=30522,
            ),
            [],
        )
        self.assertIn(
            "LexEcho source_view produced no source-vocabulary index",
            worker._validate_sparse(
                no_source,
                expected_rows=1,
                source_view=True,
                english_vocab_size=30522,
            ),
        )
        self.assertTrue(
            worker._validate_sparse(
                invalid,
                expected_rows=1,
                source_view=False,
                english_vocab_size=30522,
            )
        )

    def test_reranker_scores_are_probabilities(self):
        self.assertEqual(worker._validate_scores([0.0, 0.5, 1.0], 3), [])
        self.assertTrue(worker._validate_scores([float("nan")], 1))
        self.assertTrue(worker._validate_scores([1.1], 1))

    def test_candidate_policy_is_applied_through_serving_environment(self):
        candidate = {
            "selected": {
                "advanced": {
                    "dense": {
                        "runtime": "torch",
                        "precision": "bf16",
                        "attention": "eager",
                        "torch_compile": True,
                        "torch_compile_mode": "reduce-overhead",
                        "pinned_memory": True,
                        "prefetch_batches": True,
                        "batch_policy": [{"max_tokens": 128, "batch_size": 8}],
                    },
                    "sparse": {
                        "compute_precision": "fp16",
                        "projection_chunk_tokens": 64,
                        "prefetch_batches": True,
                    },
                    "reranker": {"precision": "bf16", "binary_head": True},
                    "schedule": {
                        "mode": "overlap",
                        "inference_lanes": 2,
                        "queue_batch": 4,
                        "flush_timeout_ms": 25,
                        "worker_spin": "passive",
                        "affinity": "compact",
                        "allow_oversubscription": True,
                        "intra_op_threads": 2,
                        "inter_op_threads": 1,
                    },
                }
            }
        }
        with patch.dict(os.environ, {}, clear=True):
            worker._apply_candidate_environment(candidate)

            self.assertEqual(os.environ["QWEN_EMBED_PRECISION"], "bf16")
            self.assertEqual(os.environ["QWEN_EMBED_RUNTIME"], "torch")
            self.assertEqual(os.environ["QWEN_EMBED_ATTENTION"], "eager")
            self.assertEqual(os.environ["QWEN_EMBED_TORCH_COMPILE"], "true")
            self.assertEqual(os.environ["QWEN_EMBED_PINNED_MEMORY"], "true")
            self.assertEqual(os.environ["QWEN_EMBED_PREFETCH_BATCHES"], "true")
            self.assertEqual(
                os.environ["QWEN_EMBED_BATCH_POLICY"],
                '[{"max_tokens":128,"batch_size":8}]',
            )
            self.assertEqual(os.environ["MILCO_COMPUTE_PRECISION"], "fp16")
            self.assertEqual(os.environ["MILCO_PROJECTION_CHUNK_TOKENS"], "64")
            self.assertEqual(os.environ["QWEN_RERANK_BINARY_HEAD"], "true")
            self.assertEqual(os.environ["MILCO_PREFETCH_BATCHES"], "true")
            self.assertEqual(os.environ["QWEN_RERANK_PRECISION"], "bf16")
            self.assertEqual(os.environ["ADVANCED_SCHEDULE_MODE"], "overlap")
            self.assertEqual(os.environ["ADVANCED_INFERENCE_LANES"], "2")
            self.assertEqual(os.environ["ADVANCED_QUEUE_BATCH"], "4")
            self.assertEqual(os.environ["ADVANCED_FLUSH_TIMEOUT_MS"], "25")
            self.assertEqual(os.environ["ADVANCED_CPU_SPIN_POLICY"], "passive")
            self.assertEqual(os.environ["ADVANCED_CPU_AFFINITY"], "compact")
            self.assertEqual(os.environ["ADVANCED_CPU_ALLOW_OVERSUBSCRIPTION"], "true")
            self.assertEqual(os.environ["OMP_WAIT_POLICY"], "PASSIVE")
            self.assertEqual(os.environ["KMP_BLOCKTIME"], "0")
            self.assertEqual(os.environ["EMBEDDER_NUM_THREADS"], "2")
            self.assertEqual(os.environ["EMBEDDER_INTEROP_THREADS"], "1")

    def test_cuda_candidate_respects_pinned_inference_settings(self):
        explicit = {
            "ADVANCED_QUEUE_BATCH": "12",
            "ADVANCED_FLUSH_TIMEOUT_MS": "1",
            "QWEN_RERANK_BINARY_HEAD": "on",
            "QWEN_RERANK_TORCH_COMPILE": "off",
            "MILCO_PROJECTION_CHUNK_TOKENS": "96",
        }
        policy = {
            "schedule": {"queue_batch": 32, "flush_timeout_ms": 10},
            "reranker": {"binary_head": False, "torch_compile": True},
            "sparse": {"projection_chunk_tokens": 256},
        }
        with patch.dict(os.environ, explicit, clear=True):
            worker._apply_candidate_environment({"selected": {"advanced": policy}})
            self.assertEqual({key: os.environ[key] for key in explicit}, explicit)

    def test_latency_summary_reports_interpolated_p50_p95_p99(self):
        summary = worker._latency_summary([1.0, 3.0])

        self.assertEqual(summary["p50"], 2.0)
        self.assertAlmostEqual(summary["p95"], 2.9)
        self.assertAlmostEqual(summary["p99"], 2.98)
        self.assertAlmostEqual(summary["coefficient_of_variation"], 0.5)

    def test_mixed_samples_include_preparation_in_the_concurrent_worker(self):
        """Each sample prepares its own passages while embedding is in flight."""
        barrier = threading.Barrier(2)
        prepared = []
        caller_thread = threading.get_ident()

        def embed(texts, **kwargs):
            barrier.wait(timeout=2)
            return {"texts": texts}

        def prepare(query, passages):
            self.assertNotEqual(threading.get_ident(), caller_thread)
            barrier.wait(timeout=2)
            prepared.append(list(passages))
            return [[query, passage] for passage in passages], []

        def score(pairs, normalize):
            self.assertTrue(normalize)
            self.assertEqual([pair[1] for pair in pairs], prepared[-1])
            return [0.5] * len(pairs)

        with ThreadPoolExecutor(max_workers=2) as executor:
            server = SimpleNamespace(
                GPU_EXECUTOR=executor,
                embedding_service=SimpleNamespace(embed=embed),
                reranker=SimpleNamespace(
                    prepare_pairs_for_scoring=prepare, score=score
                ),
            )
            batches = [["short", "long passage " * 20], ["next sample"]]
            for passages in batches:
                embedding, scores = worker._run_mixed(server, passages)
                self.assertEqual(embedding, {"texts": passages})
                self.assertEqual(scores, [0.5] * len(passages))
        self.assertEqual(prepared, batches)

    def test_mixed_sample_propagates_preparation_failure(self):
        def fail_preparation(*args):
            raise ValueError("synthetic preparation failure")

        with ThreadPoolExecutor(max_workers=2) as executor:
            server = SimpleNamespace(
                GPU_EXECUTOR=executor,
                embedding_service=SimpleNamespace(embed=lambda *args, **kwargs: {}),
                reranker=SimpleNamespace(prepare_pairs_for_scoring=fail_preparation),
            )
            with self.assertRaisesRegex(ValueError, "synthetic preparation failure"):
                worker._run_mixed(server, ["sample"])

    def test_error_payload_preserves_candidate_name(self):
        candidate = json.dumps({"name": "dense-eager"})
        with (
            patch.object(
                worker, "run_candidate", side_effect=RuntimeError("probe failed")
            ),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            result = worker.main(["--candidate-json", candidate])

        payload = json.loads(stdout.getvalue())
        self.assertEqual(result, 2)
        self.assertEqual(payload["candidate"], "dense-eager")
        self.assertEqual(payload["error_type"], "RuntimeError")


class CpuFrequencySamplerTests(unittest.TestCase):
    """The worker samples the frequency of the core running its probes."""

    def test_sampler_reads_the_core_running_the_thread(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sampler = worker.CpuFrequencySampler(
                proc_root=root / "proc", sys_root=root / "sys"
            )
            stat = root / "proc" / "self" / "task" / str(sampler.thread_id) / "stat"
            stat.parent.mkdir(parents=True)
            fields = ["R"] + ["0"] * 35 + ["5"]
            stat.write_text("42 (python3) " + " ".join(fields), encoding="utf-8")
            cpufreq = root / "sys" / "devices" / "system" / "cpu" / "cpu5" / "cpufreq"
            cpufreq.mkdir(parents=True)
            for khz in ("800000", "2400000", "2400000"):
                (cpufreq / "scaling_cur_freq").write_text(khz, encoding="utf-8")
                sampler.sample_once()

        self.assertEqual(
            sampler.summary(), {"samples": 3, "median_mhz": 2400, "max_mhz": 2400}
        )

    def test_sampler_without_readable_sources_reports_no_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            sampler = worker.CpuFrequencySampler(
                proc_root=Path(temporary), sys_root=Path(temporary)
            )
            sampler.sample_once()

        self.assertEqual(sampler.summary(), {"samples": 0})


class GpuUtilizationSamplerTests(unittest.TestCase):
    """The worker records GPU utilisation while its probes run."""

    def test_summary_uses_parsable_lines_only(self):
        sampler = worker.GpuUtilizationSampler("GPU-test")
        for line in ("12", " 8 ", "[N/A]", "", "10"):
            sampler.record_line(line)

        self.assertEqual(
            sampler.summary(),
            {"samples": 3, "median_percent": 10.0, "mean_percent": 10.0},
        )

    def test_empty_sampler_reports_no_samples(self):
        sampler = worker.GpuUtilizationSampler("GPU-test")

        self.assertEqual(sampler.summary(), {"samples": 0})

    def test_start_streams_nvidia_smi_for_the_device(self):
        launched = []

        class FakeProcess:
            def __init__(self, command, **kwargs):
                launched.append(command)
                self.stdout = io.StringIO("15\n25\n")

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        sampler = worker.GpuUtilizationSampler("GPU-abc", command_runner=FakeProcess)
        sampler.start()
        sampler.stop()

        self.assertIn("GPU-abc", launched[0])
        self.assertIn("--query-gpu=utilization.gpu", launched[0])
        self.assertEqual(sampler.summary()["samples"], 2)


class ConcurrentRequestProbeTests(unittest.TestCase):
    """The requests probe drives a fresh serving request processor."""

    def test_concurrent_requests_use_a_new_processor_and_return_latencies(self):
        created = []

        class FakeProcessor:
            def __init__(self, model_wrapper, *, max_batch_size, accumulation_timeout):
                created.append((model_wrapper, max_batch_size, accumulation_timeout))
                self.processing_loop_task = None

            async def start_processing_loop(self):
                self.processing_loop_task = asyncio.create_task(asyncio.sleep(3600))

            async def process_request(self, request, *, lease=None):
                await asyncio.sleep(0.001)
                return {"dense_vecs": [[0.0]] * len(request.sentences)}

        class FakeRequest:
            def __init__(self, **values):
                self.sentences = values["sentences"]

        server = SimpleNamespace(
            RequestProcessor=FakeProcessor,
            embedding_service="service",
            MAX_REQUESTS_IN_BATCH=32,
            REQUEST_FLUSH_TIMEOUT=0.01,
            ActiveEmbedRequest=FakeRequest,
        )
        latencies = worker._run_concurrent_requests(
            server, "text", clients=4, requests_per_client=3
        )

        self.assertEqual(len(latencies), 12)
        self.assertTrue(all(value > 0 for value in latencies))
        self.assertEqual(created, [("service", 32, 0.01)])

    def test_requests_measurement_reports_throughput_and_request_latency(self):
        latencies = [0.1, 0.2, 0.3]
        measurement = worker._requests_measurement(
            length=128,
            clients=32,
            requests_per_client=2,
            sample_seconds=[1.0, 1.2],
            latencies=latencies,
        )
        latency = worker._latency_summary(latencies)

        self.assertEqual(measurement["backend"], "requests")
        self.assertEqual(measurement["input_tokens"], 128)
        self.assertEqual(measurement["batch_size"], 32)
        self.assertFalse(measurement["is_canary"])
        self.assertEqual(measurement["p95_seconds"], round(latency["p95"], 6))
        self.assertEqual(
            measurement["useful_tokens_per_second"], round(128 * 64 / 1.1, 3)
        )
        self.assertEqual(measurement["requests_per_second"], round(64 / 1.1, 6))


if __name__ == "__main__":
    unittest.main()
