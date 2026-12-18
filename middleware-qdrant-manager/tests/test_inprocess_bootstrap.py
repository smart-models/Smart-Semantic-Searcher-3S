"""Tests for the mini profile model bootstrap run by the init container."""

import os
from pathlib import Path

import pytest

from isolated_python import run_isolated
from qdrant_middleware.core.config import Settings
from qdrant_middleware.inprocess import bootstrap as bootstrap_module
from qdrant_middleware.inprocess.bootstrap import (
    DEFAULT_MODEL_DIR,
    main,
    marker_path,
    model_path,
    prepare_model,
    read_marker,
)
from qdrant_middleware.inprocess.profile import (
    MINI_DENSE_FILES,
    MINI_DENSE_REPOSITORY,
    MINI_DENSE_REVISION,
    MINI_MAX_THREADS,
    MINI_RERANKER_DIR,
    MINI_RERANKER_FILES,
    MINI_RERANKER_MODEL,
    MINI_RERANKER_REVISION,
    MODEL_MARKER_NAME,
)


class FakeDownload:
    """Download stand-in that records its keyword arguments and writes files.

    Each file holds ``<revision>:<name>``, so a test can tell which revision
    wrote it.
    """

    def __init__(self) -> None:
        """Start with no recorded calls."""
        self.calls: list[dict] = []

    def __call__(self, **kwargs) -> str:
        """Record the call and create every requested file under local_dir."""
        self.calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        for name in kwargs["allow_patterns"]:
            target = local_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"{kwargs['revision']}:{name}", encoding="utf-8")
        return str(local_dir)


def _offline_download(**_):
    raise AssertionError("the download must not run: the revision is prepared")


REVISION_A = "a" * 40
REVISION_B = "b" * 40
REVISION_C = "c" * 40


def _revisions(model_dir: Path) -> set[str]:
    return {entry.name for entry in (model_dir / "revisions").iterdir()}


def test_model_path_is_one_directory_per_revision(tmp_path):
    assert model_path(tmp_path, "abc") == tmp_path / "revisions" / "abc"
    assert model_path(tmp_path) == tmp_path / "revisions" / MINI_DENSE_REVISION
    assert marker_path(tmp_path, "abc") == (
        tmp_path / "revisions" / "abc" / MODEL_MARKER_NAME
    )


def test_read_marker_returns_none_when_the_marker_is_missing(tmp_path):
    assert read_marker(tmp_path) is None


def test_read_marker_strips_whitespace(tmp_path):
    marker = marker_path(tmp_path)
    marker.parent.mkdir(parents=True)
    marker.write_text(" abc\n", encoding="utf-8")
    assert read_marker(tmp_path) == "abc"


def test_prepare_model_downloads_the_pinned_revision_and_writes_the_marker(
    tmp_path,
):
    fake = FakeDownload()

    result = prepare_model(tmp_path, download=fake)

    assert result == model_path(tmp_path)
    assert len(fake.calls) == 1
    assert fake.calls[0] == {
        "repo_id": MINI_DENSE_REPOSITORY,
        "revision": MINI_DENSE_REVISION,
        "local_dir": model_path(tmp_path),
        "allow_patterns": list(MINI_DENSE_FILES),
    }
    assert read_marker(tmp_path) == MINI_DENSE_REVISION
    assert [p.name for p in tmp_path.rglob("*.tmp")] == []


def test_prepare_model_skips_the_download_when_the_marker_matches(tmp_path):
    prepare_model(tmp_path, download=FakeDownload())
    again = FakeDownload()

    result = prepare_model(tmp_path, download=again)

    assert result == model_path(tmp_path)
    assert again.calls == []


def test_prepare_model_downloads_again_when_the_marker_names_another_revision(
    tmp_path,
):
    prepare_model(tmp_path, download=FakeDownload())
    marker_path(tmp_path).write_text("old-revision", encoding="utf-8")
    again = FakeDownload()

    prepare_model(tmp_path, download=again)

    assert len(again.calls) == 1
    assert read_marker(tmp_path) == MINI_DENSE_REVISION


def test_prepare_model_downloads_again_when_a_file_is_missing(tmp_path):
    prepare_model(tmp_path, download=FakeDownload())
    (model_path(tmp_path) / "onnx" / "model.onnx_data").unlink()
    again = FakeDownload()

    prepare_model(tmp_path, download=again)

    assert len(again.calls) == 1
    assert (model_path(tmp_path) / "onnx" / "model.onnx_data").is_file()


def test_marker_is_written_only_after_a_successful_download(tmp_path):
    def failing_download(**_):
        raise OSError("connection reset")

    with pytest.raises(OSError):
        prepare_model(tmp_path, download=failing_download)

    assert read_marker(tmp_path) is None


def test_marker_is_not_written_when_the_download_leaves_files_missing(tmp_path):
    def partial_download(**kwargs):
        local_dir = Path(kwargs["local_dir"])
        for name in kwargs["allow_patterns"]:
            if name == "onnx/model.onnx_data":
                continue
            target = local_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
        return str(local_dir)

    with pytest.raises(RuntimeError, match="onnx/model.onnx_data"):
        prepare_model(tmp_path, download=partial_download)

    assert read_marker(tmp_path) is None


def test_interrupted_update_leaves_the_previous_revision_usable_offline(tmp_path):
    prepare_model(tmp_path, revision=REVISION_A, download=FakeDownload())

    def interrupted(**kwargs):
        # Revision B writes one file, then the connection drops.
        target = Path(kwargs["local_dir"]) / "tokenizer.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"{kwargs['revision']}:tokenizer.json", encoding="utf-8")
        raise OSError("connection reset")

    with pytest.raises(OSError):
        prepare_model(tmp_path, revision=REVISION_B, download=interrupted)

    result = prepare_model(tmp_path, revision=REVISION_A, download=_offline_download)

    assert result == model_path(tmp_path, REVISION_A)
    assert read_marker(tmp_path, REVISION_A) == REVISION_A
    for name in MINI_DENSE_FILES:
        assert (result / name).read_text(encoding="utf-8") == f"{REVISION_A}:{name}"
    # The unfinished revision B is dropped; A is untouched.
    assert _revisions(tmp_path) == {REVISION_A}


def test_completed_update_keeps_the_previous_revision_for_an_offline_rollback(
    tmp_path,
):
    prepare_model(tmp_path, revision=REVISION_A, download=FakeDownload())
    prepare_model(tmp_path, revision=REVISION_B, download=FakeDownload())
    # The middleware may still fail to load B: B is restarted, then rolled back.
    prepare_model(tmp_path, revision=REVISION_B, download=_offline_download)

    result = prepare_model(tmp_path, revision=REVISION_A, download=_offline_download)

    assert result == model_path(tmp_path, REVISION_A)
    assert _revisions(tmp_path) == {REVISION_A, REVISION_B}


def test_a_third_revision_drops_the_least_recently_active_one(tmp_path):
    for revision in (REVISION_A, REVISION_B, REVISION_C):
        prepare_model(tmp_path, revision=revision, download=FakeDownload())

    assert _revisions(tmp_path) == {REVISION_B, REVISION_C}


def test_the_revision_rolled_back_to_counts_as_the_previous_one(tmp_path):
    for revision in (REVISION_A, REVISION_B, REVISION_A, REVISION_C):
        prepare_model(tmp_path, revision=revision, download=FakeDownload())

    assert _revisions(tmp_path) == {REVISION_A, REVISION_C}


def test_failed_download_deletes_no_revision(tmp_path):
    prepare_model(tmp_path, revision=REVISION_A, download=FakeDownload())
    prepare_model(tmp_path, revision=REVISION_B, download=FakeDownload())

    def failing_download(**_):
        raise OSError("connection reset")

    with pytest.raises(OSError):
        prepare_model(tmp_path, revision=REVISION_C, download=failing_download)

    assert {REVISION_A, REVISION_B} <= _revisions(tmp_path)
    prepare_model(tmp_path, revision=REVISION_B, download=_offline_download)
    assert _revisions(tmp_path) == {REVISION_A, REVISION_B}


def _record_privilege_calls(monkeypatch, events):
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(
        os,
        "chown",
        lambda path, uid, gid, **_: events.append(("chown", uid, gid)),
        raising=False,
    )
    monkeypatch.setattr(
        os,
        "setgroups",
        lambda groups: events.append(("setgroups", list(groups))),
        raising=False,
    )
    monkeypatch.setattr(
        os, "setgid", lambda gid: events.append(("setgid", gid)), raising=False
    )
    monkeypatch.setattr(
        os, "setuid", lambda uid: events.append(("setuid", uid)), raising=False
    )


def test_init_prepares_both_pins_once_and_keeps_separate_histories(
    monkeypatch, tmp_path
):
    fake = FakeDownload()
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(bootstrap_module, "_drop_privileges", lambda _: None)
    monkeypatch.setattr(
        bootstrap_module,
        "prepare_model",
        lambda root, **kwargs: prepare_model(root, download=fake, **kwargs),
    )
    assert main() == main() == 0
    dense, reranker = fake.calls
    assert dense["revision"] == MINI_DENSE_REVISION
    assert reranker["repo_id"] == MINI_RERANKER_MODEL
    assert reranker["revision"] == MINI_RERANKER_REVISION
    assert reranker["allow_patterns"] == list(MINI_RERANKER_FILES)
    assert _revisions(tmp_path) == {MINI_DENSE_REVISION}
    assert _revisions(tmp_path / MINI_RERANKER_DIR) == {MINI_RERANKER_REVISION}


def test_main_drops_privileges_before_downloading(monkeypatch, tmp_path):
    events: list[tuple] = []
    _record_privilege_calls(monkeypatch, events)

    def fake_prepare(model_dir, **kwargs):
        events.append(("download", model_dir))
        return model_path(model_dir)

    monkeypatch.setattr(bootstrap_module, "prepare_model", fake_prepare)
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))

    assert main() == 0

    kinds = [event[0] for event in events]
    assert kinds[0] == "chown"
    assert kinds[-5:] == ["setgroups", "setgid", "setuid", "download", "download"]
    assert ("setgroups", []) in events
    assert ("setgid", 1000) in events
    assert ("setuid", 1000) in events
    assert ("chown", 1000, 1000) in events
    assert events[-1] == ("download", tmp_path / MINI_RERANKER_DIR)


def test_main_chowns_every_entry_of_the_tree(monkeypatch, tmp_path):
    (tmp_path / "model" / "onnx").mkdir(parents=True)
    (tmp_path / "model" / "onnx" / "model.onnx").write_bytes(b"x")
    chowned: list[Path] = []
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(
        os,
        "chown",
        lambda path, uid, gid, **_: chowned.append(Path(path)),
        raising=False,
    )
    for name in ("setgroups", "setgid", "setuid"):
        monkeypatch.setattr(os, name, lambda *_: None, raising=False)
    monkeypatch.setattr(bootstrap_module, "prepare_model", lambda d, **_: d)
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))

    assert main() == 0

    assert set(chowned) == {
        tmp_path,
        tmp_path / "model",
        tmp_path / "model" / "onnx",
        tmp_path / "model" / "onnx" / "model.onnx",
    }


def test_main_skips_privilege_handling_when_not_root(monkeypatch, tmp_path):
    events: list[tuple] = []
    _record_privilege_calls(monkeypatch, events)
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(
        bootstrap_module,
        "prepare_model",
        lambda d, **_: events.append(("download", d)) or d,
    )
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))

    assert main() == 0
    assert events == [
        ("download", tmp_path),
        ("download", tmp_path / MINI_RERANKER_DIR),
    ]


def test_main_returns_one_and_logs_without_secrets_on_failure(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)

    def failing(_model_dir, **_):
        raise OSError("connection reset")

    monkeypatch.setattr(bootstrap_module, "prepare_model", failing)
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")

    with caplog.at_level("INFO"):
        assert main() == 1

    assert "OSError" in caplog.text
    assert "connection reset" in caplog.text
    assert "hf_secret_value" not in caplog.text


@pytest.mark.parametrize("threads", ["0", str(MINI_MAX_THREADS + 1)])
def test_main_refuses_threads_outside_the_pool_ceiling(
    monkeypatch, tmp_path, caplog, threads
):
    """The init container applies the same thread range as Settings."""
    tuned: list[int] = []
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(bootstrap_module, "prepare_model", lambda d, **_: d)
    monkeypatch.setattr(
        "qdrant_middleware.inprocess.autotune.resolve_tuning",
        lambda _root, cap, **_: tuned.append(cap),
    )
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("INPROCESS_EMBED_THREADS", threads)

    with caplog.at_level("ERROR"):
        assert main() == 1

    assert tuned == []
    assert f"between 1 and {MINI_MAX_THREADS}" in caplog.text


def test_default_model_dir_matches_the_settings_default():
    default = Settings.model_fields["inprocess_model_dir"].default
    assert Path(DEFAULT_MODEL_DIR) == Path(default)


def test_main_reads_the_default_dir_when_the_variable_is_unset(monkeypatch):
    seen: list[Path] = []
    monkeypatch.delenv("INPROCESS_MODEL_DIR", raising=False)
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(
        bootstrap_module,
        "prepare_model",
        lambda d, **_: seen.append(d) or d,
    )

    assert main() == 0
    assert seen == [
        Path(DEFAULT_MODEL_DIR),
        Path(DEFAULT_MODEL_DIR) / MINI_RERANKER_DIR,
    ]


def test_bootstrap_imports_without_huggingface_hub():
    run_isolated(
        """
import sys
sys.modules["huggingface_hub"] = None
import qdrant_middleware.inprocess.bootstrap
"""
    )
