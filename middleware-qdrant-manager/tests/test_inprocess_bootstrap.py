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
    model_path,
    prepare_model,
    read_marker,
)
from qdrant_middleware.inprocess.profile import (
    MINI_DENSE_FILES,
    MINI_DENSE_REPOSITORY,
    MINI_DENSE_REVISION,
    MODEL_MARKER_NAME,
)


class FakeDownload:
    """Download stand-in that records its keyword arguments and writes files."""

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
            target.write_bytes(b"x")
        return str(local_dir)


def test_model_path_is_a_subdirectory_of_the_model_dir(tmp_path):
    assert model_path(tmp_path) == tmp_path / "model"


def test_read_marker_returns_none_when_the_marker_is_missing(tmp_path):
    assert read_marker(tmp_path) is None


def test_read_marker_strips_whitespace(tmp_path):
    (tmp_path / MODEL_MARKER_NAME).write_text(" abc\n", encoding="utf-8")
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
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_prepare_model_skips_the_download_when_the_marker_matches(tmp_path):
    prepare_model(tmp_path, download=FakeDownload())
    again = FakeDownload()

    result = prepare_model(tmp_path, download=again)

    assert result == model_path(tmp_path)
    assert again.calls == []


def test_prepare_model_downloads_again_when_the_marker_is_for_another_revision(
    tmp_path,
):
    prepare_model(tmp_path, download=FakeDownload())
    (tmp_path / MODEL_MARKER_NAME).write_text("old-revision", encoding="utf-8")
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


def test_main_drops_privileges_before_downloading(monkeypatch, tmp_path):
    events: list[tuple] = []
    _record_privilege_calls(monkeypatch, events)

    def fake_prepare(model_dir, *, download=None):
        events.append(("download", model_dir))
        return model_path(model_dir)

    monkeypatch.setattr(bootstrap_module, "prepare_model", fake_prepare)
    monkeypatch.setenv("INPROCESS_MODEL_DIR", str(tmp_path))

    assert main() == 0

    kinds = [event[0] for event in events]
    assert kinds[0] == "chown"
    assert kinds[-4:] == ["setgroups", "setgid", "setuid", "download"]
    assert ("setgroups", []) in events
    assert ("setgid", 1000) in events
    assert ("setuid", 1000) in events
    assert ("chown", 1000, 1000) in events
    assert events[-1] == ("download", tmp_path)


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
    assert events == [("download", tmp_path)]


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
    assert seen == [Path(DEFAULT_MODEL_DIR)]


def test_bootstrap_imports_without_huggingface_hub():
    run_isolated(
        """
import sys
sys.modules["huggingface_hub"] = None
import qdrant_middleware.inprocess.bootstrap
"""
    )
