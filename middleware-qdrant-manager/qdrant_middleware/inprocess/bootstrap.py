"""Model preparation for the mini profile, run once by an init container.

The init container starts as root, takes ownership of the model volume,
drops to the unprivileged user and downloads the dense model at its pinned
Hugging Face revision into a directory of its own, ``revisions/<revision>``.
A completion marker is written there only after the download succeeds; the
middleware refuses to load a model whose marker does not match the pinned
revision.

Because each revision has its own directory, an interrupted update never
touches the revision in use. The volume keeps the current revision and the
one active before it, so going back one revision works offline; older ones
are deleted once the current revision is complete. The middleware mounts the
volume read-only, so the init container cannot see whether a new revision
later loads: after two revision changes in a row the oldest is gone anyway.

Run it as ``python3 -m qdrant_middleware.inprocess.bootstrap``. This module
deliberately never builds ``Settings`` (it validates bearer tokens, which the
init container does not have) and never imports ``huggingface_hub`` at module
level (the standard middleware image does not ship it).
"""

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from qdrant_middleware.inprocess.profile import (
    MINI_DENSE_FILES,
    MINI_DENSE_REPOSITORY,
    MINI_DENSE_REVISION,
    MODEL_MARKER_NAME,
)

logger = logging.getLogger(__name__)

# Same value as the default of ``Settings.inprocess_model_dir``; a test pins
# the two together.
DEFAULT_MODEL_DIR = "/app/mini_model"

# Match the image's ``appuser`` and the Compose ``user: "1000:1000"``.
SERVICE_UID = 1000
SERVICE_GID = 1000


# Directory of the volume holding one subdirectory per model revision, and
# the file listing the most recently active revisions, newest first.
REVISIONS_DIR_NAME = "revisions"
RECENT_REVISIONS_NAME = ".mini-model-recent"
# The current revision plus the one active before it.
KEPT_REVISIONS = 2


def model_path(model_dir: Path, revision: str = MINI_DENSE_REVISION) -> Path:
    """Return the directory that holds one revision's model files.

    Args:
        model_dir: Root of the model volume.
        revision: Hugging Face commit of the model; the pinned one by default.

    Returns:
        ``revisions/<revision>`` under ``model_dir``.
    """
    return model_dir / REVISIONS_DIR_NAME / revision


def marker_path(model_dir: Path, revision: str = MINI_DENSE_REVISION) -> Path:
    """Return the completion marker of one revision.

    Args:
        model_dir: Root of the model volume.
        revision: Hugging Face commit of the model; the pinned one by default.

    Returns:
        The marker file inside that revision's directory.
    """
    return model_path(model_dir, revision) / MODEL_MARKER_NAME


def read_marker(model_dir: Path, revision: str = MINI_DENSE_REVISION) -> str | None:
    """Read the revision recorded by one revision's completion marker.

    Args:
        model_dir: Root of the model volume.
        revision: Hugging Face commit of the model; the pinned one by default.

    Returns:
        The stripped revision string, or ``None`` when the marker is missing.
    """
    try:
        text = marker_path(model_dir, revision).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return text.strip()


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temporary file, then replace)."""
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _missing_files(root: Path) -> list[str]:
    """Return the pinned model files that are not regular files under ``root``."""
    return [name for name in MINI_DENSE_FILES if not (root / name).is_file()]


def _read_recent(model_dir: Path) -> list[str]:
    """Return the recently active revisions, newest first; empty when unknown."""
    try:
        text = (model_dir / RECENT_REVISIONS_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return text.split()


def _record_and_prune(model_dir: Path, revision: str) -> None:
    """Record ``revision`` as active and delete revisions no longer kept.

    Runs only once ``revision`` is complete. It keeps ``revision`` and the
    revision active before it; any other directory under ``revisions/``,
    finished or not, is deleted.
    """
    recent = [revision] + [old for old in _read_recent(model_dir) if old != revision]
    kept = recent[:KEPT_REVISIONS]
    _write_atomic(model_dir / RECENT_REVISIONS_NAME, "\n".join(kept) + "\n")
    for entry in (model_dir / REVISIONS_DIR_NAME).iterdir():
        if entry.name in kept:
            continue
        logger.info("Removing mini model revision %s", entry.name)
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def prepare_model(
    model_dir: Path,
    *,
    revision: str = MINI_DENSE_REVISION,
    download: Callable[..., str] | None = None,
) -> Path:
    """Download one model revision into its own directory unless it is there.

    Args:
        model_dir: Root of the model volume.
        revision: Hugging Face commit to prepare; the pinned one by default.
        download: Replacement for ``huggingface_hub.snapshot_download``;
            when ``None`` the real function is imported lazily.

    Returns:
        The directory holding the model files.
    """
    target = model_path(model_dir, revision)
    if read_marker(model_dir, revision) == revision and not _missing_files(target):
        logger.info("Mini model already prepared at revision %s", revision)
    else:
        if download is None:
            from huggingface_hub import snapshot_download

            download = snapshot_download
        logger.info("Downloading mini model revision %s", revision)
        target.mkdir(parents=True, exist_ok=True)
        download(
            repo_id=MINI_DENSE_REPOSITORY,
            revision=revision,
            local_dir=target,
            allow_patterns=list(MINI_DENSE_FILES),
        )
        # snapshot_download does not fail when an allow_patterns entry matches
        # nothing, so verify the files before the marker vouches for them.
        missing = _missing_files(target)
        if missing:
            raise RuntimeError(
                f"Mini model download is incomplete, missing: {', '.join(missing)}"
            )
        _write_atomic(marker_path(model_dir, revision), revision)
        logger.info("Mini model ready at %s", target)
    _record_and_prune(model_dir, revision)
    return target


def _chown_tree(root: Path, uid: int, gid: int) -> None:
    """Give ``root`` and everything below it to ``uid:gid``, never following links."""
    os.chown(root, uid, gid, follow_symlinks=False)
    for current, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            os.chown(Path(current) / name, uid, gid, follow_symlinks=False)


def _drop_privileges(model_dir: Path) -> None:
    """Hand the volume to the service user, then become that user (root only)."""
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None or geteuid() != 0:
        return
    model_dir.mkdir(parents=True, exist_ok=True)
    _chown_tree(model_dir, SERVICE_UID, SERVICE_GID)
    os.setgroups([])
    os.setgid(SERVICE_GID)
    os.setuid(SERVICE_UID)


def main() -> int:
    """Run the init container entry point.

    Returns:
        0 on success, 1 on any error.
    """
    model_dir = Path(os.environ.get("INPROCESS_MODEL_DIR") or DEFAULT_MODEL_DIR)
    try:
        _drop_privileges(model_dir)
        prepare_model(model_dir)
    except Exception as exc:
        logger.error("Mini model preparation failed: %s: %s", type(exc).__name__, exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
