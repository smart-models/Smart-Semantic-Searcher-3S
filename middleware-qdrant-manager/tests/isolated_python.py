"""Run a snippet in a fresh interpreter, for checks that must not leak state.

Tests that block an optional package (``sys.modules[name] = None``) and then
import a module cannot do it in-process: ``importlib.reload`` rebinds the
module's attributes for the rest of the session and breaks ``isinstance``
checks in later tests. A subprocess starts from an empty import cache.

The suite's ``.env`` isolation (see ``conftest.py``) is in-process state and
does not cross into the child, so the child is made hermetic here: every
variable ``Settings`` reads is removed from its environment. A snippet that
builds ``Settings`` must also pass ``_env_file=None`` and every value it
depends on as an explicit argument.
"""

import os
import subprocess
import sys
from pathlib import Path

from qdrant_middleware.core.config import Settings

MIDDLEWARE_ROOT = Path(__file__).parents[1]


def _settings_variable_names() -> set[str]:
    """Return the upper-cased environment names ``Settings`` can read."""
    return {
        (field.alias or name).upper() for name, field in Settings.model_fields.items()
    }


def run_isolated(code: str, *, timeout: float = 120.0) -> None:
    """Run ``code`` with the middleware package importable; fail on a non-zero exit.

    Args:
        code: Python source passed to ``python -c``. It runs without any
            ``Settings`` variable from the parent environment.
        timeout: Seconds before the subprocess is killed.

    Raises:
        AssertionError: The subprocess exited non-zero; the message carries its
            stderr and stdout.
    """
    hidden = _settings_variable_names()
    env = {key: value for key, value in os.environ.items() if key.upper() not in hidden}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(MIDDLEWARE_ROOT), *filter(None, [env.get("PYTHONPATH")])]
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=MIDDLEWARE_ROOT.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, (
        f"exit {result.returncode}\nstderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    )
