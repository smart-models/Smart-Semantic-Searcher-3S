"""Run a snippet in a fresh interpreter, for checks that must not leak state.

Tests that block an optional package (``sys.modules[name] = None``) and then
import a module cannot do it in-process: ``importlib.reload`` rebinds the
module's attributes for the rest of the session and breaks ``isinstance``
checks in later tests. A subprocess starts from an empty import cache.
"""

import os
import subprocess
import sys
from pathlib import Path

MIDDLEWARE_ROOT = Path(__file__).parents[1]


def run_isolated(code: str, *, timeout: float = 120.0) -> None:
    """Run ``code`` with the middleware package importable; fail on a non-zero exit.

    Args:
        code: Python source passed to ``python -c``.
        timeout: Seconds before the subprocess is killed.

    Raises:
        AssertionError: The subprocess exited non-zero; the message carries its
            stderr and stdout.
    """
    env = dict(os.environ)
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
