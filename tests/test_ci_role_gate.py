"""Check the branch/path gate using the actual workflow shell body."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _bash() -> str:
    if os.name == "nt":
        git = shutil.which("git")
        assert git is not None, "Git is required to test the CI gate"
        candidate = Path(git).resolve().parent.parent / "bin" / "bash.exe"
        assert candidate.is_file(), "Git Bash is required to test the CI gate"
        return str(candidate)
    bash = shutil.which("bash")
    assert bash is not None, "bash is required to test the CI gate"
    return bash


@pytest.mark.parametrize(
    "branch,changed,allowed",
    [
        ("builder/example", "cae/solver.py\nphase1/builder.py\nparams/new.yaml", True),
        ("builder/example", "tests/oracle/test_example.py", False),
        ("builder/example", "scripts/protect.sh", False),
        ("builder/example", "cae/new.py\ntests/oracle/old.py", False),
        ("oracle/example", "tests/oracle/test_example.py\ndocs/spec.md", True),
        ("oracle/example", "cae/solver.py", False),
        ("critic/example", "cae/solver.py", False),
        ("feat/example", "cae/solver.py", False),
        ("feat/example", "README.md", True),
    ],
)
def test_role_gate(branch: str, changed: str, allowed: bool) -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "hardware-ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["role-integrity-gate"]["steps"]
    gate = next(step["run"] for step in steps if step["name"] == "Enforce role-based path restrictions")
    assert 'git diff --no-renames --name-only "origin/${BASE_REF}...HEAD"' in gate
    env = os.environ | {"HEAD_REF": branch, "BASE_REF": "main", "TEST_CHANGED_FILES": changed}
    fake_git = 'git() { printf "%s\\n" "$TEST_CHANGED_FILES"; }\n'
    result = subprocess.run([_bash(), "-c", fake_git + gate], env=env, capture_output=True, text=True, check=False)
    assert (result.returncode == 0) is allowed, result.stdout + result.stderr
