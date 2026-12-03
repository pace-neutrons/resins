"""Shared helpers for the reference data scripts (paths, config, npz IO, metadata)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import yaml
from cases import Outcome

_curr_path = Path(__file__).resolve()

REFERENCE_DIR = _curr_path.parents[1]
BUILD_DIR = REFERENCE_DIR / "build"
BUILD_DATA = BUILD_DIR / "reference_data"

REPO_ROOT = _curr_path.parents[3]
COMMITTED_DATA = REPO_ROOT / "tests/reference_data"

GENERATOR_VERSION = 1

PYCHOP_CASE_DTYPE = np.dtype(
    [
        ("configuration", "U32"),
        ("e_init", "f8"),
        ("f0", "i2"),
        ("f1", "i2"),
        ("outcome", "i1"),
        ("reason", "U64"),
    ]
)


def load_config() -> dict:
    return yaml.safe_load((REFERENCE_DIR / "config.yaml").read_text())


def pychop_file_stem(entry: dict) -> str:
    return f"{entry['instrument']}_{entry['model_version']}"


def mantid_version() -> str:
    # Deferred so that scripts sharing this module still import without Mantid
    # installed; only the `mantid611` pixi environment provides it.
    import mantid  # ruff: ignore[import-outside-top-level]

    return mantid.__version__


def resins_commit() -> str:
    """Commit of the resins checkout whose instrument YAML was read, or "unknown"."""
    # Suppressed two Bandit (i.e. security) rules here:
    # - subprocess-without-shell-equals-true (S603): the argv is a literal and no
    #   shell is involved, so no untrusted input can reach the call.
    # - start-process-with-partial-path (S607): resolving `git` from PATH rather
    #   than hardcoded absolute path is required for portability.

    try:
        out = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],  # ruff: ignore[start-process-with-partial-path]
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_metadata(**extra) -> dict:
    metadata = {
        "generator_version": GENERATOR_VERSION,
        "mantid_version": mantid_version(),
        "resins_commit": resins_commit(),
        "units": {
            "energy": "meV",
            "frequency": "Hz",
            "resolution": "FWHM in meV (PyChop getResolution)",
        },
        "outcomes": [outcome.value for outcome in Outcome],
    }
    metadata.update(extra)
    return metadata


def save_npz(path: Path, arrays: dict, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, metadata=np.array(json.dumps(metadata, sort_keys=True)), **arrays)


def load_npz(path: Path) -> tuple[dict, dict]:
    """Load arrays and parsed metadata from a reference file (no pickles)."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files if k != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    return arrays, metadata
