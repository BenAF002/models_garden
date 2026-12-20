"""Pins MLflow to the repo-level `data/` folder, regardless of the current working directory.

Import this module (it takes effect on import) before using mlflow, e.g. `import tracking`.
"""
import os
from pathlib import Path

import mlflow


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not locate the repo root from " + str(__file__))


DATA_DIR = _repo_root() / "data"
DB_PATH = DATA_DIR / "mlflow.db"
ARTIFACT_DIR = DATA_DIR / "mlartifacts"
TRACKING_URI = f"sqlite:///{DB_PATH}"

DATA_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR.mkdir(exist_ok=True)

# Env vars also cover any code (or subprocess) that reads them instead of calling mlflow.set_tracking_uri
os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
# Private mlflow variable: default artifact root for experiments created by a sqlite-backed client.
# Without it artifacts default to `./mlruns` relative to the cwd.
os.environ["_MLFLOW_SERVER_ARTIFACT_ROOT"] = ARTIFACT_DIR.as_uri()
mlflow.set_tracking_uri(TRACKING_URI)
