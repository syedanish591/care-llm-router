"""Project folder locations. Every path is absolute, so code works from any working directory.
Override with CARE_DATA / CARE_ARTIFACTS / CARE_LOG_DIR."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("CARE_DATA", os.path.join(ROOT, "data"))
ARTIFACT_DIR = os.environ.get("CARE_ARTIFACTS", os.path.join(ROOT, "artifacts"))
LOG_DIR = os.environ.get("CARE_LOG_DIR", os.path.join(ROOT, "logs"))


def data_path(name):
    """Absolute path of a dataset file in data/ (an absolute name is returned unchanged)."""
    return name if os.path.isabs(name) else os.path.join(DATA_DIR, name)
