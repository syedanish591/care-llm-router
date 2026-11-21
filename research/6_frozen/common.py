"""Shared paths and record-keeping for the frozen protocol scripts (Protocol revision 2, section 10)."""
import datetime
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "7_dev_study"))

CONFIG = json.load(open(os.path.join(HERE, "frozen_config.json")))
ARTIFACTS = os.path.join(ROOT, "artifacts_v5f")
POOL_DIR = os.path.join(HERE, "pool")
FRESH_DIR = os.path.join(HERE, "fresh")             # drawn lists, collected rows, sealed labels
RESULTS_DIR = os.path.join(HERE, "results")
LOG_DIR = os.path.join(HERE, "logs")
REGISTRY = os.path.join(ROOT, "research", "REGISTRY.md")
SEALED_LABELS = os.path.join(FRESH_DIR, "labels_sealed.jsonl")
for d in (POOL_DIR, FRESH_DIR, RESULTS_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def text_sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def git_dirty():
    try:
        return bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    except Exception:
        return True


def register(step, command, inputs=(), outputs=(), note=""):
    """Append one run to research/REGISTRY.md: date, commit, command, input and output hashes."""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = ["", "### %s  (%s)" % (step, now), "- commit: `%s`%s" % (git_commit(), " (working tree modified)" if git_dirty() else ""),
             "- command: `%s`" % command]
    for kind, paths in (("input", inputs), ("output", outputs)):
        for p in paths:
            if os.path.exists(p):
                lines.append("- %s: `%s` sha256 `%s`" % (kind, os.path.relpath(p, ROOT), sha256(p)))
    if note:
        lines.append("- note: " + note)
    new = not os.path.exists(REGISTRY)
    with open(REGISTRY, "a") as fh:
        if new:
            fh.write("# CARE run registry\n\nEvery frozen-protocol run appends an entry (Protocol revision 2, section 10).\n")
        fh.write("\n".join(lines) + "\n")


def fresh_labels_exist():
    return os.path.exists(SEALED_LABELS) and os.path.getsize(SEALED_LABELS) > 0
