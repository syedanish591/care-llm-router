"""Compatibility alias: research scripts were written when this module was care_optscore.py in the project root.
It now lives in care_collect/optscore.py; research/run.sh puts this folder on the import path."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("care_collect.optscore")
