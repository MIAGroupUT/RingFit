"""Paths for the organized local stent-graft project."""
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent
CODE_ROOT = SRC_ROOT.parent
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "DATA"
RESULTS_ROOT = PROJECT_ROOT / "RESULTS"
# Run that holds the manually annotated scans, and the crown ground-truth evaluations (one folder per run).
ANNOTATED_RUN = RESULTS_ROOT / "stents_automatic_ALL_baseline_oriented_m000"
GT_EVAL_ROOT = RESULTS_ROOT / "crown_gt_eval"
RAW_SCAN_ROOT = DATA_ROOT / "ALL_scans"
ORIENTED_SCAN_ROOT = DATA_ROOT / "ALL_scans_oriented"
TEMPLATE_DIR = DATA_ROOT / "templates"
TEMPLATE_CENTERLINES_DIR = DATA_ROOT / "templates_centerlines"
