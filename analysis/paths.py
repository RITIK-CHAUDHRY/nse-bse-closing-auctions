"""Paths shared by the acquisition, estimation, and audit modules."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "data" / "manifest.csv"
ROOT = Path(os.environ.get("AUCTION_ARCHIVE", PROJECT / "data" / "archive")).resolve()
OUTPUTS = PROJECT / "outputs"
R = OUTPUTS / "analysis"
INTERMEDIATE = OUTPUTS / "intermediate"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
RESULTS = PROJECT / "results"
