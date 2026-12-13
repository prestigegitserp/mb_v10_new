"""Paths for the repeatable paper study."""
import os
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parent
REPOSITORY = ARTIFACT.parent
DATA = Path(os.environ.get("BHE_PAPER_DATA", REPOSITORY / "datasets")).resolve()
OUTPUT = Path(os.environ.get("BHE_PAPER_OUTPUT", REPOSITORY / "results_paper_revision")).resolve()
WORK = Path(os.environ.get("BHE_PAPER_WORK", OUTPUT / "revision_work")).resolve()
PUBLICATION = OUTPUT / "publication"
NUMERICAL = OUTPUT / "numerical_data"
HISTORICAL = Path(os.environ.get("BHE_PAPER_HISTORY", OUTPUT / "historical_evidence"))
