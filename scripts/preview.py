"""Run the pipeline with a local preview window (no virtual camera needed).

    python scripts/preview.py

Equivalent to:  python -m dvcb --preview
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dvcb.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--preview"]))
