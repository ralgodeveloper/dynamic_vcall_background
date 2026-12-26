"""Run the pipeline with a local preview window (no virtual camera needed).

    python scripts/preview.py

Equivalent to:  python -m dzb --preview
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dzb.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--preview"]))
