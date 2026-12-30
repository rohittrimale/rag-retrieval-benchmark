"""Streamlit Community Cloud entry point for the sample-only demo."""
import os
import runpy
from pathlib import Path

os.environ["VECTORLAB_SAMPLE_ONLY"] = "1"
os.environ["VECTORLAB_CLOUD"] = "1"
root = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(root))
runpy.run_path(str(root / "dashboard.py"), run_name="__main__")
