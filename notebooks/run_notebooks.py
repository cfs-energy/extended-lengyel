#!/usr/bin/env python3
"""Execute every notebook in this folder, as the CI notebook job does, without changing the notebook files.

Notebooks in subfolders are left alone.
"""

import subprocess
import sys
import tempfile
from pathlib import Path


def execute_notebooks() -> bool:
    """Execute all Jupyter notebooks in the script folder. Return True if none raised an error."""
    all_passed = True
    with tempfile.TemporaryDirectory() as executed_dir:
        for filepath in sorted(Path(__file__).parent.glob("*.ipynb")):
            print(f"Executing: {filepath}", flush=True)
            result = subprocess.run(
                ["jupyter", "nbconvert", "--execute", "--to", "notebook", "--output-dir", executed_dir, str(filepath)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(f"Error executing {filepath}:\n{result.stderr}")
                all_passed = False
    return all_passed


if __name__ == "__main__":
    sys.exit(0 if execute_notebooks() else 1)
