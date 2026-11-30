"""Execute a new reporting notebook in place using this project's interpreter."""

import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from chatbot_college.config import ROOT


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    if (
        target.name not in {"07_fit_diagnostics.ipynb", "08_evaluation.ipynb"}
        or target.parent != ROOT / "notebooks"
    ):
        raise SystemExit("Choose the Step 7 or Step 8 reporting notebook")
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    notebook = nbformat.read(target, as_version=4)
    NotebookClient(notebook, kernel_name="python3", timeout=1200).execute(cwd=str(ROOT))
    nbformat.write(notebook, target)
