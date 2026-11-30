"""Re-execute the original notebooks in order without overwriting historical evidence."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient

from chatbot_college.config import ROOT

AUDITS = {
    "05b": """from chatbot_college.config import RESULTS
RESULTS.mkdir(parents=True, exist_ok=True)
leak.to_csv(RESULTS / 'reproduced_leakage.csv')
cap_exp.to_csv(RESULTS / 'reproduced_style.csv')""",
    "06": """from chatbot_college.config import RESULTS
RESULTS.mkdir(parents=True, exist_ok=True)
per_class.to_csv(RESULTS / 'reproduced_imbalance_recall.csv')
summary.drop(columns=['seconds'], errors='ignore').to_csv(RESULTS / 'reproduced_imbalance.csv')""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-step", default="01", help="Resume at an existing notebook prefix"
    )
    args = parser.parse_args()
    dest = ROOT / ".cache" / "rebuild"
    dest.mkdir(parents=True, exist_ok=True)
    os.environ["COLLEGE_FIGURES_DIR"] = str(dest / "figures")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "3"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    paths = sorted((ROOT / "notebooks").glob("0[1-6]*.ipynb"))
    steps = [path.name.split("_")[0] for path in paths]
    if args.from_step not in steps:
        parser.error(f"--from-step must be one of {', '.join(steps)}")
    first = steps.index(args.from_step)
    loader = [sys.executable, "-m", "chatbot_college.data.load"]
    subprocess.run(loader if first else [*loader, "--force"], check=True)
    for path in paths[first:]:
        print("Executing", path.name, flush=True)
        notebook = nbformat.read(path, as_version=4)
        audit = AUDITS.get(path.name.split("_")[0])
        if audit:
            notebook.cells.append(nbformat.v4.new_code_cell(audit))

        def progress(cell, cell_index, **kwargs):
            if cell.cell_type == "code":
                print(
                    f"  {path.stem} cell {cell_index + 1}/{len(notebook.cells)}",
                    flush=True,
                )

        NotebookClient(
            notebook, kernel_name="python3", timeout=7200, on_cell_start=progress
        ).execute(cwd=str(ROOT))
        nbformat.write(notebook, dest / path.name)
        print("Verified execution", path.name, flush=True)


if __name__ == "__main__":
    main()
