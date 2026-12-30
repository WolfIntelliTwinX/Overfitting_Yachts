"""Executes the notebook (all figures in assets/ are created by its cells) and saves it with outputs."""
import nbformat
from nbclient import NotebookClient
from src.style import ROOT, ASSETS


def main():
    nb_path = ROOT / "notebooks" / "overfitting-yacht-resistance.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    results = ASSETS / "results.json"
    if results.exists():
        results.unlink()          # results.json is rebuilt from scratch by the notebook
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, nb_path)
    print("notebook executed; figures in", ASSETS)


if __name__ == "__main__":
    main()
