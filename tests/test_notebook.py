"""
COMPONENT : Tests — notebook report
PURPOSE   : Run notebooks/analysis.ipynb top to bottom on a fresh kernel and
            fail on any error, including its consistency-check cell.
INPUTS    : notebooks/analysis.ipynb; artifacts/, figures/, data/processed/
OUTPUTS   : pytest results (the notebook file itself is not modified)
DEPENDS ON: nbclient, nbformat, ipykernel (requirements-dev.txt)
WHY       : CLAUDE.md requires the report to run on a clean kernel, and its
            final cell checks that every number quoted in the text still
            matches the saved results.
"""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat", reason="pip install -r requirements-dev.txt")
nbclient = pytest.importorskip("nbclient", reason="pip install -r requirements-dev.txt")
pytest.importorskip("ipykernel", reason="pip install -r requirements-dev.txt")

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "analysis.ipynb"
NEEDED = [ROOT / "artifacts" / "simulation_summary.json",
          ROOT / "data" / "processed" / "routes_clean.csv"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED),
                    reason="run `python -m src.pipeline --skip-simulation` first")
def test_notebook_runs_top_to_bottom():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3",
                                     resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.execute()                      # raises CellExecutionError on any failure
    last = [c for c in nb.cells if c.cell_type == "code"][-1]
    text = "".join(o.get("text", "") for o in last.outputs)
    assert "quoted numbers match the saved results" in text
