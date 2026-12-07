"""Validation tests for bundled datasets, example CSVs, and Google Colab-ready notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from uniforecast import (
    list_bundled_datasets,
    load_feeder_peak,
    load_grid_multivariate,
    load_retail_panel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"
DATA_DIR = REPO_ROOT / "src" / "uniforecast" / "data" / "bundled"

EXPECTED_DATASETS = [
    "retail_panel_daily.csv",
    "retail_static.csv",
    "retail_future_covariates.csv",
    "grid_multivariate_daily.csv",
    "feeder_peak_hourly.csv",
    "feeder_future_covariates.csv",
]

EXPECTED_NOTEBOOKS = [
    "01_complete_walkthrough_data_strategies_and_covariates.ipynb",
    "02_calibration_peak_metrics_and_publication_plots.ipynb",
    "03_automl_benchmarking_ensembles_and_adapters.ipynb",
]


def test_bundled_dataset_loaders() -> None:
    assert list_bundled_datasets() == ["retail_panel", "grid_multivariate", "feeder_peak"]
    retail = load_retail_panel(include_missing=True)
    assert retail.n_series == 4 and len(retail) == 720
    assert retail.to_pandas()["y"].isna().sum() > 0

    retail_clean = load_retail_panel(include_missing=False)
    assert retail_clean.to_pandas()["y"].isna().sum() == 0

    mv = load_grid_multivariate()
    assert mv.schema.is_multivariate and mv.n_series == 2

    feeder = load_feeder_peak()
    assert feeder.n_series == 2 and feeder.freq == "h"


@pytest.mark.parametrize("csv_name", EXPECTED_DATASETS)
def test_example_datasets_exist_and_nonempty(csv_name: str) -> None:
    path = DATA_DIR / csv_name
    assert path.exists(), f"Missing example dataset: {path}"
    df = pd.read_csv(path)
    assert not df.empty


@pytest.mark.parametrize("nb_name", EXPECTED_NOTEBOOKS)
def test_notebooks_valid_executed_and_colab_ready(nb_name: str) -> None:
    path = NB_DIR / nb_name
    assert path.exists(), f"Missing notebook: {path}"
    nb = json.loads(path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 10

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 4

    # Verify Google Colab bootstrap cell & zero manual file upload (bundled loaders used)
    first_code = "".join(code_cells[0]["source"])
    assert "google.colab" in first_code
    full_code = "\n".join("".join(c["source"]) for c in code_cells)
    assert "files.upload" not in full_code
    assert "pd.read_csv(" not in full_code
    assert any(fn in full_code for fn in ("load_retail_panel", "load_feeder_peak"))

    has_image = False
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is not None, f"Unexecuted code cell in {nb_name}"
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Error output in {nb_name}: {out}"
                if out.get("output_type") == "display_data" and "image/png" in out.get("data", {}):
                    has_image = True
            # Verify every code cell is followed by an analytical markdown cell
            assert idx + 1 < len(cells), f"Notebook {nb_name} must end with summary markdown"
            assert cells[idx + 1]["cell_type"] == "markdown", (
                f"Code cell {idx} in {nb_name} is not followed by a markdown analysis cell"
            )

    assert has_image, f"Expected at least one captured PNG plot output in {nb_name}"
