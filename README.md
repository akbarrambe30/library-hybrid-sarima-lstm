# Hybrid SARIMA-LSTM for Weekly Library Book-Borrowing Forecasting

Source code for the study on forecasting weekly book borrowing from the
Universitas Medan Area (UMA) Library OPAC transaction records using SARIMA,
LSTM, and a residual-based hybrid SARIMA-LSTM model.

> **Status:** [paper title / DOI / citation – to be completed by the authors]

## Data availability

The raw OPAC export contains member names and ID numbers and is subject to
institutional access restrictions, so it is **not** included in this
repository. Requests for access should be directed to the UMA Library
[contact / office – to be completed], subject to the library's authorization.

Included instead:

| File | Content |
|---|---|
| `data/processed/weekly_borrowing.csv` | Anonymous weekly series, 260 observations (`W-MON`, 2021-01-04 to 2025-12-22), no member-level information |
| `data/processed/weekly_series_metadata.csv` | Series construction metadata |
| `outputs/audit/*.csv`, `outputs/figures/` | Aggregate (non-record-level) audit tables and figure |

Not included: `data/raw/*.xls` and `data/processed/cleaned_transactions.csv`
(both contain member names/IDs).

## Repository structure

```
main.py             pipeline orchestrator (runs the notebooks in order)
requirements.txt    package list
src/                reusable modules (config, preprocessing, SARIMA, LSTM, hybrid, evaluation, ...)
notebooks/          01_audit_dataset ... 11_seed_robustness
data/raw/           (empty) place the original OPAC export here, if authorized
data/processed/     weekly aggregated series
outputs/            result tables, metrics, predictions, figures
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

**Full pipeline (requires authorized access to the raw data).**
Place the original file at `data/raw/DATASET-OPAC-PERPUSTAKAAN-UMA.xls`, then:

```bash
python main.py --list-stages
python main.py --stage all
```

Stages: `audit`, `preprocess`, `eda`, `decomposition`, `sarima`, `lstm`,
`hybrid`, `evaluate`, `analytics`, `sensitivity`, `seed_robustness`.

**Without the raw data.** `main.py` requires the raw file. The notebooks that
use only the weekly series can still be opened and run directly in JupyterLab
with the included `data/processed/weekly_borrowing.csv`:

- `04_mstl_decomposition`, `05_sarima`, `06_lstm`, `07_hybrid_sarima_lstm`,
  `08_evaluation`, `11_seed_robustness` (run in this order).

Notebooks `01`, `02`, `03`, `09`, and `10` need the transaction-level data
and cannot be re-run without it.

## Reproducibility notes

- Global random seed: 42 (`src/config.py`); notebook 11 repeats the neural
  models over ten seeds.
- Deep learning results can differ slightly across TensorFlow versions and
  hardware.
- `requirements.txt` gives minimum versions; the exact versions used for the
  paper are listed in [requirements-lock.txt – to be added by the authors].

## License

Code is released under the MIT License (see `LICENSE`). The data are not
covered by this license.
