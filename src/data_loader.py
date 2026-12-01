"""Raw dataset loading and schema normalization.

The raw Excel file is the single source of truth and is never modified.
This module only reads it and exposes its real structure:

* workbook inspection (sheet names, row/column counts),
* the exact original column names discovered during the Stage-2 audit,
* a documented mapping layer that renames columns to canonical internal
  names without altering any values.

No cleaning happens here; see ``src/preprocessing.py`` for audit utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import RAW_DATASET_PATH, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Real schema of DATASET-OPAC-PERPUSTAKAAN-UMA.xls (sheet "Worksheet"),
# verified programmatically in notebooks/01_audit_dataset.ipynb.
# The original names contain a typo ("tanggalPeminjamana"); they are kept
# documented here exactly as they appear in the file.
# ---------------------------------------------------------------------------

ORIGINAL_COLUMNS: tuple[str, ...] = (
    "member_name",
    "member_id",
    "member_type_name",
    "kode_exampler",
    "biblio_id",
    "judulBuku",
    "tanggalPeminjamana",
    "tanggalPengembalian",
)

#: Mapping from original dataset columns to canonical internal names.
COLUMN_MAP: dict[str, str] = {
    "member_name": "member_name",
    "member_id": "member_id",
    "member_type_name": "member_type",
    "kode_exampler": "copy_code",
    "biblio_id": "biblio_id",
    "judulBuku": "book_title",
    "tanggalPeminjamana": "borrow_date_raw",
    "tanggalPengembalian": "return_date_raw",
}

#: Column holding the actual borrowing transaction date.
BORROW_DATE_ORIGINAL_COLUMN: str = "tanggalPeminjamana"


@dataclass(frozen=True)
class WorkbookInfo:
    """Structural metadata of the raw workbook."""

    path: Path
    sheet_names: tuple[str, ...]
    rows_per_sheet: dict[str, int]
    columns_per_sheet: dict[str, int]


def inspect_workbook(path: Path = RAW_DATASET_PATH) -> WorkbookInfo:
    """Return sheet-level structure of the raw workbook without loading all data."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. "
            "Place the file at data/raw/DATASET-OPAC-PERPUSTAKAAN-UMA.xls."
        )

    xls = pd.ExcelFile(path, engine="xlrd")
    rows: dict[str, int] = {}
    cols: dict[str, int] = {}
    for sheet in xls.sheet_names:
        frame = pd.read_excel(xls, sheet_name=sheet, engine="xlrd")
        rows[sheet] = int(len(frame))
        cols[sheet] = int(frame.shape[1])

    info = WorkbookInfo(
        path=path,
        sheet_names=tuple(xls.sheet_names),
        rows_per_sheet=rows,
        columns_per_sheet=cols,
    )
    logger.info(
        "Workbook inspected: %d sheet(s), rows=%s", len(info.sheet_names), rows
    )
    return info


def load_raw_sheet(sheet_name: str | None = None, path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load one raw sheet exactly as stored, preserving original column names.

    Args:
        sheet_name: Sheet to read; defaults to the first sheet.
        path: Path to the raw workbook.

    Returns:
        Raw ``DataFrame`` untouched except for reading itself.
    """
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at '{path}'.")

    frame = pd.read_excel(path, sheet_name=sheet_name or 0, engine="xlrd")
    logger.info("Loaded raw sheet '%s': %d rows x %d cols", sheet_name or 0, *frame.shape)
    return frame


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename original dataset columns to canonical internal names.

    Only labels change; values, order, and row count are preserved so that
    the audit remains faithful to the source data.
    """
    unknown = set(df.columns) - set(COLUMN_MAP)
    if unknown:
        raise ValueError(
            f"Unexpected columns {sorted(unknown)}; expected {list(COLUMN_MAP)}."
        )
    return df.rename(columns=COLUMN_MAP)


def load_borrowing_data(
    path: Path = RAW_DATASET_PATH,
) -> tuple[pd.DataFrame, WorkbookInfo]:
    """Load the borrowing transactions with canonical column names.

    Returns:
        Tuple ``(normalized_df, workbook_info)``. No rows are dropped here;
        every quality decision is deferred to the audit/preprocessing stages
        where it can be counted and documented.
    """
    info = inspect_workbook(path)
    if len(info.sheet_names) != 1:
        logger.warning(
            "Expected a single-sheet workbook, found: %s", info.sheet_names
        )
    raw = load_raw_sheet(info.sheet_names[0], path)
    return normalize_columns(raw), info
