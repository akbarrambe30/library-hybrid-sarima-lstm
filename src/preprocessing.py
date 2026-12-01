"""Audit utilities for the raw OPAC borrowing dataset.

Every function here is *read-only*: it counts, parses, or flags issues but
never drops or modifies records. Cleaning decisions belong to the
preprocessing stage and must be derived from these counted findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from src.config import get_logger

logger = get_logger(__name__)

# Plausibility bounds used only to FLAG dates; nothing is removed.
DATE_LOWER_BOUND = pd.Timestamp("2000-01-01")


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count true missing values per column."""
    report = pd.DataFrame(
        {
            "column": df.columns,
            "missing": [int(df[c].isna().sum()) for c in df.columns],
        }
    )
    report["missing_pct"] = (report["missing"] / len(df) * 100).round(4)
    return report


def empty_string_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count empty/whitespace-only string cells per column.

    True ``NaN`` values are excluded so this metric captures blanks stored as
    strings, which is distinct from structural missingness.
    """
    rows = []
    for col in df.columns:
        values = df[col].dropna()
        if pd.api.types.is_string_dtype(values):
            count = int((values.astype(str).str.strip() == "").sum())
        else:
            count = 0
        rows.append({"column": col, "empty_strings": count})
    return pd.DataFrame(rows)


def full_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return all rows identical across every column (including the firsts)."""
    return df[df.duplicated(keep=False)].sort_values(list(df.columns))


def duplicate_transaction_candidates(
    df: pd.DataFrame,
    subset: tuple[str, ...] = ("member_id", "copy_code", "borrow_date_raw"),
) -> pd.DataFrame:
    """Return rows sharing the same transaction key (candidate duplicates).

    A repeated key is only a *candidate*: legitimate repeated borrowing of
    the same copy by the same member on the same day cannot be ruled out at
    audit time. No row is dropped here.
    """
    return df[df.duplicated(subset=list(subset), keep=False)].sort_values(list(subset))


def parse_borrow_dates(df: pd.DataFrame, column: str = "borrow_date_raw") -> pd.Series:
    """Parse a raw date column into datetimes; unparseable values become NaT."""
    return pd.to_datetime(df[column], errors="coerce")


def date_audit_report(
    borrow_dates: pd.Series,
    return_dates: pd.Series | None = None,
) -> dict[str, object]:
    """Summarize date validity, range, and logic violations.

    Flags (nothing is removed):

    * unparseable/missing dates,
    * dates before ``DATE_LOWER_BOUND`` (implausible input errors),
    * dates in the future relative to the audit run time,
    * return dates earlier than borrow dates (logic violation).
    """
    now = pd.Timestamp(datetime.now().date())
    parsed_total = int(borrow_dates.notna().sum())

    too_old = borrow_dates.dropna() < DATE_LOWER_BOUND
    future = borrow_dates.dropna() > now

    report: dict[str, object] = {
        "total_rows": int(len(borrow_dates)),
        "parsed_valid": parsed_total,
        "unparseable_or_missing": int(borrow_dates.isna().sum()),
        "min_borrow_date": borrow_dates.min(),
        "max_borrow_date": borrow_dates.max(),
        "before_lower_bound": int(too_old.sum()),
        "future_vs_audit_run": int(future.sum()),
        "audit_run_date": now,
    }
    if return_dates is not None:
        both = pd.DataFrame({"b": borrow_dates, "r": return_dates}).dropna()
        report["return_before_borrow"] = int((both["r"] < both["b"]).sum())
    return report


def entity_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Unique-value counts for the main analytical entities."""
    def unique_int(series: pd.Series) -> int:
        return int(series.dropna().nunique())

    member_ids = (
        df["member_id"].dropna().astype("int64") if "member_id" in df else None
    )
    return pd.DataFrame(
        [
            {"entity": "unique_members", "count": unique_int(member_ids)},
            {"entity": "unique_member_types", "count": unique_int(df["member_type"])},
            {"entity": "unique_book_titles", "count": unique_int(df["book_title"])},
            {"entity": "unique_biblio_ids", "count": unique_int(df["biblio_id"])},
            {"entity": "unique_copy_codes", "count": unique_int(_normalized_copy_codes(df))},
            {"entity": "total_records", "count": int(len(df))},
        ]
    )


def _normalized_copy_codes(df: pd.DataFrame) -> pd.Series:
    """Copy codes as stripped strings for consistent counting across mixed types.

    The raw column mixes int/float/str representations of numeric codes;
    counting on normalized text avoids artificial inflation of uniqueness.
    """
    codes = df["copy_code"].dropna()

    def to_code(value: object) -> str:
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    return codes.map(to_code)


def yearly_distribution(borrow_dates: pd.Series) -> pd.DataFrame:
    """Transaction counts per calendar year."""
    years = borrow_dates.dt.year.value_counts().sort_index()
    return pd.DataFrame({"year": years.index.astype(int), "transactions": years.values})


def monthly_distribution(borrow_dates: pd.Series) -> pd.DataFrame:
    """Aggregate transaction counts by calendar month (1-12), all years combined."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    months = borrow_dates.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    return pd.DataFrame({"month": month_names, "transactions": months.values})


def category_distribution(values: pd.Series, column_name: str) -> pd.DataFrame:
    """Counts per category of a categorical column, sorted descending."""
    counts = values.fillna("(missing)").value_counts()
    frame = counts.rename_axis(column_name).reset_index(name="transactions")
    return frame


def top_borrowed_titles(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Most frequently borrowed book titles (by transaction count)."""
    titles = (
        df.assign(title_key=df["book_title"].fillna("(missing)").str.strip())
        .groupby("title_key")
        .size()
        .sort_values(ascending=False)
        .head(top_n)
    )
    return titles.rename_axis("book_title").reset_index(name="borrow_count")


PLACEHOLDER_TOKENS: frozenset[str] = frozenset({"-", "--", "?", "null", "none", "nan", "0"})


def suspicious_value_scan(df: pd.DataFrame) -> pd.DataFrame:
    """Scan categorical columns for suspicious textual patterns.

    Detects placeholder tokens, leading/trailing whitespace, doubled internal
    spaces, and inconsistent casing variants of the same label. Findings are
    reported per column; no value is altered.
    """
    findings: list[dict[str, str | int]] = []
    categorical_cols = ["member_name", "member_type", "book_title", "copy_code"]

    for col in categorical_cols:
        series = df[col].dropna().astype(str)

        placeholders = series.str.strip().str.lower().isin(PLACEHOLDER_TOKENS)
        if placeholders.any():
            findings.append({
                "column": col, "issue": "placeholder_token",
                "count": int(placeholders.sum()),
                "examples": ", ".join(sorted(series[placeholders].unique())[:5]),
            })

        edge_space = series != series.str.strip()
        if edge_space.any():
            findings.append({
                "column": col, "issue": "leading_trailing_whitespace",
                "count": int(edge_space.sum()),
                "examples": ", ".join(series[edge_space].unique()[:3]),
            })

        double_space = series.str.contains(r"\S\s{2,}\S", regex=True)
        if double_space.any():
            findings.append({
                "column": col, "issue": "double_internal_space",
                "count": int(double_space.sum()),
                "examples": ", ".join(series[double_space].unique()[:3]),
            })

    # Case-only variants collapse to different labels (e.g. 'FAI' vs 'fai').
    type_series = df["member_type"].dropna().astype(str)
    collapsed = type_series.str.strip().str.lower()
    variant_counts = collapsed.value_counts()
    labels = type_series.str.strip()
    for lowered, n_variant in variant_counts.items():
        distinct = sorted(labels[collapsed == lowered].unique())
        if len(distinct) > 1:
            findings.append({
                "column": "member_type", "issue": "case_inconsistent_labels",
                "count": int(n_variant),
                "examples": " | ".join(distinct),
            })

    return pd.DataFrame(findings)


def dtype_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column pandas dtype as loaded plus storage-type heterogeneity."""
    rows = []
    for col in df.columns:
        python_types = {type(v).__name__ for v in df[col].dropna().head(50_000)}
        rows.append({
            "column": col,
            "pandas_dtype": str(df[col].dtype),
            "python_types_in_column": ", ".join(sorted(python_types)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cleaning (Stage 3) — implements the locked decisions in AGENTS.md 1A.
# Every step returns counts so the row accounting is explicit and auditable.
# ---------------------------------------------------------------------------

TRANSACTION_KEY: tuple[str, ...] = ("member_id", "copy_code", "borrow_date")


def drop_fully_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows where every column is NaN; return the frame and count."""
    mask = df.isna().all(axis=1)
    removed = int(mask.sum())
    logger.info("Dropping %d fully empty rows", removed)
    return df.loc[~mask].copy(), removed


def recount_exact_duplicates(df: pd.DataFrame) -> tuple[int, int]:
    """Count exact duplicate instances and involved rows on the current frame.

    Must be called AFTER empty-row removal so blank rows are not
    double-counted as duplicates.
    """
    instances = int(df.duplicated(keep="first").sum())
    involved = int(df.duplicated(keep=False).sum())
    return instances, involved


def drop_exact_duplicates_keep_first(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove proven exact duplicate rows, keeping the first occurrence.

    Only full-row identity counts as *proven* duplication; transaction-key
    repeats are handled separately and preserved.
    """
    mask = df.duplicated(keep="first")
    removed = int(mask.sum())
    logger.info("Dropping %d exact-duplicate redundant rows (keep-first)", removed)
    return df.loc[~mask].copy(), removed


def normalize_copy_code(series: pd.Series) -> pd.Series:
    """Return copy codes as clean string identifiers.

    Rules (locked decision 6): trim surrounding whitespace and avoid the fake
    ``.0`` suffix introduced by Excel's numeric representation of integer-like
    codes. Identifier semantics are untouched — digits stay identical.
    """
    def to_clean_code(value: object) -> str | None:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if isinstance(value, float):
            if value.is_integer():
                return str(int(value))
            return repr(value).strip()
        return str(value).strip()

    return series.map(to_clean_code).astype("string")


def collapse_whitespace(series: pd.Series) -> pd.Series:
    """Trim edges and collapse repeated internal whitespace to single spaces.

    Used only for *normalized analytical copies*; original text columns are
    preserved side by side (locked decision 8/9).
    """
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def build_cleaned_transactions(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run the locked Stage-3 cleaning pipeline end-to-end.

    Steps (in order):

    1. drop fully empty rows;
    2. recount exact duplicates on the non-empty frame;
    3. drop proven exact duplicates (keep-first);
    4. preserve candidate key duplicates (counted, NOT removed);
    5. normalize ``copy_code`` to a clean string identifier;
    6. cast ``member_id``/``biblio_id`` to nullable Int64;
    7. parse borrow/return dates to datetime;
    8. add normalized text copies (originals kept);
    9. sort chronologically by borrowing date.

    Returns:
        ``(cleaned_df, accounting)`` where ``accounting`` holds every count
        required by the mandatory Stage-3 row accounting report.
    """
    accounting: dict[str, object] = {}
    working = raw_df.copy()
    accounting["raw_rows"] = int(len(working))

    # Step 1: fully empty rows.
    working, empty_removed = drop_fully_empty_rows(working)
    accounting["fully_empty_rows_removed"] = empty_removed

    # Step 2: recount AFTER empty-row removal (blank rows must not be counted).
    dup_instances, dup_involved = recount_exact_duplicates(working)
    accounting["exact_duplicate_instances_after_empty_removal"] = dup_instances
    accounting["exact_duplicate_rows_involved"] = dup_involved

    # Step 3: remove only proven exact duplicates.
    working, redundant_removed = drop_exact_duplicates_keep_first(working)
    accounting["exact_duplicate_redundant_rows_removed"] = redundant_removed

    # Step 4: normalize identifier/text/dates BEFORE key counting so the
    # candidate set reflects the cleaned identifiers.
    working["copy_code_raw"] = working["copy_code"]
    working["copy_code"] = normalize_copy_code(working["copy_code"])
    working["member_id"] = working["member_id"].astype("Int64")
    working["biblio_id"] = working["biblio_id"].astype("Int64")
    working["borrow_date"] = pd.to_datetime(working["borrow_date_raw"], errors="raise")
    working["return_date"] = pd.to_datetime(working["return_date_raw"], errors="coerce")

    if working["borrow_date"].isna().any():
        raise ValueError("Unparseable borrowing dates remain after cleaning.")

    working["member_name_norm"] = collapse_whitespace(working["member_name"])
    working["book_title_norm"] = collapse_whitespace(working["book_title"])

    # Candidate key duplicates: counted and preserved (locked decisions 4/5).
    key_dup_mask = working.duplicated(subset=list(TRANSACTION_KEY), keep=False)
    candidates = working.loc[key_dup_mask]
    key_redundant_if_dropped = int(
        working.duplicated(subset=list(TRANSACTION_KEY), keep="first").sum()
    )
    accounting["candidate_key_duplicate_rows_involved"] = int(len(candidates))
    accounting["candidate_key_redundant_if_dropped_not_applied"] = key_redundant_if_dropped
    accounting["candidate_key_duplicates_preserved"] = True

    # Chronological order (stable sort keeps original tie order).
    working = working.sort_values("borrow_date", kind="mergesort").reset_index(drop=True)

    accounting["cleaned_transaction_rows"] = int(len(working))

    expected = (
        accounting["raw_rows"]
        - empty_removed
        - redundant_removed
    )
    if len(working) != expected:
        raise AssertionError(
            f"Row accounting mismatch: {len(working)} != {expected}"
        )
    logger.info(
        "Cleaning done: %d raw - %d empty - %d exact-dup = %d cleaned",
        accounting["raw_rows"], empty_removed, redundant_removed, len(working),
    )
    return working, accounting


FINAL_COLUMN_ORDER: tuple[str, ...] = (
    "member_name",
    "member_name_norm",
    "member_id",
    "member_type",
    "copy_code_raw",
    "copy_code",
    "biblio_id",
    "book_title",
    "book_title_norm",
    "borrow_date_raw",
    "borrow_date",
    "return_date_raw",
    "return_date",
)


# ---------------------------------------------------------------------------
# Weekly time-series construction (Stage 3)
# ---------------------------------------------------------------------------


def build_weekly_series(
    transactions: pd.DataFrame,
    date_column: str = "borrow_date",
) -> pd.Series:
    """Aggregate transactions into a complete weekly borrowing count series.

    Uses the project-wide weekly definition from ``src/config.py``
    (``WEEKLY_FREQUENCY`` with explicit bin label/closed semantics), so the
    same rule applies to SARIMA, LSTM, and the hybrid model alike.

    Weeks without any transaction are filled with 0 — never dropped.
    """
    dates = transactions[date_column]
    if dates.isna().any():
        raise ValueError(f"Column '{date_column}' contains unparseable dates.")
    if len(transactions) == 0:
        raise ValueError("Cannot build a weekly series from zero transactions.")

    from src import config

    weekly = (
        transactions.set_index(date_column)
        .resample(
            config.WEEKLY_FREQUENCY,
            label=config.WEEK_BIN_LABEL,
            closed=config.WEEK_BIN_CLOSED,
        )
        .size()
        .astype("int64")
        .rename("borrow_count")
    )

    # Enforce an explicitly complete weekly index (defense in depth).
    full_index = pd.date_range(
        start=weekly.index.min(),
        end=weekly.index.max(),
        freq=config.WEEKLY_FREQUENCY,
    )
    weekly = weekly.reindex(full_index, fill_value=0)
    weekly.index.name = "week"
    logger.info(
        "Weekly series built: %d observations (%s .. %s)",
        len(weekly), weekly.index.min().date(), weekly.index.max().date(),
    )
    return weekly


def validate_weekly_continuity(
    weekly: pd.Series,
    source_max_date: pd.Timestamp | None = None,
) -> dict[str, object]:
    """Validate that the weekly index is gap-free; fail loudly otherwise.

    Args:
        weekly: Complete weekly series labeled by week start (W-MON, left).
        source_max_date: Latest actual transaction date.  When supplied, the
            final week is marked partial if it does not reach Sunday.  The
            weekly index alone cannot reveal this: for a Monday-labeled bin
            the label itself is always a Monday, so checking its weekday would
            incorrectly mark every complete series as partial.

    Returns a Gate-B style report: observation count, first/last week,
    zero-count weeks, partial-week flags for the series boundaries.
    """
    from src import config

    index_diffs_days = weekly.index.to_series().diff().dropna().dt.days
    gaps = sorted(set(int(d) for d in index_diffs_days.unique() if d != 7))
    if gaps:
        raise RuntimeError(f"Weekly index is not continuous; unexpected gaps: {gaps}")

    span_weeks = int((weekly.index.max() - weekly.index.min()).days // 7) + 1
    if span_weeks != len(weekly):
        raise RuntimeError(
            f"Expected {span_weeks} weekly bins for the given range, got {len(weekly)}."
        )

    min_date = weekly.index.min()
    max_date = weekly.index.max()
    week_end_date = max_date + pd.Timedelta(days=6)
    if source_max_date is not None:
        source_max = pd.Timestamp(source_max_date).normalize()
        last_week_is_partial: bool | None = bool(source_max < week_end_date)
    else:
        source_max = None
        last_week_is_partial = None
    report: dict[str, object] = {
        "weekly_frequency": config.WEEKLY_FREQUENCY,
        "week_start_day": "Monday",
        "week_end_day": "Sunday",
        "bin_closed": config.WEEK_BIN_CLOSED,
        "bin_label": config.WEEK_BIN_LABEL,
        "n_observations": int(len(weekly)),
        "first_week": min_date.date(),
        "last_week": max_date.date(),
        "last_week_end_date": week_end_date.date(),
        "source_max_date": source_max.date() if source_max is not None else None,
        "zero_borrow_weeks": int((weekly == 0).sum()),
        "first_week_is_full": bool(min_date.weekday() == 0),
        "last_week_is_partial": last_week_is_partial,
        "timezone_assumption": "date-only, timezone-naive (source has no tz info)",
    }
    logger.info("Continuity validated: %s", report)
    return report


# ---------------------------------------------------------------------------
# Chronological train/test splitting (Stage 6)
# ---------------------------------------------------------------------------

#: Minimum observations required to perform a meaningful split.
MIN_OBSERVATIONS_FOR_SPLIT: int = 10


@dataclass(frozen=True)
class ChronologicalSplit:
    """Immutable container for a chronological train/test partition."""

    train: pd.Series
    test: pd.Series

    def summary_frame(self) -> pd.DataFrame:
        """Split metadata required for documentation and reproducibility."""
        return pd.DataFrame(
            [
                ("n_train", int(len(self.train))),
                ("n_test", int(len(self.test))),
                ("train_first", str(self.train.index.min().date())),
                ("train_last", str(self.train.index.max().date())),
                ("test_first", str(self.test.index.min().date())),
                ("test_last", str(self.test.index.max().date())),
            ],
            columns=["metric", "value"],
        )


def _assert_time_ordered(series: pd.Series) -> None:
    """Fail loudly unless the index is strictly time-ordered and unique.

    Silent sorting could mask upstream ordering bugs, so this raises instead.
    """
    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected a pandas Series, got {type(series).__name__}.")
    if series.index.has_duplicates:
        raise ValueError("Series index contains duplicate timestamps.")
    if not series.index.is_monotonic_increasing:
        raise ValueError(
            "Series index is not monotonically increasing; refusing to split "
            "unordered time-series data."
        )


def chronological_split(
    series: pd.Series,
    train_ratio: float | None = None,
) -> ChronologicalSplit:
    """Split a time series chronologically: oldest ``train_ratio`` -> train.

    The series is NEVER shuffled; the boundary is deterministic
    (``split_idx = int(len(series) * train_ratio)``), matching the thesis
    plan of oldest 80% train / newest 20% test. Overlap and ordering are
    validated before returning.
    """
    from src.config import TRAIN_RATIO

    ratio = TRAIN_RATIO if train_ratio is None else train_ratio
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {ratio}.")
    _assert_time_ordered(series)
    if len(series) < MIN_OBSERVATIONS_FOR_SPLIT:
        raise ValueError(
            f"Only {len(series)} observations available; at least "
            f"{MIN_OBSERVATIONS_FOR_SPLIT} are required for a meaningful split."
        )

    split_idx = int(len(series) * ratio)
    if not 0 < split_idx < len(series):
        raise ValueError(f"Split boundary {split_idx} leaves an empty segment.")

    train = series.iloc[:split_idx].copy()
    test = series.iloc[split_idx:].copy()

    if train.index.max() >= test.index.min():
        raise AssertionError("Leakage detected: train extends into test range.")
    logger.info(
        "Chronological split: %d train (%s..%s) / %d test (%s..%s)",
        len(train), train.index.min().date(), train.index.max().date(),
        len(test), test.index.min().date(), test.index.max().date(),
    )
    return ChronologicalSplit(train=train, test=test)


def validate_chronological_split(
    split: ChronologicalSplit,
    expected_step_days: int = 7,
) -> dict[str, object]:
    """Independent post-split validation; returns a Gate-style report.

    Checks: no timestamp overlap, both segments internally ordered, and the
    test segment starts exactly one frequency step after train ends
    (contiguity for a regular series such as the weekly borrowing data).
    """
    train, test = split.train, split.test

    no_overlap = bool(set(train.index).isdisjoint(set(test.index)))
    ordered = bool(
        train.index.is_monotonic_increasing and test.index.is_monotonic_increasing
    )
    gap_days = int((test.index.min() - train.index.max()).days)

    report: dict[str, object] = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_first": train.index.min(),
        "train_last": train.index.max(),
        "test_first": test.index.min(),
        "test_last": test.index.max(),
        "no_overlap": no_overlap,
        "internally_ordered": ordered,
        "gap_days_between_segments": gap_days,
        "contiguous_at_expected_step": bool(gap_days == expected_step_days),
    }
    if not (no_overlap and ordered):
        raise AssertionError(f"Invalid chronological split: {report}")
    logger.info("Split validated: %s",
                {k: v for k, v in report.items() if k != "no_overlap"})
    return report


def chronological_validation_split(
    train_series: pd.Series,
    validation_fraction: float | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Carve a validation set from the END of the training segment only.

    Used later for LSTM tuning; the TEST set is never touched. Returns
    ``(fit_part, validation)`` where validation is the most recent
    ``validation_fraction`` share of the training data.
    """
    from src.config import LSTM_VALIDATION_FRACTION

    fraction = (
        LSTM_VALIDATION_FRACTION if validation_fraction is None else validation_fraction
    )
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"validation_fraction must be in (0, 1), got {fraction}.")
    _assert_time_ordered(train_series)

    n_val = max(1, int(len(train_series) * fraction))
    if len(train_series) - n_val < MIN_OBSERVATIONS_FOR_SPLIT:
        raise ValueError("Training segment too small for the requested validation size.")

    fit_part = train_series.iloc[:-n_val].copy()
    validation = train_series.iloc[-n_val:].copy()

    if set(fit_part.index) & set(validation.index):
        raise AssertionError("Validation split overlaps the fit segment.")
    logger.info(
        "Chronological validation split: %d fit / %d validation "
        "(validation ends %s)",
        len(fit_part), len(validation), validation.index.max().date(),
    )
    return fit_part, validation
