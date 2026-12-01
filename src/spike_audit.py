"""Audit the July 2023 borrowing spike at transaction level.

Reviewer note #2 asks for a spike audit in notebook 01.  The spike is not a
single duplicated row: it is a broad, multi-week increase with a strong
repeat/renewal pattern (same member and copy code borrowed repeatedly within
two weeks).  This module makes that pattern reproducible and keeps the raw
data untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    WEEK_BIN_CLOSED,
    WEEK_BIN_LABEL,
    WEEKLY_FREQUENCY,
    get_logger,
)

logger = get_logger(__name__)

DEFAULT_SPIKE_START: pd.Timestamp = pd.Timestamp("2023-07-01")
DEFAULT_SPIKE_END: pd.Timestamp = pd.Timestamp("2023-07-31")
DEFAULT_RENEWAL_MAX_GAP_DAYS: int = 14


def _with_borrow_date(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a parsed ``borrow_date`` column."""
    if "borrow_date" in transactions.columns:
        working = transactions.copy()
        working["borrow_date"] = pd.to_datetime(working["borrow_date"])
    elif "borrow_date_raw" in transactions.columns:
        working = transactions.copy()
        working["borrow_date"] = pd.to_datetime(
            working["borrow_date_raw"], errors="raise"
        )
    else:
        raise ValueError("transactions need 'borrow_date' or 'borrow_date_raw'.")
    missing = working["borrow_date"].isna()
    if missing.any():
        logger.warning(
            "Spike audit: dropping %d row(s) with missing/unparseable "
            "borrowing dates (they cannot belong to any date window).",
            int(missing.sum()),
        )
        working = working.loc[~missing].copy()
    return working


def spike_window(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
) -> pd.DataFrame:
    """Filter transactions to the inclusive spike window."""
    working = _with_borrow_date(transactions)
    mask = (working["borrow_date"] >= pd.Timestamp(start)) & (
        working["borrow_date"] <= pd.Timestamp(end)
    )
    return working.loc[mask].copy()


def daily_spike_counts(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
) -> pd.DataFrame:
    """Daily transaction counts in the spike window."""
    window = spike_window(transactions, start, end)
    daily = (
        window.groupby(window["borrow_date"].dt.normalize())
        .size()
        .rename("transactions")
        .reset_index()
        .rename(columns={"borrow_date": "date"})
    )
    daily["day_name"] = daily["date"].dt.day_name()
    return daily.sort_values("date").reset_index(drop=True)


def weekly_spike_counts(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
) -> pd.DataFrame:
    """Weekly transaction counts in the spike window (project weekly rule)."""
    window = spike_window(transactions, start, end)
    weekly = (
        window.set_index("borrow_date")
        .resample(
            WEEKLY_FREQUENCY,
            label=WEEK_BIN_LABEL,
            closed=WEEK_BIN_CLOSED,
        )
        .size()
        .rename("transactions")
        .reset_index()
        .rename(columns={"borrow_date": "week"})
    )
    return weekly


def top_spike_entities(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
    top_n: int = 10,
) -> dict[str, pd.DataFrame]:
    """Top days, members, titles, and member types in the spike window."""
    window = spike_window(transactions, start, end)
    top_days = (
        window.groupby(window["borrow_date"].dt.normalize())
        .size()
        .rename("transactions")
        .reset_index()
        .rename(columns={"borrow_date": "date"})
        .sort_values("transactions", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    top_members = (
        window.groupby(["member_id", "member_name"], dropna=False)
        .size()
        .rename("transactions")
        .reset_index()
        .sort_values("transactions", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    top_titles = (
        window.groupby("book_title", dropna=False)
        .size()
        .rename("transactions")
        .reset_index()
        .sort_values("transactions", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    top_member_types = (
        window.groupby("member_type", dropna=False)
        .size()
        .rename("transactions")
        .reset_index()
        .sort_values("transactions", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return {
        "top_days": top_days,
        "top_members": top_members,
        "top_titles": top_titles,
        "top_member_types": top_member_types,
    }


def renewal_flags(
    transactions: pd.DataFrame,
    max_gap_days: int = DEFAULT_RENEWAL_MAX_GAP_DAYS,
) -> pd.DataFrame:
    """Flag repeat-like member+copy sequences within ``max_gap_days``.

    A row is flagged when the same member borrowed the same copy no more than
    ``max_gap_days`` after the previous borrowing of that copy.  This is a
    *descriptive* proxy for renewals/re-borrowing, not proof that the OPAC
    recorded a renewal.  The flag is used only for audit and sensitivity.
    """
    if max_gap_days < 0:
        raise ValueError("max_gap_days must be non-negative.")
    working = _with_borrow_date(transactions).sort_values(
        ["member_id", "copy_code", "borrow_date"], kind="mergesort"
    ).reset_index(drop=True)
    working["prev_borrow_date"] = working.groupby(
        ["member_id", "copy_code"], dropna=False
    )["borrow_date"].shift()
    working["gap_days"] = (
        working["borrow_date"] - working["prev_borrow_date"]
    ).dt.days
    working["is_repeat_like"] = (
        working["gap_days"].notna()
        & (working["gap_days"] >= 0)
        & (working["gap_days"] <= max_gap_days)
    )
    working["sequence_id"] = (
        working.assign(_new_sequence=(~working["is_repeat_like"]).astype(int))
        .groupby(["member_id", "copy_code"], dropna=False)["_new_sequence"]
        .cumsum()
    )
    return working


def duplicate_checks(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
) -> pd.DataFrame:
    """Count exact and candidate-key duplicates inside the spike window."""
    window = spike_window(transactions, start, end)
    exact = int(window.duplicated().sum())
    key = ["member_id", "copy_code", "borrow_date"]
    key_present = [column for column in key if column in window.columns]
    if len(key_present) == len(key):
        key_involved = int(window.duplicated(subset=key, keep=False).sum())
        key_redundant = int(window.duplicated(subset=key, keep="first").sum())
    else:
        key_involved, key_redundant = -1, -1
    return pd.DataFrame(
        [
            ("spike_rows", int(len(window))),
            ("exact_duplicate_rows", exact),
            ("candidate_key_rows_involved", key_involved),
            ("candidate_key_redundant_if_dropped", key_redundant),
        ],
        columns=["metric", "value"],
    )


def renewal_summary(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
    max_gap_days: int = DEFAULT_RENEWAL_MAX_GAP_DAYS,
) -> dict[str, pd.DataFrame]:
    """Summarise repeat/renewal-like rows in the spike window and by year."""
    flagged = renewal_flags(transactions, max_gap_days=max_gap_days)
    window = flagged[
        (flagged["borrow_date"] >= pd.Timestamp(start))
        & (flagged["borrow_date"] <= pd.Timestamp(end))
    ]
    by_type = (
        window.groupby("member_type", dropna=False)
        .agg(
            rows=("is_repeat_like", "size"),
            repeat_like_rows=("is_repeat_like", "sum"),
        )
        .reset_index()
    )
    by_type["repeat_share"] = (
        by_type["repeat_like_rows"] / by_type["rows"]
    ).replace([np.inf, -np.inf], np.nan)
    by_type = by_type.sort_values("rows", ascending=False).reset_index(drop=True)

    annual_rows = (
        flagged.assign(year=flagged["borrow_date"].dt.year)
        .groupby("year")
        .size()
        .rename("raw_rows")
    )
    collapsed = flagged.drop_duplicates(
        ["member_id", "copy_code", "sequence_id"]
    ).copy()
    collapsed["year"] = collapsed["borrow_date"].dt.year
    annual_collapsed = (
        collapsed.groupby("year").size().rename("collapsed_loans")
    )
    annual = pd.concat([annual_rows, annual_collapsed], axis=1).reset_index()
    annual["reduction_pct"] = (
        (annual["raw_rows"] - annual["collapsed_loans"])
        / annual["raw_rows"]
        * 100.0
    )

    summary = pd.DataFrame(
        [
            ("spike_rows", int(len(window))),
            ("repeat_like_rows", int(window["is_repeat_like"].sum())),
            (
                "repeat_like_share",
                float(window["is_repeat_like"].mean()) if len(window) else np.nan,
            ),
            (
                "unique_member_copy_sequences",
                int(window.groupby(["member_id", "copy_code", "sequence_id"]).ngroups),
            ),
            ("max_gap_days", int(max_gap_days)),
        ],
        columns=["metric", "value"],
    )
    return {
        "summary": summary,
        "by_member_type": by_type,
        "annual_raw_vs_collapsed": annual,
    }


def build_spike_audit(
    transactions: pd.DataFrame,
    start: pd.Timestamp = DEFAULT_SPIKE_START,
    end: pd.Timestamp = DEFAULT_SPIKE_END,
    top_n: int = 10,
    max_gap_days: int = DEFAULT_RENEWAL_MAX_GAP_DAYS,
) -> dict[str, pd.DataFrame]:
    """Run the complete spike audit and return named tables."""
    working = _with_borrow_date(transactions)
    window = working[
        (working["borrow_date"] >= pd.Timestamp(start))
        & (working["borrow_date"] <= pd.Timestamp(end))
    ].copy()
    daily = daily_spike_counts(window, start, end)
    weekly = weekly_spike_counts(window, start, end)
    entities = top_spike_entities(window, start, end, top_n=top_n)
    duplicates = duplicate_checks(window, start, end)
    renewal = renewal_summary(
        working, start=start, end=end, max_gap_days=max_gap_days
    )

    peak_day = daily.sort_values("transactions", ascending=False).iloc[0]
    peak_week = weekly.sort_values("transactions", ascending=False).iloc[0]
    summary = pd.DataFrame(
        [
            ("spike_start", pd.Timestamp(start).date()),
            ("spike_end", pd.Timestamp(end).date()),
            ("spike_rows", int(len(window))),
            ("share_of_all_rows", float(len(window) / len(transactions))),
            ("peak_day", pd.Timestamp(peak_day["date"]).date()),
            ("peak_day_transactions", int(peak_day["transactions"])),
            ("peak_week", pd.Timestamp(peak_week["week"]).date()),
            ("peak_week_transactions", int(peak_week["transactions"])),
            ("renewal_max_gap_days", int(max_gap_days)),
        ],
        columns=["metric", "value"],
    )
    logger.info(
        "Spike audit %s..%s: %d rows, peak day %s (%d), peak week %s (%d), "
        "repeat-like rows %d (%.1f%%).",
        pd.Timestamp(start).date(), pd.Timestamp(end).date(), len(window),
        pd.Timestamp(peak_day["date"]).date(), int(peak_day["transactions"]),
        pd.Timestamp(peak_week["week"]).date(), int(peak_week["transactions"]),
        int(renewal["summary"].loc[renewal["summary"]["metric"] == "repeat_like_rows", "value"].iloc[0]),
        float(renewal["summary"].loc[renewal["summary"]["metric"] == "repeat_like_share", "value"].iloc[0]) * 100,
    )
    return {
        "summary": summary,
        "daily": daily,
        "weekly": weekly,
        **entities,
        "duplicates": duplicates,
        "renewal_summary": renewal["summary"],
        "renewal_by_member_type": renewal["by_member_type"],
        "annual_raw_vs_collapsed": renewal["annual_raw_vs_collapsed"],
    }
