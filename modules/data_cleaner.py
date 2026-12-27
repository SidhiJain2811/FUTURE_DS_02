from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.data_validator import normalize_status_token, parse_dates_series

TENURE_BAND_ORDER = ["0–3 mo", "4–6 mo", "7–12 mo", "13–24 mo", "25+ mo"]

# Canonical capitalization for common acronyms we should not title-case badly
_ACRONYMS = {"upi", "ach", "eft", "api", "b2b", "b2c", "smb", "usa", "uk", "eu", "uae", "usd", "inr", "gbp", "eur"}


@dataclass
class CleaningOptions:
    dayfirst_dates: bool = False
    drop_exact_duplicates: bool = True
    dedup_customer_id: str = "keep_latest"  # "none" | "keep_latest" | "keep_first"
    standardize_categories: bool = True
    invalid_date_policy: str = "drop"  # "drop" | "null_end"
    fill_missing_categorical: str = "Unknown"  # "Unknown" | "none"
    fill_missing_numeric: str = "none"  # "none" | "median"
    drop_unrecognized_status: bool = True
    drop_negative_metrics: bool = True
    tenure_unit: str = "months"  # "months" | "days" | "years"
    as_of_date: Optional[str] = None  # ISO YYYY-MM-DD or None for auto


@dataclass
class CleaningSummary:
    original_rows: int
    cleaned_rows: int
    removed_rows: int
    flagged_rows: int
    exact_duplicates_removed: int = 0
    duplicate_ids_removed: int = 0
    unrecognized_status_removed: int = 0
    invalid_date_records: int = 0
    negative_metric_records: int = 0
    categories_standardized: int = 0
    missing_cat_filled: int = 0
    missing_num_filled: int = 0
    status_date_conflicts: int = 0
    as_of_date: Optional[pd.Timestamp] = None
    churn_source: str = "none"  # "status_column" | "end_date" | "none"
    tenure_source: str = "none"  # "tenure_column" | "computed_from_dates" | "none"
    steps: List[Dict[str, object]] = field(default_factory=list)
    invalid_records_preview: pd.DataFrame = field(default_factory=pd.DataFrame)


def _standardize_text_value(val: object) -> object:
    if pd.isna(val):
        return np.nan
    text = re.sub(r"\s+", " ", str(val).strip())
    if not text:
        return np.nan
    # Preserve mixed-case values that look like emails, IDs, or codes
    if "@" in text:
        return text.lower()
    # Normalize casing consistently across groups
    words = text.split(" ")
    out_words = []
    for w in words:
        lw = w.lower()
        if lw in _ACRONYMS:
            out_words.append(lw.upper())
        elif "-" in w:
            parts = [p.upper() if p.lower() in _ACRONYMS else p.capitalize() for p in w.split("-")]
            out_words.append("-".join(parts))
        elif "/" in w:
            parts = [p.upper() if p.lower() in _ACRONYMS else p.capitalize() for p in w.split("/")]
            out_words.append("/".join(parts))
        else:
            out_words.append(w.capitalize())
    return " ".join(out_words)


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype("string")
        .str.replace(r"[\s,$€£₹%]", "", regex=True)
        .str.replace(",", "", regex=False)
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _assign_tenure_band(months: pd.Series) -> pd.Series:
    bins = [-0.001, 3.0, 6.0, 12.0, 24.0, np.inf]
    bands = pd.cut(months, bins=bins, labels=TENURE_BAND_ORDER, include_lowest=True)
    return bands.astype("object").where(months.notna(), np.nan)


def _log_step(steps: List[Dict[str, object]], action: str, affected: int, detail: str) -> None:
    steps.append({"Operation": action, "Affected": int(affected), "Details": detail})


def _resolve_as_of_date(
    start_s: Optional[pd.Series],
    end_s: Optional[pd.Series],
    override: Optional[str],
) -> Optional[pd.Timestamp]:
    if override:
        parsed = pd.to_datetime(override, errors="coerce")
        if pd.notna(parsed):
            return pd.Timestamp(parsed).normalize()
    candidates = []
    if start_s is not None and start_s.notna().any():
        candidates.append(start_s.max())
    if end_s is not None and end_s.notna().any():
        candidates.append(end_s.max())
    if not candidates:
        return None
    return pd.Timestamp(max(candidates)).normalize()


def clean_dataset(
    raw_df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    options: Optional[CleaningOptions] = None,
) -> Tuple[pd.DataFrame, CleaningSummary]:
    """Return a cleaned copy of raw_df with normalized helper columns and an audit summary.

    The input raw_df is never modified in place.
    """
    opts = options or CleaningOptions()
    df = raw_df.copy()
    orig_rows = len(df)
    steps: List[Dict[str, object]] = []
    flagged_preview_parts: List[pd.DataFrame] = []

    def _capture_flagged(sub: pd.DataFrame, reason: str) -> None:
        if len(sub) == 0:
            return
        copy_sub = sub.head(25).copy()
        copy_sub.insert(0, "Issue Reason", reason)
        flagged_preview_parts.append(copy_sub)

    id_col = mapping.get("customer_id") if mapping.get("customer_id") in df.columns else None
    churn_col = mapping.get("churn_status") if mapping.get("churn_status") in df.columns else None
    start_col = mapping.get("start_date") if mapping.get("start_date") in df.columns else None
    end_col = mapping.get("end_date") if mapping.get("end_date") in df.columns else None
    tenure_col = mapping.get("tenure") if mapping.get("tenure") in df.columns else None

    # 1. Exact duplicates (only auto-drop when an identifier or date column makes rows uniquely attributable)
    exact_dups_removed = 0
    if opts.drop_exact_duplicates:
        dup_mask = df.duplicated(keep="first")
        dup_count = int(dup_mask.sum())
        if dup_count > 0:
            if id_col or start_col or end_col:
                exact_dups_removed = dup_count
                _capture_flagged(df[dup_mask], "Exact duplicate row (removed)")
                df = df[~dup_mask].reset_index(drop=True)
                _log_step(steps, "Remove exact duplicate rows", exact_dups_removed, "Kept first occurrence.")
            else:
                _log_step(
                    steps,
                    "Skipped exact-row deduplication",
                    dup_count,
                    "No Customer ID or date column is mapped, so identical rows were retained as distinct customers.",
                )

    # 2. Standardize categorical/text columns only where whitespace or casing inconsistencies exist
    excluded_text_cols = {
        c for k, c in mapping.items()
        if c and k in ("customer_id", "start_date", "end_date", "tenure", "monthly_revenue", "total_revenue", "usage", "support_tickets")
    }
    cats_standardized = 0
    if opts.standardize_categories:
        for col in df.columns:
            if col in excluded_text_cols:
                continue
            s = df[col]
            if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
                continue
            uniq = s.dropna().astype(str).unique()
            if len(uniq) == 0 or len(uniq) > 60:
                continue
            # Group values by normalized lowercase+collapsed-whitespace key
            norm_groups: Dict[str, List[str]] = {}
            has_ws_issue = False
            for val in uniq:
                if val != val.strip() or "  " in val:
                    has_ws_issue = True
                norm_k = re.sub(r"\s+", " ", val.strip()).lower()
                norm_groups.setdefault(norm_k, []).append(val)
            has_case_collision = any(len(vals) > 1 for vals in norm_groups.values())
            if not has_ws_issue and not has_case_collision:
                continue

            # Map each variant to the most common clean spelling (fallback: neat title-casing)
            counts = s.dropna().astype(str).value_counts()
            canonical_map: Dict[str, str] = {}
            for norm_k, variants in norm_groups.items():
                if len(variants) == 1:
                    cleaned_v = re.sub(r"\s+", " ", variants[0].strip())
                    canonical_map[variants[0]] = cleaned_v
                else:
                    # Prefer already-trimmed variant with highest frequency
                    best_v = max(variants, key=lambda v: (v == v.strip() and "  " not in v, counts.get(v, 0)))
                    cleaned_best = re.sub(r"\s+", " ", best_v.strip())
                    # If the winning variant is all-lowercase or ALL-CAPS (not an acronym), format neatly
                    if cleaned_best.islower() or (cleaned_best.isupper() and cleaned_best.lower() not in _ACRONYMS and len(cleaned_best) > 3):
                        cleaned_best = str(_standardize_text_value(cleaned_best))
                    for v in variants:
                        canonical_map[v] = cleaned_best

            changed = 0
            new_vals = []
            for item in s:
                if pd.isna(item):
                    new_vals.append(np.nan)
                else:
                    sv = str(item)
                    mapped_v = canonical_map.get(sv, sv)
                    if mapped_v != sv:
                        changed += 1
                    new_vals.append(mapped_v)
            if changed > 0:
                df[col] = pd.Series(new_vals, index=df.index, dtype="object")
                cats_standardized += changed
        if cats_standardized > 0:
            _log_step(
                steps,
                "Standardize categorical values",
                cats_standardized,
                "Trimmed whitespace and merged casing variants (e.g., 'monthly ' -> 'Monthly').",
            )

    # 3. Parse dates cleanly
    parsed_start = parse_dates_series(df[start_col], dayfirst=opts.dayfirst_dates) if start_col else None
    parsed_end = parse_dates_series(df[end_col], dayfirst=opts.dayfirst_dates) if end_col else None
    if start_col and parsed_start is not None:
        bad_s = int((df[start_col].notna() & parsed_start.isna()).sum())
        _log_step(
            steps,
            f"Parse start dates ({start_col})",
            int(parsed_start.notna().sum()),
            f"Standardized to YYYY-MM-DD ({bad_s} unparseable value(s) set to null).",
        )
        df["_start_date"] = parsed_start
    else:
        df["_start_date"] = pd.NaT

    if end_col and parsed_end is not None:
        bad_e = int((df[end_col].notna() & parsed_end.isna()).sum())
        _log_step(
            steps,
            f"Parse end dates ({end_col})",
            int(parsed_end.notna().sum()),
            f"Standardized to YYYY-MM-DD ({bad_e} unparseable value(s) set to null).",
        )
        df["_end_date"] = parsed_end
    else:
        df["_end_date"] = pd.NaT

    # 4. Duplicate Customer IDs (after date parsing so "keep_latest" uses start_date/end_date accurately)
    dup_ids_removed = 0
    if id_col and opts.dedup_customer_id != "none":
        non_null_id = df[id_col].notna()
        dup_id_count = int(df.loc[non_null_id, id_col].duplicated(keep=False).sum())
        if dup_id_count > 0:
            if opts.dedup_customer_id == "keep_latest":
                sort_cols = []
                if end_col:
                    sort_cols.append("_end_date")
                if start_col:
                    sort_cols.append("_start_date")
                if sort_cols:
                    df["_orig_idx"] = np.arange(len(df))
                    df = df.sort_values(by=sort_cols + ["_orig_idx"], ascending=True, na_position="first")
                    keep_flag = "last"
                else:
                    keep_flag = "last"
            else:
                keep_flag = "first"

            is_dup_id = df[id_col].notna() & df[id_col].duplicated(keep=keep_flag)
            dup_ids_removed = int(is_dup_id.sum())
            if dup_ids_removed > 0:
                _capture_flagged(
                    df[is_dup_id].drop(columns=["_orig_idx"], errors="ignore"),
                    f"Duplicate Customer ID ({opts.dedup_customer_id})",
                )
                df = df[~is_dup_id].copy()
                _log_step(
                    steps,
                    f"Deduplicate {id_col}",
                    dup_ids_removed,
                    f"Applied policy '{opts.dedup_customer_id}' to retain one record per customer.",
                )
            if "_orig_idx" in df.columns:
                df = df.sort_values("_orig_idx").drop(columns=["_orig_idx"])
            df = df.reset_index(drop=True)

    # 5. Validate start/end date order
    invalid_date_records = 0
    df["_data_issue"] = ""
    if start_col and end_col:
        bad_order = df["_start_date"].notna() & df["_end_date"].notna() & (df["_end_date"] < df["_start_date"])
        invalid_date_records = int(bad_order.sum())
        if invalid_date_records > 0:
            _capture_flagged(df[bad_order], "End date earlier than start date")
            if opts.invalid_date_policy == "drop":
                df = df[~bad_order].reset_index(drop=True)
                _log_step(
                    steps,
                    "Remove invalid date ranges",
                    invalid_date_records,
                    "Dropped records where end date preceded start date.",
                )
            else:
                df.loc[bad_order, "_end_date"] = pd.NaT
                df.loc[bad_order, "_data_issue"] = "end_before_start"
                _log_step(
                    steps,
                    "Flag invalid date ranges",
                    invalid_date_records,
                    "Cleared end date where it preceded start date and flagged rows.",
                )

    # 6. Resolve observation date (as_of_date)
    as_of_ts = _resolve_as_of_date(
        df["_start_date"] if start_col else None,
        df["_end_date"] if end_col else None,
        opts.as_of_date,
    )

    # 7. Resolve churn status
    churn_source = "none"
    unrec_status_removed = 0
    status_date_conflicts = 0

    if churn_col:
        churn_source = "status_column"
        parsed_status = df[churn_col].map(normalize_status_token)
        unrec_mask = parsed_status.isna()
        unrec_count = int(unrec_mask.sum())
        if unrec_count > 0:
            _capture_flagged(df[unrec_mask], "Missing or unrecognized churn status")
            if opts.drop_unrecognized_status:
                df = df[~unrec_mask].reset_index(drop=True)
                parsed_status = parsed_status[~unrec_mask].reset_index(drop=True)
                unrec_status_removed = unrec_count
                _log_step(
                    steps,
                    "Remove unrecognized churn status",
                    unrec_status_removed,
                    f"Removed rows with unparseable/missing values in '{churn_col}'.",
                )
            else:
                # Keep rows flagged with unknown status excluded via NaN boolean
                _log_step(
                    steps,
                    "Flag unrecognized churn status",
                    unrec_count,
                    f"Kept rows flagged as invalid in '{churn_col}'.",
                )
        df["_is_churned"] = parsed_status.astype("boolean")

        # Cross-check with end_date
        if end_col and as_of_ts is not None:
            conflict = (df["_is_churned"] == False) & df["_end_date"].notna() & (df["_end_date"] <= as_of_ts)  # noqa: E712
            status_date_conflicts = int(conflict.sum())
            if status_date_conflicts > 0:
                df.loc[conflict, "_data_issue"] = (
                    df.loc[conflict, "_data_issue"].astype(str) + ";active_with_end_date"
                ).str.strip(";")
                _log_step(
                    steps,
                    "Flag status/date mismatch",
                    status_date_conflicts,
                    "Rows marked Active despite having a past end date (kept status column as primary).",
                )
    elif end_col:
        churn_source = "end_date"
        if as_of_ts is not None:
            df["_is_churned"] = (df["_end_date"].notna() & (df["_end_date"] <= as_of_ts)).astype("boolean")
        else:
            df["_is_churned"] = df["_end_date"].notna().astype("boolean")
        _log_step(
            steps,
            "Derive churn status from end date",
            int(df["_is_churned"].sum()),
            "Marked customers with a populated end date (<= observation date) as Churned.",
        )
    else:
        df["_is_churned"] = pd.Series(pd.NA, index=df.index, dtype="boolean")

    # 8. Clean mapped numeric fields (revenue, usage, support_tickets, tenure)
    negative_metric_records = 0
    for key in ("monthly_revenue", "total_revenue", "usage", "support_tickets", "tenure"):
        col = mapping.get(key)
        if not col or col not in df.columns:
            continue
        num_s = _clean_numeric_series(df[col])
        neg_mask = num_s < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            negative_metric_records += neg_count
            _capture_flagged(df[neg_mask], f"Negative value in {col}")
            if opts.drop_negative_metrics and key in ("tenure", "monthly_revenue", "total_revenue"):
                num_s = num_s.mask(neg_mask, np.nan)
                _log_step(
                    steps,
                    f"Nullify negative values ({col})",
                    neg_count,
                    f"Replaced {neg_count} negative entry/entries with null to protect averages.",
                )
        df[col] = num_s

    # 9. Missing value imputation for non-core columns
    missing_cat_filled = 0
    if opts.fill_missing_categorical == "Unknown":
        for col in df.columns:
            if col.startswith("_") or col in excluded_text_cols or col == churn_col:
                continue
            s = df[col]
            if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
                continue
            if s.dropna().nunique() > 40:
                continue
            miss_n = int(s.isna().sum())
            if miss_n > 0:
                df[col] = s.fillna("Unknown")
                missing_cat_filled += miss_n
        if missing_cat_filled > 0:
            _log_step(
                steps,
                "Fill missing categorical values",
                missing_cat_filled,
                "Filled blanks in grouping columns with 'Unknown' so totals reconcile.",
            )

    missing_num_filled = 0
    if opts.fill_missing_numeric == "median":
        for key in ("monthly_revenue", "usage", "support_tickets"):
            col = mapping.get(key)
            if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                miss_n = int(df[col].isna().sum())
                if miss_n > 0 and df[col].notna().any():
                    med = float(df[col].median())
                    df[col] = df[col].fillna(med)
                    missing_num_filled += miss_n
        if missing_num_filled > 0:
            _log_step(
                steps,
                "Impute missing numeric metrics",
                missing_num_filled,
                "Filled missing numeric cells with column median.",
            )

    # 10. Compute standardized tenure in months
    tenure_source = "none"
    if tenure_col and tenure_col in df.columns:
        tenure_source = "tenure_column"
        t_vals = pd.to_numeric(df[tenure_col], errors="coerce")
        if opts.tenure_unit == "days":
            t_vals = t_vals / 30.4375
        elif opts.tenure_unit == "years":
            t_vals = t_vals * 12.0
        df["_tenure_months"] = t_vals.where(t_vals >= 0, np.nan)
        _log_step(
            steps,
            "Standardize tenure column",
            int(df["_tenure_months"].notna().sum()),
            f"Converted '{tenure_col}' ({opts.tenure_unit}) to months.",
        )
    elif start_col and as_of_ts is not None:
        tenure_source = "computed_from_dates"
        eff_end = df["_end_date"].where(
            (df["_is_churned"] == True) & df["_end_date"].notna() & (df["_end_date"] <= as_of_ts),  # noqa: E712
            as_of_ts,
        )
        # If churned without end_date, tenure cannot be reliably estimated as of today
        unknown_churn_end = (df["_is_churned"] == True) & df["_end_date"].isna()  # noqa: E712
        diff_days = (eff_end - df["_start_date"]).dt.days
        months = (diff_days / 30.4375).where((diff_days >= 0) & (~unknown_churn_end), np.nan)
        df["_tenure_months"] = months.round(2)
        _log_step(
            steps,
            "Calculate customer tenure",
            int(df["_tenure_months"].notna().sum()),
            f"Computed months between start date and end date (or {as_of_ts.date()} for active accounts).",
        )
    else:
        df["_tenure_months"] = np.nan

    df["_tenure_band"] = _assign_tenure_band(df["_tenure_months"])
    df["_signup_month"] = (
        df["_start_date"].dt.to_period("M").astype(str).where(df["_start_date"].notna(), np.nan)
    )
    df["_churn_month"] = (
        df["_end_date"].dt.to_period("M").astype(str).where(
            (df["_is_churned"] == True) & df["_end_date"].notna(), np.nan  # noqa: E712
        )
    )

    if id_col:
        df["_customer_key"] = df[id_col].astype(str).where(df[id_col].notna(), pd.Series([f"row_{i}" for i in range(len(df))], index=df.index))
    else:
        df["_customer_key"] = [f"row_{i}" for i in range(len(df))]

    flagged_rows = int((df["_data_issue"].astype(str) != "").sum())
    invalid_preview = (
        pd.concat(flagged_preview_parts, ignore_index=True).head(100)
        if flagged_preview_parts
        else pd.DataFrame()
    )

    summary = CleaningSummary(
        original_rows=orig_rows,
        cleaned_rows=len(df),
        removed_rows=orig_rows - len(df),
        flagged_rows=flagged_rows,
        exact_duplicates_removed=exact_dups_removed,
        duplicate_ids_removed=dup_ids_removed,
        unrecognized_status_removed=unrec_status_removed,
        invalid_date_records=invalid_date_records,
        negative_metric_records=negative_metric_records,
        categories_standardized=cats_standardized,
        missing_cat_filled=missing_cat_filled,
        missing_num_filled=missing_num_filled,
        status_date_conflicts=status_date_conflicts,
        as_of_date=as_of_ts,
        churn_source=churn_source,
        tenure_source=tenure_source,
        steps=steps,
        invalid_records_preview=invalid_preview,
    )
    return df, summary
