from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.data_cleaner import TENURE_BAND_ORDER


@dataclass
class CohortResult:
    available: bool
    mode: str = "unavailable"  # "monthly_matrix" | "signup_summary" | "unavailable"
    reason: str = ""
    retention_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)  # percentages 0..100
    counts_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)  # active counts
    cohort_sizes: pd.Series = field(default_factory=pd.Series)
    avg_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    signup_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    comparison_horizon: Optional[int] = None
    best_cohort: Optional[Dict[str, object]] = None
    worst_cohort: Optional[Dict[str, object]] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class SegmentDimension:
    key: str
    label: str
    column: str
    kind: str  # "categorical" | "tenure" | "numeric_bucket"
    is_derived: bool = False


def compute_cohort_analysis(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    as_of_date: Optional[pd.Timestamp] = None,
    max_offsets: int = 12,
    min_cohort_size: int = 10,
) -> CohortResult:
    if df.empty or "_start_date" not in df.columns or df["_start_date"].dropna().empty:
        return CohortResult(
            available=False,
            mode="unavailable",
            reason="Cohort analysis requires a valid Subscription Start Date column.",
        )

    valid = df[df["_start_date"].notna() & df["_is_churned"].notna()].copy()
    if valid.empty:
        return CohortResult(
            available=False,
            mode="unavailable",
            reason="No rows contain both a valid start date and recognizable churn status.",
        )

    valid["_cohort_p"] = valid["_start_date"].dt.to_period("M")
    cohort_sizes_p = valid.groupby("_cohort_p").size().sort_index()

    has_end_dates = (
        mapping.get("end_date") is not None
        and "_end_date" in valid.columns
        and valid.loc[valid["_is_churned"] == True, "_end_date"].notna().any()  # noqa: E712
    )
    has_churned_tenure = (
        "_tenure_months" in valid.columns
        and valid.loc[valid["_is_churned"] == True, "_tenure_months"].notna().any()  # noqa: E712
    )

    if not has_end_dates and not has_churned_tenure:
        # Fallback: cohort signup summary with eventual churn rate
        rows = []
        for cp, sub in valid.groupby("_cohort_p", sort=True):
            n = int(len(sub))
            chn = int(sub["_is_churned"].astype(bool).sum())
            act = n - chn
            rows.append(
                {
                    "Cohort": str(cp),
                    "Cohort Size": n,
                    "Active": act,
                    "Churned": chn,
                    "Retention Rate (%)": round(act / n * 100.0, 1) if n > 0 else np.nan,
                    "Churn Rate (%)": round(chn / n * 100.0, 1) if n > 0 else np.nan,
                }
            )
        summary_df = pd.DataFrame(rows)
        eligible = summary_df[summary_df["Cohort Size"] >= min_cohort_size]
        best = worst = None
        if not eligible.empty and len(eligible) >= 2:
            b = eligible.loc[eligible["Retention Rate (%)"].idxmax()]
            w = eligible.loc[eligible["Retention Rate (%)"].idxmin()]
            best = {"cohort": str(b["Cohort"]), "size": int(b["Cohort Size"]), "retention": float(b["Retention Rate (%)"]), "horizon": None}
            worst = {"cohort": str(w["Cohort"]), "size": int(w["Cohort Size"]), "retention": float(w["Retention Rate (%)"]), "horizon": None}
        return CohortResult(
            available=True,
            mode="signup_summary",
            reason=(
                "Month-by-month retention curves require either a Churn / End Date or Tenure column. "
                "Showing eventual retention and churn rates by signup month instead."
            ),
            signup_summary=summary_df,
            best_cohort=best,
            worst_cohort=worst,
        )

    notes: List[str] = []
    if has_end_dates:
        # Compute month offset between start month and churn month
        end_p = valid["_end_date"].dt.to_period("M")
        valid["_churn_offset"] = np.where(
            (valid["_is_churned"] == True) & end_p.notna(),  # noqa: E712
            (end_p.astype("int64") - valid["_cohort_p"].astype("int64")),
            np.nan,
        )
        # Rows marked churned without an end date cannot be placed in a churn month
        missing_churn_dt = int(((valid["_is_churned"] == True) & end_p.isna()).sum())  # noqa: E712
        if missing_churn_dt > 0:
            notes.append(
                f"{missing_churn_dt:,} churned record(s) have no end date and are excluded from month-offset cohort retention."
            )
            valid = valid[~((valid["_is_churned"] == True) & end_p.isna())].copy()  # noqa: E712
            cohort_sizes_p = valid.groupby("_cohort_p").size().sort_index()
    else:
        valid["_churn_offset"] = np.where(
            (valid["_is_churned"] == True) & valid["_tenure_months"].notna(),  # noqa: E712
            np.floor(valid["_tenure_months"].astype(float)),
            np.nan,
        )
        notes.append("Churn month offsets were estimated from the Tenure column because End Date is not mapped.")

    max_ref_candidates = [valid["_start_date"].max()]
    if has_end_dates and valid["_end_date"].notna().any():
        max_ref_candidates.append(valid["_end_date"].max())
    if as_of_date is not None:
        max_ref_candidates.append(as_of_date)
    as_of_period = max(max_ref_candidates).to_period("M")

    all_cohorts = sorted(cohort_sizes_p.index.tolist())
    max_span = int(max((as_of_period - cp).n for cp in all_cohorts)) if all_cohorts else 0
    horizon_cap = max(1, min(max_offsets, max_span))
    offsets = list(range(0, horizon_cap + 1))

    ret_data: Dict[str, List[float]] = {}
    cnt_data: Dict[str, List[float]] = {}
    col_labels = [f"M{k}" for k in offsets]

    for cp in all_cohorts:
        sub = valid[valid["_cohort_p"] == cp]
        n = len(sub)
        if n == 0:
            continue
        observable_max = int((as_of_period - cp).n)
        ret_row: List[float] = []
        cnt_row: List[float] = []
        churn_offsets = sub["_churn_offset"].to_numpy(dtype=float)

        for k in offsets:
            if k > observable_max:
                ret_row.append(np.nan)
                cnt_row.append(np.nan)
                continue
            if k == 0:
                retained = n
            else:
                # Customer churned prior to month offset k is no longer active at start of month k
                churned_before_k = np.sum(~np.isnan(churn_offsets) & (churn_offsets < k))
                retained = int(max(n - churned_before_k, 0))
            cnt_row.append(float(retained))
            ret_row.append(round(retained / n * 100.0, 1))

        ret_data[str(cp)] = ret_row
        cnt_data[str(cp)] = cnt_row

    ret_matrix = pd.DataFrame.from_dict(ret_data, orient="index", columns=col_labels)
    cnt_matrix = pd.DataFrame.from_dict(cnt_data, orient="index", columns=col_labels)
    cohort_sizes = pd.Series({str(cp): int(cohort_sizes_p[cp]) for cp in all_cohorts}, name="Cohort Size")

    # Weighted average retention curve across observable cohorts
    curve_rows = []
    for k, lbl in enumerate(col_labels):
        obs_mask = ret_matrix[lbl].notna()
        if not obs_mask.any():
            continue
        obs_cohorts = ret_matrix.index[obs_mask]
        tot_retained = float(cnt_matrix.loc[obs_cohorts, lbl].sum())
        tot_size = float(cohort_sizes.loc[obs_cohorts].sum())
        curve_rows.append(
            {
                "Month Offset": k,
                "Label": lbl,
                "Retention Rate (%)": round(tot_retained / tot_size * 100.0, 1) if tot_size > 0 else np.nan,
                "Observed Cohorts": int(len(obs_cohorts)),
                "Customers in Base": int(tot_size),
            }
        )
    avg_curve = pd.DataFrame(curve_rows)

    # Fair best/worst cohort comparison at a common milestone (prefer M6, then M3, then largest with >= 3 cohorts)
    best = worst = None
    chosen_h: Optional[int] = None
    eligible_idx = cohort_sizes[cohort_sizes >= min_cohort_size].index
    if len(eligible_idx) >= 2:
        preferred = [6, 3, 12, 2, 1]
        candidates = preferred + [k for k in reversed(offsets) if k >= 1 and k not in preferred]
        for h in candidates:
            lbl = f"M{h}"
            if lbl not in ret_matrix.columns:
                continue
            vals = ret_matrix.loc[eligible_idx, lbl].dropna()
            if len(vals) >= 3:
                chosen_h = h
                break
        if chosen_h is None:
            for h in range(1, horizon_cap + 1):
                lbl = f"M{h}"
                vals = ret_matrix.loc[eligible_idx, lbl].dropna()
                if len(vals) >= 2:
                    chosen_h = h
                    break
        if chosen_h is not None:
            lbl = f"M{chosen_h}"
            vals = ret_matrix.loc[eligible_idx, lbl].dropna()
            best_c = str(vals.idxmax())
            worst_c = str(vals.idxmin())
            best = {
                "cohort": best_c,
                "size": int(cohort_sizes.loc[best_c]),
                "retention": float(vals.loc[best_c]),
                "horizon": chosen_h,
            }
            worst = {
                "cohort": worst_c,
                "size": int(cohort_sizes.loc[worst_c]),
                "retention": float(vals.loc[worst_c]),
                "horizon": chosen_h,
            }

    return CohortResult(
        available=True,
        mode="monthly_matrix",
        retention_matrix=ret_matrix,
        counts_matrix=cnt_matrix,
        cohort_sizes=cohort_sizes,
        avg_curve=avg_curve,
        comparison_horizon=chosen_h,
        best_cohort=best,
        worst_cohort=worst,
        notes=notes,
    )


def _bucket_numeric_series(series: pd.Series, q: int = 4) -> Optional[pd.Series]:
    nums = pd.to_numeric(series, errors="coerce")
    valid = nums.dropna()
    if valid.nunique() < 3 or len(valid) < 20:
        return None
    try:
        binned = pd.qcut(valid, q=min(q, int(valid.nunique())), duplicates="drop")
    except ValueError:
        return None
    labels = []
    for iv in binned.cat.categories:
        lo, hi = float(iv.left), float(iv.right)
        if abs(lo) < 0.05:
            lo = 0.0
        if abs(hi) < 0.05:
            hi = 0.0
        if abs(lo - round(lo)) < 1e-6 and abs(hi - round(hi)) < 1e-6:
            labels.append(f"{int(round(lo))}–{int(round(hi))}")
        else:
            labels.append(f"{lo:.1f}–{hi:.1f}")
    renamed = binned.cat.rename_categories(labels).astype("object")
    out = pd.Series(np.nan, index=series.index, dtype="object")
    out.loc[valid.index] = renamed
    return out


def discover_segment_dimensions(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
) -> List[SegmentDimension]:
    """Identify all meaningful segmentation dimensions present in the uploaded dataset."""
    dims: List[SegmentDimension] = []
    seen_cols: set[str] = set()

    role_labels = [
        ("subscription_type", "Subscription Plan"),
        ("billing_cycle", "Billing Cycle"),
        ("payment_method", "Payment Method"),
        ("region", "Region / Country"),
        ("demographic", "Demographic"),
    ]
    for key, label in role_labels:
        col = mapping.get(key)
        if col and col in df.columns and df[col].dropna().nunique() >= 2:
            dims.append(SegmentDimension(key=key, label=label, column=col, kind="categorical"))
            seen_cols.add(col)

    if "_tenure_band" in df.columns and df["_tenure_band"].dropna().nunique() >= 2:
        dims.append(
            SegmentDimension(
                key="tenure_band",
                label="Customer Tenure Band",
                column="_tenure_band",
                kind="tenure",
                is_derived=True,
            )
        )
        seen_cols.add("_tenure_band")

    # Numeric behavior/charge buckets if available
    numeric_roles = [
        ("usage", "Usage Level"),
        ("support_tickets", "Support Ticket Volume"),
        ("monthly_revenue", "Monthly Revenue Tier"),
    ]
    for key, label in numeric_roles:
        col = mapping.get(key)
        if col and col in df.columns and pd.to_numeric(df[col], errors="coerce").dropna().nunique() >= 3:
            dims.append(
                SegmentDimension(
                    key=f"{key}_bucket",
                    label=label,
                    column=col,
                    kind="numeric_bucket",
                    is_derived=True,
                )
            )

    # Extra unmapped low-cardinality categorical columns
    excluded = {
        c for k, c in mapping.items()
        if c and k in ("customer_id", "churn_status", "start_date", "end_date", "tenure", "monthly_revenue", "total_revenue", "usage", "support_tickets")
    }
    for col in df.columns:
        if col.startswith("_") or col in seen_cols or col in excluded:
            continue
        s = df[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            nunq = s.dropna().nunique()
            if 2 <= nunq <= 20:
                dims.append(
                    SegmentDimension(
                        key=f"extra_{col}",
                        label=col.replace("_", " ").strip().title(),
                        column=col,
                        kind="categorical",
                    )
                )
                seen_cols.add(col)
    return dims


def compute_segment_breakdown(
    df: pd.DataFrame,
    dimension: SegmentDimension,
    mapping: Dict[str, Optional[str]],
    min_sample: int = 20,
) -> pd.DataFrame:
    if df.empty or dimension.column not in df.columns:
        return pd.DataFrame()

    work = df[df["_is_churned"].notna()].copy()
    if work.empty:
        return pd.DataFrame()

    if dimension.kind == "numeric_bucket":
        seg_s = _bucket_numeric_series(work[dimension.column], q=4)
        if seg_s is None:
            return pd.DataFrame()
        work["_seg"] = seg_s
    else:
        work["_seg"] = work[dimension.column].astype("object")

    work = work[work["_seg"].notna()].copy()
    if work.empty:
        return pd.DataFrame()

    total_cust = len(work)
    total_churned = int(work["_is_churned"].astype(bool).sum())
    baseline_rate = (total_churned / total_cust * 100.0) if total_cust > 0 else 0.0

    mrr_col = mapping.get("monthly_revenue")
    has_mrr = bool(mrr_col and mrr_col in work.columns and pd.to_numeric(work[mrr_col], errors="coerce").notna().any())
    has_tenure = "_tenure_months" in work.columns and work["_tenure_months"].notna().any()

    rows = []
    for seg_val, sub in work.groupby("_seg", sort=False, observed=True):
        n = int(len(sub))
        chn = int(sub["_is_churned"].astype(bool).sum())
        act = n - chn
        c_rate = (chn / n * 100.0) if n > 0 else np.nan
        r_rate = (100.0 - c_rate) if not np.isnan(c_rate) else np.nan
        row: Dict[str, object] = {
            "Segment": str(seg_val),
            "Customers": n,
            "Active": act,
            "Churned": chn,
            "Churn Rate (%)": round(c_rate, 1),
            "Retention Rate (%)": round(r_rate, 1),
            "Customer Share (%)": round(n / total_cust * 100.0, 1) if total_cust > 0 else 0.0,
            "Churn Share (%)": round(chn / total_churned * 100.0, 1) if total_churned > 0 else 0.0,
            "vs Avg (pp)": round(c_rate - baseline_rate, 1),
            "Small Sample": n < min_sample,
        }
        if has_tenure:
            t_vals = sub["_tenure_months"].dropna()
            row["Avg Tenure (mo)"] = round(float(t_vals.mean()), 1) if not t_vals.empty else np.nan
        if has_mrr:
            rev_all = pd.to_numeric(sub[mrr_col], errors="coerce")
            rev_chn = pd.to_numeric(sub.loc[sub["_is_churned"] == True, mrr_col], errors="coerce")  # noqa: E712
            row["Avg Monthly Rev"] = round(float(rev_all.mean()), 2) if rev_all.notna().any() else np.nan
            row["Lost MRR"] = round(float(rev_chn.sum()), 2) if rev_chn.notna().any() else 0.0
        rows.append(row)

    out = pd.DataFrame(rows)
    if dimension.kind == "tenure":
        order_map = {lbl: i for i, lbl in enumerate(TENURE_BAND_ORDER)}
        out["_ord"] = out["Segment"].map(order_map).fillna(99)
        out = out.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    else:
        out = out.sort_values("Churn Rate (%)", ascending=False).reset_index(drop=True)
    return out


def compute_all_segment_breakdowns(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    min_sample: int = 20,
) -> List[Tuple[SegmentDimension, pd.DataFrame]]:
    results = []
    for dim in discover_segment_dimensions(df, mapping):
        tbl = compute_segment_breakdown(df, dim, mapping, min_sample=min_sample)
        if not tbl.empty and len(tbl) >= 2:
            results.append((dim, tbl))
    return results
