from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ChurnKPIs:
    total_customers: int = 0
    active_customers: int = 0
    churned_customers: int = 0
    unknown_status_customers: int = 0
    churn_rate: Optional[float] = None
    retention_rate: Optional[float] = None
    avg_tenure_months: Optional[float] = None
    median_tenure_months: Optional[float] = None
    avg_tenure_active: Optional[float] = None
    avg_tenure_churned: Optional[float] = None
    avg_monthly_churn_rate: Optional[float] = None
    avg_monthly_retention_rate: Optional[float] = None
    has_revenue: bool = False
    arpu: Optional[float] = None
    mrr_at_risk_lost: Optional[float] = None
    active_mrr: Optional[float] = None
    estimated_ltv: Optional[float] = None
    ltv_method: str = ""
    observed_avg_total_revenue: Optional[float] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class MonthlyTrendResult:
    table: pd.DataFrame
    mode: str  # "period_logo" | "signup_cohort" | "unavailable"
    reason: str = ""
    peak_churn_month: Optional[str] = None
    peak_churn_rate: Optional[float] = None
    best_retention_month: Optional[str] = None
    best_retention_rate: Optional[float] = None


@dataclass
class LifetimeResult:
    available: bool
    reason: str = ""
    summary_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    trends_by_month: pd.DataFrame = field(default_factory=pd.DataFrame)
    has_monthly_revenue: bool = False
    has_total_revenue: bool = False
    arpu: Optional[float] = None
    estimated_ltv_churn: Optional[float] = None
    estimated_ltv_tenure: Optional[float] = None
    observed_churned_revenue: Optional[float] = None
    observed_active_revenue: Optional[float] = None
    revenue_note: str = ""


def _safe_div_pct(num: float, den: float) -> Optional[float]:
    if den is None or den <= 0:
        return None
    return float(num / den * 100.0)


def get_filterable_columns(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> List[str]:
    """Return user-friendly categorical columns suitable for dashboard filters."""
    candidates: List[str] = []
    preferred_keys = ("subscription_type", "billing_cycle", "payment_method", "region", "demographic")
    for key in preferred_keys:
        col = mapping.get(key)
        if col and col in df.columns and df[col].dropna().nunique() >= 2:
            candidates.append(col)

    excluded = {
        c for k, c in mapping.items()
        if c and k in ("customer_id", "churn_status", "start_date", "end_date", "monthly_revenue", "total_revenue", "usage", "support_tickets", "tenure")
    }
    for col in df.columns:
        if col.startswith("_") or col in candidates or col in excluded:
            continue
        s = df[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            nunq = s.dropna().nunique()
            if 2 <= nunq <= 15:
                candidates.append(col)
    return candidates[:6]


def get_date_bounds(df: pd.DataFrame) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    if "_start_date" not in df.columns or df["_start_date"].dropna().empty:
        return None, None
    return (
        pd.Timestamp(df["_start_date"].min()).normalize(),
        pd.Timestamp(df["_start_date"].max()).normalize(),
    )


def apply_filters(
    df: pd.DataFrame,
    date_range: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    cat_filters: Optional[Dict[str, List[str]]] = None,
    tenure_bands: Optional[List[str]] = None,
) -> pd.DataFrame:
    out = df
    if date_range and "_start_date" in out.columns:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask = out["_start_date"].notna() & (out["_start_date"] >= start_d) & (out["_start_date"] <= end_d)
        out = out[mask]
    if cat_filters:
        for col, selected in cat_filters.items():
            if col in out.columns and selected:
                out = out[out[col].astype(str).isin(selected)]
    if tenure_bands and "_tenure_band" in out.columns:
        out = out[out["_tenure_band"].astype(str).isin(tenure_bands)]
    return out.copy()


def compute_monthly_trends(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    as_of_date: Optional[pd.Timestamp] = None,
) -> MonthlyTrendResult:
    if df.empty or "_start_date" not in df.columns or df["_start_date"].dropna().empty:
        return MonthlyTrendResult(
            table=pd.DataFrame(),
            mode="unavailable",
            reason="Map a valid Subscription Start Date column to view monthly churn and retention trends.",
        )

    valid = df[df["_start_date"].notna() & df["_is_churned"].notna()].copy()
    if valid.empty:
        return MonthlyTrendResult(
            table=pd.DataFrame(),
            mode="unavailable",
            reason="No rows contain both a valid start date and recognizable churn status.",
        )

    has_end_dates = (
        mapping.get("end_date") is not None
        and "_end_date" in valid.columns
        and valid.loc[valid["_is_churned"] == True, "_end_date"].notna().any()  # noqa: E712
    )

    if has_end_dates:
        # True period-based SaaS logo churn & retention
        min_date = valid["_start_date"].min()
        max_candidates = [valid["_start_date"].max()]
        if valid["_end_date"].notna().any():
            max_candidates.append(valid["_end_date"].max())
        if as_of_date is not None:
            max_candidates.append(as_of_date)
        max_date = max(max_candidates)

        months = pd.period_range(min_date.to_period("M"), max_date.to_period("M"), freq="M")
        start_periods = valid["_start_date"].dt.to_period("M")
        end_periods = valid["_end_date"].dt.to_period("M")
        is_churned = valid["_is_churned"].astype(bool)

        rows = []
        for p in months:
            started_before = start_periods < p
            churned_before = is_churned & end_periods.notna() & (end_periods < p)
            starting = int((started_before & (~churned_before)).sum())
            new_cust = int((start_periods == p).sum())
            churned_in_m = int((is_churned & (end_periods == p)).sum())
            ending = starting + new_cust - churned_in_m

            churn_rate = _safe_div_pct(churned_in_m, starting) if starting > 0 else None
            retention_rate = (100.0 - churn_rate) if churn_rate is not None else None

            rows.append(
                {
                    "Month": str(p),
                    "Starting Customers": starting,
                    "New Customers": new_cust,
                    "Churned Customers": churned_in_m,
                    "Ending Customers": max(ending, 0),
                    "Net Change": new_cust - churned_in_m,
                    "Churn Rate (%)": round(churn_rate, 2) if churn_rate is not None else np.nan,
                    "Retention Rate (%)": round(retention_rate, 2) if retention_rate is not None else np.nan,
                }
            )

        tbl = pd.DataFrame(rows)
        # Pick peak churn & best retention among months with a meaningful base (>= 10 customers)
        eligible = tbl[(tbl["Starting Customers"] >= 10) & tbl["Churn Rate (%)"].notna()]
        if eligible.empty:
            eligible = tbl[tbl["Churn Rate (%)"].notna()]
        peak_m = peak_r = best_m = best_r = None
        if not eligible.empty:
            peak_row = eligible.loc[eligible["Churn Rate (%)"].idxmax()]
            best_row = eligible.loc[eligible["Retention Rate (%)"].idxmax()]
            peak_m, peak_r = str(peak_row["Month"]), float(peak_row["Churn Rate (%)"])
            best_m, best_r = str(best_row["Month"]), float(best_row["Retention Rate (%)"])

        return MonthlyTrendResult(
            table=tbl,
            mode="period_logo",
            reason="",
            peak_churn_month=peak_m,
            peak_churn_rate=peak_r,
            best_retention_month=best_m,
            best_retention_rate=best_r,
        )

    # Fallback: no end_date mapped -> signup-month eventual churn rate
    valid["_m"] = valid["_start_date"].dt.to_period("M").astype(str)
    grp = (
        valid.groupby("_m", sort=True)["_is_churned"]
        .agg(
            New_Customers="count",
            Churned_Customers=lambda s: int(s.astype(bool).sum()),
        )
        .reset_index()
        .rename(columns={"_m": "Month", "New_Customers": "New Customers", "Churned_Customers": "Churned Customers"})
    )
    grp["Active Customers"] = grp["New Customers"] - grp["Churned Customers"]
    grp["Churn Rate (%)"] = (grp["Churned Customers"] / grp["New Customers"] * 100.0).round(2)
    grp["Retention Rate (%)"] = (100.0 - grp["Churn Rate (%)"]).round(2)

    eligible = grp[grp["New Customers"] >= 10]
    if eligible.empty:
        eligible = grp
    peak_m = peak_r = best_m = best_r = None
    if not eligible.empty:
        peak_row = eligible.loc[eligible["Churn Rate (%)"].idxmax()]
        best_row = eligible.loc[eligible["Retention Rate (%)"].idxmax()]
        peak_m, peak_r = str(peak_row["Month"]), float(peak_row["Churn Rate (%)"])
        best_m, best_r = str(best_row["Month"]), float(best_row["Retention Rate (%)"])

    return MonthlyTrendResult(
        table=grp,
        mode="signup_cohort",
        reason=(
            "No Churn / End Date column is available, so rates below show eventual churn and retention "
            "by signup month rather than calendar-month logo churn."
        ),
        peak_churn_month=peak_m,
        peak_churn_rate=peak_r,
        best_retention_month=best_m,
        best_retention_rate=best_r,
    )


def compute_kpis(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    monthly_result: Optional[MonthlyTrendResult] = None,
) -> ChurnKPIs:
    if df is None or df.empty:
        return ChurnKPIs(notes=["No records match the current selection."])

    notes: List[str] = []
    status_s = df["_is_churned"]
    known_mask = status_s.notna()
    unknown_count = int((~known_mask).sum())

    if mapping.get("customer_id") and mapping["customer_id"] in df.columns:
        id_col = mapping["customer_id"]
        # Count distinct customers among known-status rows
        known_df = df[known_mask]
        total = int(known_df["_customer_key"].nunique())
        churned = int(known_df.loc[known_df["_is_churned"] == True, "_customer_key"].nunique())  # noqa: E712
        active = max(total - churned, 0)
        if len(known_df) != total:
            notes.append(
                f"Dataset still has {len(known_df) - total:,} duplicate ID row(s); KPIs count unique IDs."
            )
    else:
        total = int(known_mask.sum())
        churned = int((status_s[known_mask] == True).sum())  # noqa: E712
        active = total - churned

    if unknown_count > 0:
        notes.append(f"{unknown_count:,} row(s) with missing/unrecognized churn status excluded from rate denominator.")

    churn_rate = _safe_div_pct(churned, total)
    retention_rate = (100.0 - churn_rate) if churn_rate is not None else None

    avg_tenure = med_tenure = avg_t_active = avg_t_churned = None
    if "_tenure_months" in df.columns and df["_tenure_months"].notna().any():
        t_valid = df.loc[known_mask, "_tenure_months"].dropna()
        if not t_valid.empty:
            avg_tenure = float(t_valid.mean())
            med_tenure = float(t_valid.median())
        t_act = df.loc[known_mask & (status_s == False), "_tenure_months"].dropna()  # noqa: E712
        t_chn = df.loc[known_mask & (status_s == True), "_tenure_months"].dropna()  # noqa: E712
        if not t_act.empty:
            avg_t_active = float(t_act.mean())
        if not t_chn.empty:
            avg_t_churned = float(t_chn.mean())
    else:
        notes.append("Tenure could not be computed (map Start Date or Tenure column).")

    avg_m_churn = avg_m_ret = None
    if monthly_result is not None and monthly_result.mode == "period_logo" and not monthly_result.table.empty:
        elig = monthly_result.table[
            (monthly_result.table["Starting Customers"] >= 10)
            & monthly_result.table["Churn Rate (%)"].notna()
        ]
        if elig.empty:
            elig = monthly_result.table[monthly_result.table["Churn Rate (%)"].notna()]
        if not elig.empty:
            avg_m_churn = float(elig["Churn Rate (%)"].mean())
            avg_m_ret = 100.0 - avg_m_churn

    # Conditional revenue metrics
    mrr_col = mapping.get("monthly_revenue")
    tot_rev_col = mapping.get("total_revenue")
    has_rev = bool(mrr_col and mrr_col in df.columns and pd.to_numeric(df[mrr_col], errors="coerce").notna().any())
    arpu = active_mrr = lost_mrr = est_ltv = obs_tot_rev = None
    ltv_method = ""

    if has_rev:
        rev_s = pd.to_numeric(df.loc[known_mask, mrr_col], errors="coerce")
        if rev_s.notna().any():
            arpu = float(rev_s.mean())
            act_rev = pd.to_numeric(df.loc[known_mask & (status_s == False), mrr_col], errors="coerce")  # noqa: E712
            chn_rev = pd.to_numeric(df.loc[known_mask & (status_s == True), mrr_col], errors="coerce")  # noqa: E712
            active_mrr = float(act_rev.sum()) if act_rev.notna().any() else 0.0
            lost_mrr = float(chn_rev.sum()) if chn_rev.notna().any() else 0.0
            if avg_m_churn is not None and avg_m_churn > 0:
                est_ltv = float(arpu / (avg_m_churn / 100.0))
                ltv_method = "ARPU / Avg Monthly Churn Rate"
            elif avg_tenure is not None and avg_tenure > 0:
                est_ltv = float(arpu * avg_tenure)
                ltv_method = "ARPU × Avg Customer Tenure (mo)"

    if tot_rev_col and tot_rev_col in df.columns:
        tr_s = pd.to_numeric(df.loc[known_mask, tot_rev_col], errors="coerce").dropna()
        if not tr_s.empty:
            obs_tot_rev = float(tr_s.mean())

    return ChurnKPIs(
        total_customers=total,
        active_customers=active,
        churned_customers=churned,
        unknown_status_customers=unknown_count,
        churn_rate=churn_rate,
        retention_rate=retention_rate,
        avg_tenure_months=avg_tenure,
        median_tenure_months=med_tenure,
        avg_tenure_active=avg_t_active,
        avg_tenure_churned=avg_t_churned,
        avg_monthly_churn_rate=avg_m_churn,
        avg_monthly_retention_rate=avg_m_ret,
        has_revenue=has_rev,
        arpu=arpu,
        mrr_at_risk_lost=lost_mrr,
        active_mrr=active_mrr,
        estimated_ltv=est_ltv,
        ltv_method=ltv_method,
        observed_avg_total_revenue=obs_tot_rev,
        notes=notes,
    )


def compute_lifetime_analysis(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    kpis: ChurnKPIs,
) -> LifetimeResult:
    if df.empty or "_tenure_months" not in df.columns or not df["_tenure_months"].notna().any():
        return LifetimeResult(
            available=False,
            reason="Customer lifetime requires either a Subscription Start Date or a numeric Tenure column.",
        )

    valid = df[df["_is_churned"].notna() & df["_tenure_months"].notna()].copy()
    if valid.empty:
        return LifetimeResult(
            available=False,
            reason="No rows contain both valid tenure and recognizable churn status.",
        )

    def _stats_row(label: str, series: pd.Series) -> Dict[str, object]:
        if series.empty:
            return {"Group": label, "Count": 0, "Mean (mo)": np.nan, "Median (mo)": np.nan, "P25 (mo)": np.nan, "P75 (mo)": np.nan, "P90 (mo)": np.nan, "Min (mo)": np.nan, "Max (mo)": np.nan}
        return {
            "Group": label,
            "Count": int(len(series)),
            "Mean (mo)": round(float(series.mean()), 2),
            "Median (mo)": round(float(series.median()), 2),
            "P25 (mo)": round(float(series.quantile(0.25)), 2),
            "P75 (mo)": round(float(series.quantile(0.75)), 2),
            "P90 (mo)": round(float(series.quantile(0.90)), 2),
            "Min (mo)": round(float(series.min()), 2),
            "Max (mo)": round(float(series.max()), 2),
        }

    stats_df = pd.DataFrame(
        [
            _stats_row("All Customers", valid["_tenure_months"]),
            _stats_row("Active Customers", valid.loc[valid["_is_churned"] == False, "_tenure_months"]),  # noqa: E712
            _stats_row("Churned Customers", valid.loc[valid["_is_churned"] == True, "_tenure_months"]),  # noqa: E712
        ]
    )

    trends_df = pd.DataFrame()
    if "_signup_month" in valid.columns and valid["_signup_month"].notna().any():
        grp = valid[valid["_signup_month"].notna()].groupby("_signup_month", sort=True)
        trend_rows = []
        for month, sub in grp:
            act_t = sub.loc[sub["_is_churned"] == False, "_tenure_months"]  # noqa: E712
            chn_t = sub.loc[sub["_is_churned"] == True, "_tenure_months"]  # noqa: E712
            trend_rows.append(
                {
                    "Signup Month": str(month),
                    "Customers": int(len(sub)),
                    "Avg Tenure (mo)": round(float(sub["_tenure_months"].mean()), 2),
                    "Median Tenure (mo)": round(float(sub["_tenure_months"].median()), 2),
                    "Active Avg (mo)": round(float(act_t.mean()), 2) if not act_t.empty else np.nan,
                    "Churned Avg (mo)": round(float(chn_t.mean()), 2) if not chn_t.empty else np.nan,
                }
            )
        trends_df = pd.DataFrame(trend_rows)

    mrr_col = mapping.get("monthly_revenue")
    tot_col = mapping.get("total_revenue")
    has_mrr = bool(mrr_col and mrr_col in valid.columns and pd.to_numeric(valid[mrr_col], errors="coerce").notna().any())
    has_tot = bool(tot_col and tot_col in valid.columns and pd.to_numeric(valid[tot_col], errors="coerce").notna().any())

    est_ltv_churn = est_ltv_tenure = arpu = obs_chn_rev = obs_act_rev = None
    rev_note = ""

    if has_mrr:
        rev_s = pd.to_numeric(valid[mrr_col], errors="coerce")
        if rev_s.notna().any():
            arpu = float(rev_s.mean())
            if kpis.avg_monthly_churn_rate is not None and kpis.avg_monthly_churn_rate > 0:
                est_ltv_churn = float(arpu / (kpis.avg_monthly_churn_rate / 100.0))
            if kpis.avg_tenure_months is not None and kpis.avg_tenure_months > 0:
                est_ltv_tenure = float(arpu * kpis.avg_tenure_months)
            if not has_tot:
                chn_mask = valid["_is_churned"] == True  # noqa: E712
                act_mask = valid["_is_churned"] == False  # noqa: E712
                obs_chn_rev = float((rev_s[chn_mask] * valid.loc[chn_mask, "_tenure_months"]).mean()) if chn_mask.any() else None
                obs_act_rev = float((rev_s[act_mask] * valid.loc[act_mask, "_tenure_months"]).mean()) if act_mask.any() else None
    if has_tot:
        tr_s = pd.to_numeric(valid[tot_col], errors="coerce")
        chn_tr = tr_s[valid["_is_churned"] == True].dropna()  # noqa: E712
        act_tr = tr_s[valid["_is_churned"] == False].dropna()  # noqa: E712
        obs_chn_rev = float(chn_tr.mean()) if not chn_tr.empty else obs_chn_rev
        obs_act_rev = float(act_tr.mean()) if not act_tr.empty else obs_act_rev

    if not has_mrr and not has_tot:
        rev_note = (
            "Revenue-based Customer Lifetime Value (LTV) is not calculated because no monthly or total "
            "revenue column is mapped in this dataset."
        )
    elif has_mrr and est_ltv_churn is not None:
        rev_note = (
            "LTV (steady-state estimate) = ARPU ÷ Avg Monthly Churn Rate. "
            "Assumes flat churn across customer life and excludes gross margin; treat as a directional benchmark."
        )
    elif has_mrr:
        rev_note = (
            "True period monthly churn is unavailable, so LTV is estimated as ARPU × Avg Observed Tenure."
        )

    return LifetimeResult(
        available=True,
        summary_stats=stats_df,
        trends_by_month=trends_df,
        has_monthly_revenue=has_mrr,
        has_total_revenue=has_tot,
        arpu=arpu,
        estimated_ltv_churn=est_ltv_churn,
        estimated_ltv_tenure=est_ltv_tenure,
        observed_churned_revenue=obs_chn_rev,
        observed_active_revenue=obs_act_rev,
        revenue_note=rev_note,
    )
