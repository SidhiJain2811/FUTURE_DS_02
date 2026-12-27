from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    description: str
    kind: str  # "id" | "date" | "status" | "numeric" | "categorical"
    aliases: Tuple[str, ...]
    priority: str = "optional"  # "core" | "recommended" | "optional"


FIELD_SPECS: Tuple[FieldSpec, ...] = (
    FieldSpec(
        key="customer_id",
        label="Customer ID",
        description="Unique identifier per customer account.",
        kind="id",
        aliases=(
            "customer_id", "customerid", "cust_id", "account_id", "acct_id",
            "accountid", "user_id", "userid", "subscriber_id", "client_id", "member_id",
        ),
        priority="recommended",
    ),
    FieldSpec(
        key="churn_status",
        label="Churn Status",
        description="Indicates whether the customer churned (Yes/No, 1/0, Active/Churned).",
        kind="status",
        aliases=(
            "churn", "churned", "is_churned", "churn_status", "churn_flag",
            "customer_status", "account_status", "subscription_status", "status",
            "cancelled", "canceled", "is_cancelled", "attrited", "exited", "retained",
        ),
        priority="core",
    ),
    FieldSpec(
        key="start_date",
        label="Subscription Start Date",
        description="Date the customer signed up or started their subscription.",
        kind="date",
        aliases=(
            "start_date", "subscription_start", "subscription_start_date", "signup_date",
            "sign_up_date", "join_date", "joined_on", "joined_date", "created_at",
            "onboarding_date", "contract_start", "activation_date", "start",
        ),
        priority="core",
    ),
    FieldSpec(
        key="end_date",
        label="Churn / End Date",
        description="Date the subscription ended or cancelled (blank for active accounts).",
        kind="date",
        aliases=(
            "end_date", "churn_date", "cancel_date", "cancellation_date", "canceled_at",
            "cancelled_at", "subscription_end", "subscription_end_date", "terminated_date",
            "contract_end", "left_date", "closed_date", "exit_date", "end",
        ),
        priority="recommended",
    ),
    FieldSpec(
        key="tenure",
        label="Tenure (numeric)",
        description="Length of customer relationship (usually months). Computed from dates if omitted.",
        kind="numeric",
        aliases=(
            "tenure", "tenure_months", "tenure_mo", "months_active", "customer_tenure",
            "lifetime_months", "account_age_months", "duration_months", "months_subscribed",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="subscription_type",
        label="Subscription Plan / Type",
        description="Plan tier or product package (e.g., Basic, Pro, Enterprise).",
        kind="categorical",
        aliases=(
            "subscription_type", "plan", "plan_type", "plan_name", "tier", "package",
            "product", "subscription_plan", "service_plan", "contract_tier",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="billing_cycle",
        label="Billing Cycle / Contract",
        description="Billing frequency or contract term (e.g., Monthly, Annual, Two year).",
        kind="categorical",
        aliases=(
            "billing_cycle", "billing_frequency", "contract", "contract_type",
            "payment_frequency", "billing_period", "term", "plan_interval", "renewal_cycle",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="payment_method",
        label="Payment Method",
        description="How the customer pays (e.g., Credit Card, Bank Transfer, UPI).",
        kind="categorical",
        aliases=(
            "payment_method", "payment_type", "pay_method", "autopay", "billing_method",
            "payment_mode", "card_type",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="monthly_revenue",
        label="Monthly Revenue / Charges",
        description="Recurring monthly fee (MRR) used for optional revenue & LTV metrics.",
        kind="numeric",
        aliases=(
            "monthly_revenue", "monthly_charges", "monthly_fee", "mrr", "monthly_price",
            "arpu", "subscription_fee", "recurring_revenue", "monthly_spend", "monthly_amount",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="total_revenue",
        label="Total Revenue / Charges",
        description="Cumulative revenue collected from the customer to date.",
        kind="numeric",
        aliases=(
            "total_revenue", "total_charges", "total_spend", "total_paid", "lifetime_revenue",
            "cumulative_revenue", "ltv_actual", "total_amount", "total_billed",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="usage",
        label="Service Usage Metric",
        description="Numeric usage indicator (e.g., monthly active days, logins, GB used).",
        kind="numeric",
        aliases=(
            "usage", "monthly_usage", "usage_score", "active_days", "sessions",
            "logins_per_month", "monthly_sessions", "usage_hours", "engagement_score",
            "avg_monthly_usage", "data_usage",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="support_tickets",
        label="Support Tickets",
        description="Number of customer support interactions or open tickets.",
        kind="numeric",
        aliases=(
            "support_tickets", "tickets", "num_tickets", "support_calls", "complaints",
            "support_cases", "ticket_count", "service_calls", "customer_support_calls",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="region",
        label="Region / Country",
        description="Geographic market or country for regional segmentation.",
        kind="categorical",
        aliases=(
            "region", "country", "location", "market", "geography", "state", "city", "area",
        ),
        priority="optional",
    ),
    FieldSpec(
        key="demographic",
        label="Demographic Attribute",
        description="Customer demographic column (e.g., age group, gender, company size).",
        kind="categorical",
        aliases=(
            "age_group", "gender", "company_size", "segment", "industry", "customer_type",
            "persona", "age_band", "senior_citizen", "demographic",
        ),
        priority="optional",
    ),
)

FIELD_SPEC_MAP: Dict[str, FieldSpec] = {spec.key: spec for spec in FIELD_SPECS}

CHURN_TRUE_TOKENS = {
    "yes", "y", "true", "1", "1.0", "churned", "churn", "cancelled", "canceled",
    "inactive", "lost", "closed", "terminated", "left", "attrited", "exited", "ended",
    "unsubscribed", "deactivated",
}

CHURN_FALSE_TOKENS = {
    "no", "n", "false", "0", "0.0", "active", "retained", "current", "open",
    "subscribed", "stayed", "live", "ongoing", "existing", "renewed", "not churned",
}


def _normalize_col(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
    return cleaned.strip("_")


def suggest_column_mapping(df: pd.DataFrame) -> Tuple[Dict[str, Optional[str]], Dict[str, str]]:
    """Return heuristic mapping {field_key: col_name_or_None} and match notes."""
    norm_to_col = {_normalize_col(c): c for c in df.columns}
    used_cols: set[str] = set()
    mapping: Dict[str, Optional[str]] = {}
    notes: Dict[str, str] = {}

    # Pass 1: exact normalized alias match
    for spec in FIELD_SPECS:
        matched: Optional[str] = None
        for alias in spec.aliases:
            if alias in norm_to_col and norm_to_col[alias] not in used_cols:
                matched = norm_to_col[alias]
                notes[spec.key] = "exact match"
                break
        if matched:
            used_cols.add(matched)
        mapping[spec.key] = matched

    # Pass 2: token / substring fallback for unmapped fields
    for spec in FIELD_SPECS:
        if mapping[spec.key] is not None:
            continue
        best_col: Optional[str] = None
        best_score = 0
        for norm_name, raw_col in norm_to_col.items():
            if raw_col in used_cols:
                continue
            for alias in spec.aliases:
                if len(alias) < 4:
                    continue
                if alias in norm_name:
                    score = len(alias)
                    if score > best_score:
                        # Avoid matching start_date to end_date or vice versa
                        if spec.key == "start_date" and "end" in norm_name and "start" not in norm_name:
                            continue
                        if spec.key == "end_date" and "start" in norm_name and "end" not in norm_name:
                            continue
                        best_score = score
                        best_col = raw_col
        if best_col is not None:
            mapping[spec.key] = best_col
            used_cols.add(best_col)
            notes[spec.key] = "partial match"

    # Guard against mapping a non-date column to dates if clearly numeric
    for date_key in ("start_date", "end_date"):
        col = mapping.get(date_key)
        if col and pd.api.types.is_numeric_dtype(df[col]):
            sample_vals = df[col].dropna()
            if len(sample_vals) > 0 and sample_vals.between(0, 1000).all():
                used_cols.discard(col)
                mapping[date_key] = None
                notes.pop(date_key, None)

    return mapping, notes


def normalize_status_token(val: object) -> Optional[bool]:
    if pd.isna(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        if np.isnan(val):
            return None
        if float(val) == 1.0:
            return True
        if float(val) == 0.0:
            return False
        return None
    text = re.sub(r"\s+", " ", str(val).strip().lower())
    if text in CHURN_TRUE_TOKENS:
        return True
    if text in CHURN_FALSE_TOKENS:
        return False
    return None


def parse_dates_series(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce").dt.tz_localize(None) if series.dt.tz is not None else series
    cleaned = series.copy()
    if pd.api.types.is_object_dtype(cleaned) or pd.api.types.is_string_dtype(cleaned):
        cleaned = cleaned.astype("string").str.strip()
        cleaned = cleaned.replace({"": pd.NA, "nat": pd.NA, "NaT": pd.NA, "none": pd.NA, "null": pd.NA})
    try:
        parsed = pd.to_datetime(cleaned, errors="coerce", dayfirst=dayfirst, format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(cleaned, errors="coerce", dayfirst=dayfirst)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def build_schema_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_rows = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        samples = s.dropna().astype(str).unique()[:3]
        rows.append(
            {
                "Column": col,
                "Detected Type": str(s.dtype),
                "Non-Null": int(len(df) - missing),
                "Missing": missing,
                "Missing %": round(missing / n_rows * 100, 1),
                "Unique Values": int(s.nunique(dropna=True)),
                "Sample Values": ", ".join(x[:24] for x in samples) if len(samples) else "—",
            }
        )
    return pd.DataFrame(rows)


def find_category_inconsistencies(df: pd.DataFrame, max_unique: int = 35) -> List[Dict[str, object]]:
    """Detect columns where values differ only by whitespace or letter casing."""
    issues = []
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        uniq = s.dropna().astype(str).unique()
        if len(uniq) == 0 or len(uniq) > max_unique:
            continue
        groups: Dict[str, List[str]] = {}
        for val in uniq:
            norm = re.sub(r"\s+", " ", val.strip()).lower()
            groups.setdefault(norm, []).append(val)
        variants = [vals for vals in groups.values() if len(vals) > 1]
        has_whitespace = any(v != v.strip() or "  " in v for v in uniq)
        if variants or has_whitespace:
            examples = []
            for grp in variants[:2]:
                examples.append(" / ".join(repr(x) for x in grp[:3]))
            if has_whitespace and not examples:
                ws_vals = [repr(v) for v in uniq if v != v.strip() or "  " in v][:2]
                examples.append(", ".join(ws_vals))
            issues.append(
                {
                    "column": col,
                    "variant_groups": len(variants),
                    "has_extra_whitespace": has_whitespace,
                    "examples": "; ".join(examples),
                }
            )
    return issues


@dataclass
class ValidationReport:
    can_analyze: bool
    blocking_errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicate_rows: int = 0
    duplicate_customer_ids: int = 0
    invalid_start_dates: int = 0
    invalid_end_dates: int = 0
    end_before_start: int = 0
    unrecognized_churn_values: List[str] = field(default_factory=list)
    unrecognized_churn_rows: int = 0
    negative_tenure_rows: int = 0
    negative_revenue_rows: int = 0
    status_date_conflicts: int = 0
    churned_without_end_date: int = 0
    category_inconsistencies: List[Dict[str, object]] = field(default_factory=list)


def validate_dataset(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    dayfirst: bool = False,
) -> ValidationReport:
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or df.empty:
        return ValidationReport(can_analyze=False, blocking_errors=["Dataset has no rows."])

    # Check duplicate mapping targets
    mapped_targets = [c for c in mapping.values() if c]
    if len(mapped_targets) != len(set(mapped_targets)):
        dups = sorted({c for c in mapped_targets if mapped_targets.count(c) > 1})
        errors.append(
            f"The same column is mapped to multiple analytical fields: {', '.join(dups)}. "
            "Each column should map to only one role."
        )

    # Check referenced columns exist
    missing_cols = [f"{k} -> {c}" for k, c in mapping.items() if c and c not in df.columns]
    if missing_cols:
        errors.append(f"Mapped columns not found in dataset: {', '.join(missing_cols)}.")

    churn_col = mapping.get("churn_status") if mapping.get("churn_status") in df.columns else None
    start_col = mapping.get("start_date") if mapping.get("start_date") in df.columns else None
    end_col = mapping.get("end_date") if mapping.get("end_date") in df.columns else None
    id_col = mapping.get("customer_id") if mapping.get("customer_id") in df.columns else None
    tenure_col = mapping.get("tenure") if mapping.get("tenure") in df.columns else None

    if not churn_col and not end_col:
        errors.append(
            "Cannot determine churn status: map either a Churn Status column "
            "or a Churn / End Date column."
        )

    if not start_col and not tenure_col:
        warnings.append(
            "Neither Subscription Start Date nor Tenure is mapped. Cohort analysis, monthly trends, "
            "and customer lifetime metrics will be unavailable."
        )
    elif start_col and not end_col and not tenure_col:
        warnings.append(
            "No Churn / End Date or Tenure column is mapped. Monthly period churn and time-series cohort "
            "curves will be replaced by signup-month churn rate."
        )

    if not id_col:
        warnings.append(
            "No Customer ID column is mapped. Each row will be treated as a separate customer account."
        )

    # Missing values table
    n = len(df)
    miss_rows = []
    for col in df.columns:
        m = int(df[col].isna().sum())
        if m > 0:
            miss_rows.append({"Column": col, "Missing Rows": m, "Missing %": round(m / n * 100, 1)})
    missing_df = pd.DataFrame(miss_rows).sort_values("Missing Rows", ascending=False) if miss_rows else pd.DataFrame(
        columns=["Column", "Missing Rows", "Missing %"]
    )
    if not missing_df.empty:
        total_missing_cells = int(missing_df["Missing Rows"].sum())
        warnings.append(f"Found {total_missing_cells:,} missing cell(s) across {len(missing_df)} column(s).")

    # Duplicates
    dup_rows = int(df.duplicated(keep="first").sum())
    if dup_rows > 0:
        warnings.append(f"Found {dup_rows:,} exact duplicate row(s).")

    dup_ids = 0
    if id_col:
        non_null_ids = df[id_col].dropna()
        dup_ids = int(non_null_ids.duplicated(keep="first").sum())
        if dup_ids > 0:
            warnings.append(
                f"Found {dup_ids:,} duplicate value(s) in '{id_col}'. Review deduplication settings before analysis."
            )

    # Date checks
    invalid_start = 0
    invalid_end = 0
    end_before_start = 0
    parsed_start = None
    parsed_end = None

    if start_col:
        raw_non_null = df[start_col].notna()
        parsed_start = parse_dates_series(df[start_col], dayfirst=dayfirst)
        invalid_start = int((raw_non_null & parsed_start.isna()).sum())
        if invalid_start > 0:
            warnings.append(f"{invalid_start:,} value(s) in '{start_col}' could not be parsed as dates.")
        if parsed_start.notna().sum() == 0:
            errors.append(f"Column '{start_col}' contains no valid dates. Check the mapping or day-first setting.")

    if end_col:
        raw_non_null = df[end_col].notna()
        parsed_end = parse_dates_series(df[end_col], dayfirst=dayfirst)
        invalid_end = int((raw_non_null & parsed_end.isna()).sum())
        if invalid_end > 0:
            warnings.append(f"{invalid_end:,} value(s) in '{end_col}' could not be parsed as dates.")

    if parsed_start is not None and parsed_end is not None:
        both = parsed_start.notna() & parsed_end.notna()
        end_before_start = int((both & (parsed_end < parsed_start)).sum())
        if end_before_start > 0:
            warnings.append(
                f"{end_before_start:,} record(s) have an end date earlier than the start date."
            )

    # Churn status checks
    unrec_vals: List[str] = []
    unrec_rows = 0
    status_date_conflicts = 0
    churned_without_end = 0

    if churn_col:
        norm_status = df[churn_col].map(normalize_status_token)
        bad_mask = df[churn_col].notna() & norm_status.isna()
        unrec_rows = int(bad_mask.sum())
        if unrec_rows > 0:
            unrec_vals = sorted(df.loc[bad_mask, churn_col].astype(str).unique().tolist())[:8]
            warnings.append(
                f"{unrec_rows:,} row(s) in '{churn_col}' have unrecognized status values: "
                f"{', '.join(repr(v) for v in unrec_vals)}."
            )
        if norm_status.notna().sum() == 0:
            errors.append(
                f"No recognizable churn values found in '{churn_col}' "
                "(expected values like Yes/No, 1/0, Churned/Active)."
            )
        if parsed_end is not None:
            status_date_conflicts = int(((norm_status == False) & parsed_end.notna()).sum())  # noqa: E712
            churned_without_end = int(((norm_status == True) & parsed_end.isna()).sum())  # noqa: E712
            if status_date_conflicts > 0:
                warnings.append(
                    f"{status_date_conflicts:,} row(s) are marked Active but have an end date populated."
                )
            if churned_without_end > 0:
                warnings.append(
                    f"{churned_without_end:,} churned row(s) have no end date; period churn curves will exclude them."
                )

    # Numeric checks
    neg_tenure = 0
    if tenure_col:
        t_num = pd.to_numeric(df[tenure_col], errors="coerce")
        non_num = int((df[tenure_col].notna() & t_num.isna()).sum())
        if non_num > 0:
            warnings.append(f"{non_num:,} non-numeric value(s) in '{tenure_col}'.")
        neg_tenure = int((t_num < 0).sum())
        if neg_tenure > 0:
            warnings.append(f"{neg_tenure:,} negative value(s) in '{tenure_col}'.")

    neg_rev = 0
    for rev_key in ("monthly_revenue", "total_revenue"):
        rev_col = mapping.get(rev_key)
        if rev_col and rev_col in df.columns:
            cleaned = (
                df[rev_col].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
                if not pd.api.types.is_numeric_dtype(df[rev_col])
                else df[rev_col]
            )
            r_num = pd.to_numeric(cleaned, errors="coerce")
            neg_count = int((r_num < 0).sum())
            neg_rev += neg_count
            if neg_count > 0:
                warnings.append(f"{neg_count:,} negative value(s) in '{rev_col}'.")

    cat_issues = find_category_inconsistencies(df)
    if cat_issues:
        warnings.append(
            f"Detected inconsistent casing or extra whitespace in {len(cat_issues)} text column(s)."
        )

    return ValidationReport(
        can_analyze=len(errors) == 0,
        blocking_errors=errors,
        warnings=warnings,
        missing_summary=missing_df,
        duplicate_rows=dup_rows,
        duplicate_customer_ids=dup_ids,
        invalid_start_dates=invalid_start,
        invalid_end_dates=invalid_end,
        end_before_start=end_before_start,
        unrecognized_churn_values=unrec_vals,
        unrecognized_churn_rows=unrec_rows,
        negative_tenure_rows=neg_tenure,
        negative_revenue_rows=neg_rev,
        status_date_conflicts=status_date_conflicts,
        churned_without_end_date=churned_without_end,
        category_inconsistencies=cat_issues,
    )
