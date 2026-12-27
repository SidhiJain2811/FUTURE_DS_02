from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd

from modules.churn_analysis import ChurnKPIs, LifetimeResult, MonthlyTrendResult
from modules.cohort_analysis import CohortResult, SegmentDimension


@dataclass
class Finding:
    category: str
    severity: str  # "high" | "medium" | "positive"
    title: str
    evidence: str
    action: str
    metric_tag: str
    confidence: str  # "High" | "Moderate" | "General"
    source: str = "data"  # "data" | "general"


def _tailor_action_for_dimension(dim_key: str, segment_name: str, lift_pp: float) -> str:
    if "billing" in dim_key:
        if any(tok in segment_name.lower() for tok in ("month", "m2m", "flex")):
            return (
                f"Test an annual-commitment incentive (for example, 1–2 months free or locked pricing) "
                f"for '{segment_name}' accounts approaching renewal month 2–3, where switching friction is still low."
            )
        return (
            f"Audit renewal reminders and pricing communication for the '{segment_name}' billing group, "
            f"which churns {lift_pp:.1f} pp above average."
        )
    if "payment" in dim_key:
        return (
            f"Review failed-payment recovery and dunning retries for '{segment_name}' customers; "
            f"offer a one-click switch to automated bank/card billing with a reminder nudge."
        )
    if "subscription" in dim_key:
        return (
            f"Run a focused retention review on the '{segment_name}' tier: check feature adoption, "
            f"onboarding completion, and perceived price-to-value versus lower-churn tiers."
        )
    if "tenure" in dim_key:
        if segment_name.startswith("0") or segment_name.startswith("4"):
            return (
                f"Prioritize structured onboarding during the '{segment_name}' window: confirm the first key value "
                f"milestone within week 1–2 and trigger check-in outreach before the first renewal."
            )
        return (
            f"Build mid-lifecycle renewal touchpoints for '{segment_name}' accounts—feature discovery notes "
            f"and usage summaries help prevent quiet drift before cancellation."
        )
    if "support" in dim_key:
        return (
            f"Track ticket resolution time and repeat-issue rate for the '{segment_name}' ticket tier; "
            f"flag accounts with recurring escalations for proactive human follow-up."
        )
    if "usage" in dim_key:
        return (
            f"Set up an early-warning alert for accounts falling into '{segment_name}' usage so customer success "
            f"can re-engage them with short setup guides or workflow tips before renewal."
        )
    if "region" in dim_key:
        return (
            f"Investigate local payment reliability, pricing parity, and support hours in '{segment_name}' "
            f"before running a blanket discount campaign."
        )
    return (
        f"Launch a targeted retention check-in for '{segment_name}' accounts and interview recent cancellations "
        f"from this group to pinpoint the primary exit driver."
    )


def generate_findings(
    kpis: ChurnKPIs,
    monthly: MonthlyTrendResult,
    cohorts: CohortResult,
    lifetime: LifetimeResult,
    segment_results: List[Tuple[SegmentDimension, pd.DataFrame]],
    min_sample: int = 20,
    currency_symbol: str = "$",
) -> Tuple[List[Finding], List[Finding]]:
    """Return (data_supported_findings, general_recommendations)."""
    findings: List[Finding] = []
    baseline = kpis.churn_rate

    if kpis.total_customers == 0 or baseline is None:
        return [], _general_recommendations(kpis, has_usage=False, has_end_date=False)

    # 1. Overall headline risk / retention framing
    if kpis.avg_monthly_churn_rate is not None:
        sev = "high" if kpis.avg_monthly_churn_rate >= 5.0 else ("medium" if kpis.avg_monthly_churn_rate >= 2.5 else "positive")
        findings.append(
            Finding(
                category="Baseline Rate",
                severity=sev,
                title=f"Average monthly logo churn is {kpis.avg_monthly_churn_rate:.2f}%",
                evidence=(
                    f"Across {kpis.total_customers:,} customers ({kpis.churned_customers:,} churned, "
                    f"{kpis.active_customers:,} active), overall cumulative churn is {baseline:.1f}% "
                    f"and average monthly retention is {kpis.avg_monthly_retention_rate:.2f}%."
                ),
                action=(
                    "Use this monthly baseline to size retention targets—even a 0.5 pp drop in monthly churn "
                    "compounds noticeably over a 12-month horizon."
                ),
                metric_tag=f"{kpis.avg_monthly_churn_rate:.2f}% / mo",
                confidence="High",
            )
        )

    # 2. Segment-level churn concentration (biggest excess-risk drivers)
    seg_candidates: List[Tuple[float, Finding]] = []
    best_segment_candidate: Optional[Tuple[float, Finding]] = None

    for dim, tbl in segment_results:
        eligible = tbl[~tbl["Small Sample"]].copy()
        if len(eligible) < 2:
            continue
        worst = eligible.loc[eligible["Churn Rate (%)"].idxmax()]
        best = eligible.loc[eligible["Churn Rate (%)"].idxmin()]

        lift = float(worst["vs Avg (pp)"])
        churn_share = float(worst["Churn Share (%)"])
        cust_n = int(worst["Customers"])
        conf = "High" if cust_n >= 100 else "Moderate"

        if lift >= 4.0 and int(worst["Churned"]) >= 5:
            rev_bit = ""
            if "Lost MRR" in worst and float(worst["Lost MRR"]) > 0:
                rev_bit = f" Accounts for {currency_symbol}{float(worst['Lost MRR']):,.0f} in lost monthly revenue."
            score = lift * (max(churn_share, 0.1) ** 0.5)
            sev = "high" if lift >= 10.0 else "medium"
            seg_candidates.append(
                (
                    score,
                    Finding(
                        category=dim.label,
                        severity=sev,
                        title=f"Elevated churn in {dim.label}: {worst['Segment']}",
                        evidence=(
                            f"'{worst['Segment']}' churns at {float(worst['Churn Rate (%)']):.1f}% "
                            f"(+{lift:.1f} pp vs. {baseline:.1f}% overall), covering {cust_n:,} customers "
                            f"and {churn_share:.1f}% of all churned accounts.{rev_bit}"
                        ),
                        action=_tailor_action_for_dimension(dim.key, str(worst["Segment"]), lift),
                        metric_tag=f"+{lift:.1f} pp",
                        confidence=conf,
                    ),
                )
            )

        best_gap = baseline - float(best["Churn Rate (%)"])
        if best_gap >= 5.0 and int(best["Customers"]) >= min_sample:
            cand = (
                best_gap,
                Finding(
                    category=f"Anchor Segment · {dim.label}",
                    severity="positive",
                    title=f"Strongest retention in {dim.label}: {best['Segment']}",
                    evidence=(
                        f"'{best['Segment']}' retains {float(best['Retention Rate (%)']):.1f}% of customers "
                        f"({float(best['Churn Rate (%)']):.1f}% churn, {best_gap:.1f} pp below average across "
                        f"{int(best['Customers']):,} accounts)."
                    ),
                    action=(
                        f"Study what differentiates '{best['Segment']}' customers—onboarding path, contract terms, "
                        f"or usage patterns—and test migrating look-alike accounts toward that profile."
                    ),
                    metric_tag=f"-{best_gap:.1f} pp churn",
                    confidence="High" if int(best["Customers"]) >= 100 else "Moderate",
                ),
            )
            if best_segment_candidate is None or best_gap > best_segment_candidate[0]:
                best_segment_candidate = cand

    seg_candidates.sort(key=lambda pair: pair[0], reverse=True)
    for _, item in seg_candidates[:4]:
        findings.append(item)

    if best_segment_candidate is not None:
        findings.append(best_segment_candidate[1])

    # 3. Monthly churn spike detection
    if monthly.mode == "period_logo" and not monthly.table.empty and monthly.peak_churn_month:
        elig = monthly.table[
            (monthly.table["Starting Customers"] >= 10) & monthly.table["Churn Rate (%)"].notna()
        ]
        if len(elig) >= 3:
            mean_m = float(elig["Churn Rate (%)"].mean())
            peak_r = float(monthly.peak_churn_rate or 0.0)
            if peak_r >= mean_m * 1.35 and (peak_r - mean_m) >= 1.0:
                peak_row = elig[elig["Month"] == monthly.peak_churn_month].iloc[0]
                findings.append(
                    Finding(
                        category="Timing & Trends",
                        severity="high" if peak_r >= mean_m * 1.6 else "medium",
                        title=f"Churn peaked in {monthly.peak_churn_month} ({peak_r:.1f}%)",
                        evidence=(
                            f"Monthly churn reached {peak_r:.1f}% in {monthly.peak_churn_month} "
                            f"({int(peak_row['Churned Customers']):,} churned out of "
                            f"{int(peak_row['Starting Customers']):,} starting customers), compared with a "
                            f"{mean_m:.1f}% period average."
                        ),
                        action=(
                            f"Check what changed in or right before {monthly.peak_churn_month}: pricing updates, "
                            f"outages, seasonal renewals, or marketing promos that brought lower-fit signups."
                        ),
                        metric_tag=monthly.peak_churn_month,
                        confidence="High",
                    )
                )

    # 4. Cohort drop-off & spread
    if cohorts.available and cohorts.mode == "monthly_matrix" and cohorts.best_cohort and cohorts.worst_cohort:
        h = cohorts.comparison_horizon
        gap = float(cohorts.best_cohort["retention"]) - float(cohorts.worst_cohort["retention"])
        if gap >= 8.0 and h is not None:
            findings.append(
                Finding(
                    category="Cohort Retention",
                    severity="medium" if gap < 18 else "high",
                    title=f"{gap:.1f} pp retention gap across signup cohorts at Month {h}",
                    evidence=(
                        f"Cohort {cohorts.best_cohort['cohort']} retained {cohorts.best_cohort['retention']:.1f}% "
                        f"at M{h} (n={cohorts.best_cohort['size']:,}), while {cohorts.worst_cohort['cohort']} "
                        f"retained {cohorts.worst_cohort['retention']:.1f}% (n={cohorts.worst_cohort['size']:,})."
                    ),
                    action=(
                        f"Compare acquisition channels, promotions, and product changes between "
                        f"{cohorts.best_cohort['cohort']} and {cohorts.worst_cohort['cohort']} to replicate what improved early stickiness."
                    ),
                    metric_tag=f"M{h} gap: {gap:.1f} pp",
                    confidence="Moderate",
                )
            )

    if cohorts.available and cohorts.mode == "monthly_matrix" and not cohorts.avg_curve.empty:
        c = cohorts.avg_curve.set_index("Month Offset")
        if 0 in c.index and 3 in c.index:
            drop_m3 = 100.0 - float(c.loc[3, "Retention Rate (%)"])
            if drop_m3 >= 15.0:
                findings.append(
                    Finding(
                        category="Early-Life Drop-Off",
                        severity="high" if drop_m3 >= 25.0 else "medium",
                        title=f"{drop_m3:.1f}% of customers churn within the first 3 months",
                        evidence=(
                            f"Weighted average cohort retention falls from 100.0% at signup to "
                            f"{float(c.loc[3, 'Retention Rate (%)']):.1f}% at Month 3 across "
                            f"{int(c.loc[3, 'Observed Cohorts'])} observable cohorts."
                        ),
                        action=(
                            "Front-load activation nudges, guided setup checklists, and day-14/day-45 check-ins—"
                            "improving Month-3 survival raises every downstream cohort curve."
                        ),
                        metric_tag=f"-{drop_m3:.1f}% by M3",
                        confidence="High",
                    )
                )

    # 5. Active vs Churned tenure gap
    if (
        lifetime.available
        and kpis.avg_tenure_active is not None
        and kpis.avg_tenure_churned is not None
        and kpis.avg_tenure_churned > 0
    ):
        if kpis.avg_tenure_active > kpis.avg_tenure_churned * 1.4:
            findings.append(
                Finding(
                    category="Customer Lifetime",
                    severity="medium",
                    title=f"Churned customers leave after {kpis.avg_tenure_churned:.1f} months on average",
                    evidence=(
                        f"Active customers average {kpis.avg_tenure_active:.1f} months of tenure, while "
                        f"churned accounts exit after {kpis.avg_tenure_churned:.1f} months."
                    ),
                    action=(
                        f"Schedule a proactive value review just before the {max(1.0, kpis.avg_tenure_churned - 1.5):.0f}-month "
                        f"mark—ahead of the typical cancellation point."
                    ),
                    metric_tag=f"{kpis.avg_tenure_churned:.1f} mo exit",
                    confidence="High",
                )
            )

    has_usage = any("usage" in d.key for d, _ in segment_results)
    has_end_date = monthly.mode == "period_logo"
    general = _general_recommendations(kpis, has_usage=has_usage, has_end_date=has_end_date)
    return findings, general


def _general_recommendations(
    kpis: ChurnKPIs,
    has_usage: bool,
    has_end_date: bool,
) -> List[Finding]:
    recs = [
        Finding(
            category="General Practice",
            severity="positive",
            title="Capture structured cancellation reasons at exit",
            evidence="Not derived from the uploaded dataset — applies across most subscription businesses.",
            action=(
                "Add a one-question exit survey (price, missing feature, low usage, switching, support, temporary pause) "
                "paired with a pause option so preventable cancellations can be quantified next quarter."
            ),
            metric_tag="Playbook",
            confidence="General",
            source="general",
        ),
        Finding(
            category="General Practice",
            severity="positive",
            title="Separate involuntary churn from voluntary cancellations",
            evidence="Not derived from the uploaded dataset — recommended data enhancement.",
            action=(
                "Log expired cards and failed payment retries separately from customer-initiated cancellations. "
                "Automated dunning emails and card-updater services typically recover involuntary churn without discounting."
            ),
            metric_tag="Playbook",
            confidence="General",
            source="general",
        ),
    ]
    if not has_usage:
        recs.append(
            Finding(
                category="Data Enrichment",
                severity="medium",
                title="Track product usage alongside subscription status",
                evidence="No service usage column was mapped in this dataset.",
                action=(
                    "Join monthly logins, active days, or core feature counts to customer IDs so churn risk can be "
                    "spotted weeks before cancellation rather than analyzed only after exit."
                ),
                metric_tag="Data Gap",
                confidence="General",
                source="general",
            )
        )
    if not has_end_date:
        recs.append(
            Finding(
                category="Data Enrichment",
                severity="medium",
                title="Record exact cancellation dates going forward",
                evidence="No Churn / End Date column was mapped in this dataset.",
                action=(
                    "Capture the exact subscription end or cancellation timestamp to unlock calendar-month logo churn, "
                    "seasonality checks, and accurate month-by-month cohort heatmaps."
                ),
                metric_tag="Data Gap",
                confidence="General",
                source="general",
            )
        )
    if not kpis.has_revenue:
        recs.append(
            Finding(
                category="Data Enrichment",
                severity="medium",
                title="Include monthly recurring charge for revenue-weighted churn",
                evidence="No monthly revenue column was mapped, so revenue churn and LTV were omitted.",
                action=(
                    "Adding MRR or monthly fee lets you separate low-value logo churn from high-value account loss "
                    "and prioritize retention budget by revenue at risk."
                ),
                metric_tag="Data Gap",
                confidence="General",
                source="general",
            )
        )
    return recs
