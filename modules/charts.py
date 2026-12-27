from __future__ import annotations

import io
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Restrained, editorial analytics palette
PRIMARY = "#1D4ED8"
PRIMARY_SOFT = "#93C5FD"
GOOD = "#15803D"
GOOD_LIGHT = "#DCFCE7"
BAD = "#B91C1C"
BAD_LIGHT = "#FEE2E2"
AMBER = "#B45309"
SLATE = "#64748B"
INK = "#171A1F"
MUTED = "#66707D"
GRID = "#E7E9E4"
BG = "#FFFFFF"

_BASE_LAYOUT = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", color=INK, size=12),
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    margin=dict(l=44, r=24, t=44, b=42),
    hoverlabel=dict(bgcolor="#171A1F", font_size=12, font_color="#FFFFFF"),
    xaxis=dict(showgrid=False, linecolor=GRID, tickcolor=GRID, title_font=dict(size=12, color=MUTED)),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, tickcolor=GRID, title_font=dict(size=12, color=MUTED)),
)


def _apply_layout(fig: go.Figure, title: str = "", height: int = 340, **extra) -> go.Figure:
    layout = dict(_BASE_LAYOUT)
    layout.update(extra)
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=14, color=INK)) if title else None,
        height=height,
        **layout,
    )
    return fig


def plot_monthly_rate_trend(
    trend_df: pd.DataFrame,
    metric_col: str,
    title: str,
    color: str = BAD,
    y_suffix: str = "%",
    height: int = 330,
) -> go.Figure:
    plot_df = trend_df.dropna(subset=[metric_col]).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["Month"],
            y=plot_df[metric_col],
            mode="lines+markers",
            line=dict(color=color, width=2.4),
            marker=dict(size=6, color=color, line=dict(color="#FFFFFF", width=1.2)),
            fill="tozeroy",
            fillcolor="rgba(185, 28, 28, 0.06)" if color == BAD else "rgba(21, 128, 61, 0.07)",
            hovertemplate="<b>%{x}</b><br>" + metric_col + ": %{y:.2f}%<extra></extra>",
        )
    )
    if not plot_df.empty:
        avg_val = float(plot_df[metric_col].mean())
        fig.add_hline(
            y=avg_val,
            line_dash="dot",
            line_color=SLATE,
            line_width=1.4,
            annotation_text=f"Avg {avg_val:.1f}%",
            annotation_position="top left",
            annotation_font=dict(size=11, color=SLATE),
        )
    _apply_layout(
        fig,
        title=title,
        height=height,
        yaxis=dict(gridcolor=GRID, ticksuffix=y_suffix, rangemode="tozero" if color == BAD else "normal"),
        xaxis=dict(showgrid=False, linecolor=GRID, tickangle=-30 if len(plot_df) > 12 else 0),
    )
    return fig


def plot_customer_flow(trend_df: pd.DataFrame, height: int = 330) -> go.Figure:
    fig = go.Figure()
    if "New Customers" in trend_df.columns:
        fig.add_trace(
            go.Bar(
                x=trend_df["Month"],
                y=trend_df["New Customers"],
                name="New Customers",
                marker_color=PRIMARY,
                hovertemplate="<b>%{x}</b><br>New: %{y:,}<extra></extra>",
            )
        )
    if "Churned Customers" in trend_df.columns:
        fig.add_trace(
            go.Bar(
                x=trend_df["Month"],
                y=-trend_df["Churned Customers"] if "Starting Customers" in trend_df.columns else trend_df["Churned Customers"],
                name="Churned Customers",
                marker_color=BAD,
                customdata=trend_df["Churned Customers"],
                hovertemplate="<b>%{x}</b><br>Churned: %{customdata:,}<extra></extra>",
            )
        )
    _apply_layout(
        fig,
        title="Monthly Customer Additions vs. Churn",
        height=height,
        barmode="relative" if "Starting Customers" in trend_df.columns else "group",
        margin=dict(l=48, r=24, t=54, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        xaxis=dict(showgrid=False, linecolor=GRID, tickangle=-30 if len(trend_df) > 12 else 0),
    )
    return fig


def plot_segment_churn(
    seg_df: pd.DataFrame,
    title: str,
    baseline_rate: Optional[float] = None,
    height: int = 330,
) -> go.Figure:
    # Keep natural order for tenure bands; sort lowest-to-highest for horizontal bar readability
    plot_df = seg_df.copy()
    colors = []
    for _, row in plot_df.iterrows():
        if row.get("Small Sample", False):
            colors.append("#CBD5E1")
        elif baseline_rate is not None and row["Churn Rate (%)"] >= baseline_rate + 4:
            colors.append(BAD)
        elif baseline_rate is not None and row["Churn Rate (%)"] <= baseline_rate - 4:
            colors.append(GOOD)
        else:
            colors.append(PRIMARY)

    text_labels = [
        f"{r['Churn Rate (%)']:.1f}% (n={int(r['Customers']):,})" + ("*" if r.get("Small Sample", False) else "")
        for _, r in plot_df.iterrows()
    ]
    fig = go.Figure(
        go.Bar(
            y=plot_df["Segment"].astype(str),
            x=plot_df["Churn Rate (%)"],
            orientation="h",
            marker_color=colors,
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([plot_df["Customers"], plot_df["Churned"], plot_df["Retention Rate (%)"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Churn Rate: %{x:.1f}%<br>"
                "Retention Rate: %{customdata[2]:.1f}%<br>"
                "Churned: %{customdata[1]:,} / %{customdata[0]:,}<extra></extra>"
            ),
        )
    )
    if baseline_rate is not None:
        fig.add_vline(
            x=baseline_rate,
            line_dash="dot",
            line_color=SLATE,
            line_width=1.5,
            annotation_text=f"Overall {baseline_rate:.1f}%",
            annotation_position="top",
            annotation_font=dict(size=11, color=SLATE),
        )
    max_x = float(plot_df["Churn Rate (%)"].max()) if not plot_df.empty else 50.0
    _apply_layout(
        fig,
        title=title,
        height=max(height, 68 + 38 * len(plot_df)),
        margin=dict(l=20, r=92, t=46, b=36),
        xaxis=dict(gridcolor=GRID, ticksuffix="%", range=[0, min(108, max(max_x * 1.28, 15))]),
        yaxis=dict(autorange="reversed", showgrid=False, linecolor=GRID, automargin=True),
    )
    return fig


def plot_cohort_heatmap(
    retention_matrix: pd.DataFrame,
    cohort_sizes: Optional[pd.Series] = None,
    height: int = 440,
) -> go.Figure:
    z = retention_matrix.to_numpy(dtype=float)
    y_labels = [
        f"{idx} (n={int(cohort_sizes.loc[idx]):,})" if (cohort_sizes is not None and idx in cohort_sizes.index) else str(idx)
        for idx in retention_matrix.index
    ]
    x_labels = list(retention_matrix.columns)
    text_mat = np.where(np.isnan(z), "", np.char.mod("%.0f%%", z))

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=11),
            colorscale=[
                [0.0, "#FEF2F2"],
                [0.25, "#FECACA"],
                [0.5, "#DBEAFE"],
                [0.75, "#60A5FA"],
                [1.0, "#1D4ED8"],
            ],
            zmin=0,
            zmax=100,
            colorbar=dict(title="Retention %", ticksuffix="%", thickness=14),
            hovertemplate="Cohort: <b>%{y}</b><br>Offset: %{x}<br>Retained: %{z:.1f}%<extra></extra>",
        )
    )
    _apply_layout(
        fig,
        title="Cohort Retention Matrix (% of Signup Cohort Still Active)",
        height=max(height, 175 + 28 * len(y_labels)),
        margin=dict(l=20, r=28, t=96, b=32),
        xaxis=dict(side="top", showgrid=False, title=dict(text="Months Since Signup", standoff=10)),
        yaxis=dict(autorange="reversed", showgrid=False, automargin=True),
    )
    fig.update_layout(title=dict(text="Cohort Retention Matrix (% of Signup Cohort Still Active)", x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=14, color=INK)))
    return fig


def plot_avg_cohort_curve(avg_curve: pd.DataFrame, height: int = 300) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=avg_curve["Label"],
            y=avg_curve["Retention Rate (%)"],
            mode="lines+markers+text",
            text=[f"{v:.0f}%" for v in avg_curve["Retention Rate (%)"]],
            textposition="top center",
            textfont=dict(size=10, color=INK),
            line=dict(color=PRIMARY, width=2.5),
            marker=dict(size=7, color=PRIMARY, line=dict(color="#FFFFFF", width=1.4)),
            customdata=np.stack([avg_curve["Observed Cohorts"], avg_curve["Customers in Base"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Weighted Retention: %{y:.1f}%<br>"
                "Observed Cohorts: %{customdata[0]}<br>Customer Base: %{customdata[1]:,}<extra></extra>"
            ),
        )
    )
    _apply_layout(
        fig,
        title="Weighted Average Retention Curve",
        height=height,
        yaxis=dict(gridcolor=GRID, ticksuffix="%", range=[0, 112]),
        xaxis=dict(showgrid=False, linecolor=GRID, title="Months Since Signup"),
    )
    return fig


def plot_tenure_distribution(df: pd.DataFrame, height: int = 330) -> go.Figure:
    valid = df[df["_tenure_months"].notna() & df["_is_churned"].notna()]
    act = valid.loc[valid["_is_churned"] == False, "_tenure_months"]  # noqa: E712
    chn = valid.loc[valid["_is_churned"] == True, "_tenure_months"]  # noqa: E712
    fig = go.Figure()
    if not act.empty:
        fig.add_trace(
            go.Histogram(
                x=act,
                name="Active",
                marker_color=GOOD,
                opacity=0.70,
                nbinsx=24,
                hovertemplate="Tenure: %{x} mo<br>Active: %{y:,}<extra></extra>",
            )
        )
    if not chn.empty:
        fig.add_trace(
            go.Histogram(
                x=chn,
                name="Churned",
                marker_color=BAD,
                opacity=0.72,
                nbinsx=24,
                hovertemplate="Tenure: %{x} mo<br>Churned: %{y:,}<extra></extra>",
            )
        )
    _apply_layout(
        fig,
        title="Customer Lifetime Distribution (Months)",
        height=height,
        barmode="overlay",
        margin=dict(l=48, r=24, t=54, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        xaxis=dict(showgrid=False, linecolor=GRID, title="Tenure (months)"),
        yaxis=dict(gridcolor=GRID, title="Customers"),
    )
    return fig


def plot_lifetime_by_group(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    height: int = 340,
) -> go.Figure:
    valid = df[df["_tenure_months"].notna() & df[group_col].notna()].copy()
    grp = (
        valid.groupby(group_col, sort=False)["_tenure_months"]
        .agg(Count="count", Mean="mean", Median="median")
        .reset_index()
        .sort_values("Mean", ascending=False)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grp[group_col].astype(str),
            y=grp["Mean"].round(1),
            name="Avg Tenure (mo)",
            marker_color=PRIMARY,
            text=[f"{v:.1f}" for v in grp["Mean"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Avg: %{y:.1f} mo<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=grp[group_col].astype(str),
            y=grp["Median"].round(1),
            name="Median Tenure (mo)",
            marker_color=PRIMARY_SOFT,
            hovertemplate="<b>%{x}</b><br>Median: %{y:.1f} mo<extra></extra>",
        )
    )
    _apply_layout(
        fig,
        title=title,
        height=height,
        barmode="group",
        margin=dict(l=48, r=24, t=54, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
        yaxis=dict(gridcolor=GRID, title="Months", rangemode="tozero"),
        xaxis=dict(showgrid=False, linecolor=GRID),
    )
    return fig


def plot_lifetime_trend(trends_df: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trends_df["Signup Month"],
            y=trends_df["Avg Tenure (mo)"],
            mode="lines+markers",
            name="All Customers (Avg)",
            line=dict(color=PRIMARY, width=2.3),
            marker=dict(size=6),
            hovertemplate="<b>%{x}</b><br>Avg Tenure: %{y:.1f} mo<extra></extra>",
        )
    )
    if trends_df["Churned Avg (mo)"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=trends_df["Signup Month"],
                y=trends_df["Churned Avg (mo)"],
                mode="lines+markers",
                name="Churned Only (Avg)",
                line=dict(color=BAD, width=1.9, dash="dash"),
                marker=dict(size=5),
                hovertemplate="<b>%{x}</b><br>Churned Avg: %{y:.1f} mo<extra></extra>",
            )
        )
    _apply_layout(
        fig,
        title="Average Tenure by Signup Month",
        height=height,
        margin=dict(l=48, r=24, t=54, b=78),
        legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="left", x=0),
        yaxis=dict(gridcolor=GRID, title="Months", rangemode="tozero"),
        xaxis=dict(showgrid=False, linecolor=GRID, tickangle=-30 if len(trends_df) > 12 else 0),
    )
    return fig


# ---------------------------------------------------------------------------
# Matplotlib PNG generators (for PDF report embedding & reliable PNG downloads)
# ---------------------------------------------------------------------------

def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def mpl_monthly_churn_png(trend_df: pd.DataFrame, title: str = "Monthly Churn Rate (%)") -> Optional[bytes]:
    plot_df = trend_df.dropna(subset=["Churn Rate (%)"]).copy()
    if plot_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(plot_df))
    y = plot_df["Churn Rate (%)"].to_numpy(dtype=float)
    ax.plot(x, y, color=BAD, linewidth=2.1, marker="o", markersize=4.5)
    ax.fill_between(x, y, 0, color=BAD, alpha=0.07)
    avg = float(np.mean(y))
    ax.axhline(avg, color=SLATE, linestyle="--", linewidth=1.1, label=f"Avg {avg:.1f}%")
    step = max(1, len(plot_df) // 10)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(plot_df["Month"].iloc[::step], rotation=28, ha="right", fontsize=8, color=MUTED)
    ax.set_ylabel("Churn Rate (%)", fontsize=8.5, color=MUTED)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_ylim(bottom=0, top=max(float(y.max()) * 1.22, 5))
    return _fig_to_png_bytes(fig)


def mpl_monthly_retention_png(trend_df: pd.DataFrame, title: str = "Monthly Retention Rate (%)") -> Optional[bytes]:
    plot_df = trend_df.dropna(subset=["Retention Rate (%)"]).copy()
    if plot_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(plot_df))
    y = plot_df["Retention Rate (%)"].to_numpy(dtype=float)
    ax.plot(x, y, color=GOOD, linewidth=2.1, marker="o", markersize=4.5)
    ax.fill_between(x, y, max(0.0, float(y.min()) - 5), color=GOOD, alpha=0.07)
    step = max(1, len(plot_df) // 10)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(plot_df["Month"].iloc[::step], rotation=28, ha="right", fontsize=8, color=MUTED)
    ax.set_ylabel("Retention Rate (%)", fontsize=8.5, color=MUTED)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.set_ylim(max(0.0, float(y.min()) - 6), min(101.0, float(y.max()) + 4))
    return _fig_to_png_bytes(fig)


def mpl_segment_bar_png(
    seg_df: pd.DataFrame,
    title: str,
    baseline_rate: Optional[float] = None,
) -> Optional[bytes]:
    if seg_df.empty:
        return None
    plot_df = seg_df.head(10).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(7.0, max(2.7, 0.42 * len(plot_df) + 1.0)))
    y_pos = np.arange(len(plot_df))
    vals = plot_df["Churn Rate (%)"].to_numpy(dtype=float)
    colors = [
        "#CBD5E1" if r.get("Small Sample", False)
        else (BAD if (baseline_rate is not None and r["Churn Rate (%)"] >= baseline_rate + 4)
              else (GOOD if (baseline_rate is not None and r["Churn Rate (%)"] <= baseline_rate - 4) else PRIMARY))
        for _, r in plot_df.iterrows()
    ]
    bars = ax.barh(y_pos, vals, color=colors, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Segment"].astype(str), fontsize=8.5, color=INK)
    max_v = max(float(vals.max()), 10.0)
    for bar, (_, r) in zip(bars, plot_df.iterrows()):
        w = bar.get_width()
        ax.text(w + max_v * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% (n={int(r['Customers']):,})", va="center", fontsize=7.8, color=INK)
    if baseline_rate is not None:
        ax.axvline(baseline_rate, color=SLATE, linestyle="--", linewidth=1.1, label=f"Avg {baseline_rate:.1f}%")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(0, min(115, max_v * 1.32))
    ax.set_xlabel("Churn Rate (%)", fontsize=8.5, color=MUTED)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    return _fig_to_png_bytes(fig)


def mpl_cohort_heatmap_png(retention_matrix: pd.DataFrame, max_rows: int = 16) -> Optional[bytes]:
    if retention_matrix.empty:
        return None
    mat_df = retention_matrix.tail(max_rows)
    data = mat_df.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, max(3.0, 0.30 * len(mat_df) + 1.2)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "rd_cohort", ["#FEF2F2", "#FECACA", "#DBEAFE", "#60A5FA", "#1D4ED8"]
    )
    masked = np.ma.masked_invalid(data)
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(mat_df.columns)))
    ax.set_xticklabels(mat_df.columns, fontsize=8, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(mat_df.index)))
    ax.set_yticklabels(mat_df.index, fontsize=7.8, color=INK)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                txt_color = "#FFFFFF" if v >= 78 else INK
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=6.8, color=txt_color)
    ax.set_title("Cohort Retention Heatmap (% Active)", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=18)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.ax.tick_params(labelsize=7.5)
    return _fig_to_png_bytes(fig)


def mpl_tenure_hist_png(df: pd.DataFrame) -> Optional[bytes]:
    valid = df[df["_tenure_months"].notna() & df["_is_churned"].notna()]
    if valid.empty:
        return None
    act = valid.loc[valid["_is_churned"] == False, "_tenure_months"].to_numpy(dtype=float)  # noqa: E712
    chn = valid.loc[valid["_is_churned"] == True, "_tenure_months"].to_numpy(dtype=float)  # noqa: E712
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    bins = np.linspace(0, max(float(valid["_tenure_months"].max()), 1.0), 21)
    if len(act) > 0:
        ax.hist(act, bins=bins, alpha=0.68, color=GOOD, label=f"Active (n={len(act):,})")
    if len(chn) > 0:
        ax.hist(chn, bins=bins, alpha=0.68, color=BAD, label=f"Churned (n={len(chn):,})")
    ax.set_xlabel("Tenure (months)", fontsize=8.5, color=MUTED)
    ax.set_ylabel("Customers", fontsize=8.5, color=MUTED)
    ax.set_title("Customer Lifetime Distribution", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, fontsize=8)
    return _fig_to_png_bytes(fig)
