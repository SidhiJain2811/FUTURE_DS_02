from __future__ import annotations

from typing import Optional

import numpy as np

CURRENCY_SYMBOLS = {
    "USD ($)": "$",
    "INR (₹)": "₹",
    "EUR (€)": "€",
    "GBP (£)": "£",
}


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(np.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def fmt_int(value: Optional[float]) -> str:
    if _is_missing(value):
        return "—"
    return f"{int(round(float(value))):,}"


def fmt_pct(value: Optional[float], decimals: int = 1) -> str:
    if _is_missing(value):
        return "—"
    return f"{float(value):.{decimals}f}%"


def fmt_months(value: Optional[float], decimals: int = 1) -> str:
    if _is_missing(value):
        return "—"
    return f"{float(value):.{decimals}f} mo"


def fmt_currency(value: Optional[float], symbol: str = "$", compact: bool = False) -> str:
    if _is_missing(value):
        return "—"
    num = float(value)
    sign = "-" if num < 0 else ""
    num = abs(num)
    if compact:
        if num >= 1_000_000_000:
            return f"{sign}{symbol}{num / 1_000_000_000:.2f}B"
        if num >= 1_000_000:
            return f"{sign}{symbol}{num / 1_000_000:.2f}M"
        if num >= 10_000:
            return f"{sign}{symbol}{num / 1_000:.1f}K"
    return f"{sign}{symbol}{num:,.2f}" if num < 1_000 else f"{sign}{symbol}{num:,.0f}"


def fmt_signed_pp(value: Optional[float], decimals: int = 1) -> str:
    if _is_missing(value):
        return "—"
    num = float(value)
    prefix = "+" if num > 0 else ""
    return f"{prefix}{num:.{decimals}f} pp"


def fmt_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"
