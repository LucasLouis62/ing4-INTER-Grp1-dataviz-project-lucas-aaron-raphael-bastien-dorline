"""Shared Matplotlib chart styling helpers following the brief's five visual gestures.

1. Title that asserts a data-driven claim (coherent with active filters)
2. Neutral grey (#BDBDBD) for context/baseline, accent (#C2410C) for the main message
3. Direct annotations / value labels on bars and key points
4. Decluttering: remove top/right spines, light background grid, clean typography
5. Explicit source, population, year(s), and exact respondent count (n = ...)
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.figure

GREY = "#BDBDBD"
GREY_DARK = "#6B7280"
ACCENT = "#C2410C"       # Burnt orange from the brief notebook
ACCENT_SOFT = "#F97316"  # Secondary warm accent when comparing 2+ highlighted series
INK = "#1A2331"
MUTED = "#4B5563"
GRID_COLOR = "#E5E7EB"


def declutter(ax: matplotlib.axes.Axes, grid_axis: str = "y") -> None:
    """Apply standard decluttering: drop top/right spines and add subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(colors=MUTED, labelsize=9.5)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8, linestyle="--", alpha=0.8)
        ax.set_axisbelow(True)


def set_claim_title(
    ax: matplotlib.axes.Axes,
    title: str,
    subtitle: str | None = None,
    fontsize: float = 12.0,
) -> None:
    """Place a left-aligned bold claim title (and optional muted subtitle)."""
    if subtitle:
        ax.set_title(
            title,
            loc="left",
            fontsize=fontsize,
            fontweight="bold",
            color=INK,
            pad=22,
        )
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            fontsize=9.2,
            color=MUTED,
            va="bottom",
            ha="left",
        )
    else:
        ax.set_title(
            title,
            loc="left",
            fontsize=fontsize,
            fontweight="bold",
            color=INK,
            pad=12,
        )


def add_source_footer(fig: matplotlib.figure.Figure, text: str, y: float = -0.02) -> None:
    """Add an explicit source, population, and sample-size caption at the bottom of a figure."""
    fig.text(0.01, y, text, fontsize=8.3, color="#6B7280", ha="left", va="top")
