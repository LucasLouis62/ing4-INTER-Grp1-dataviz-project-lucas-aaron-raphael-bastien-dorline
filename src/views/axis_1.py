"""Axis 1 Streamlit View — AI Adoption by Profile, Age, Degree & Developer Role.

Strict separation rule: UI layout, local controls, and Matplotlib rendering only.
All data transformations, aggregations, and claim titles live in `src/logic/axis_1.py`.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import logic
from src.charts import (
    ACCENT,
    ACCENT_SOFT,
    GREY,
    GREY_DARK,
    INK,
    MUTED,
    add_source_footer,
    declutter,
    set_claim_title,
)
from src.logic import axis_1 as ax1


def _plot_profile_comparison(
    dim_df: pd.DataFrame,
    metric: str,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Grouped bar chart comparing 2025 (grey) vs 2026 (accent) across a profile dimension."""
    categories = dim_df["category"].astype(str).tolist()
    n_cats = len(categories)
    fig_w = max(9.6, min(11.4, 1.35 * n_cats + 2.4))
    fig, ax = plt.subplots(figsize=(fig_w, 4.9))

    x = np.arange(n_cats)
    width = 0.35

    for idx, row in dim_df.iterrows():
        # 2025 bar
        if row["n_2025"] > 0 and pd.notna(row["rate_2025"]):
            val25 = float(row["rate_2025"]) * 100.0
            low25 = bool(row["low_sample_2025"])
            ax.bar(
                x[idx] - width / 2,
                val25,
                width=width * 0.90,
                color=GREY,
                alpha=0.45 if low25 else 0.92,
                hatch="///" if low25 else None,
                edgecolor=GREY_DARK if low25 else "none",
            )
            tag25 = " ⚠" if low25 else ""
            ax.text(
                x[idx] - width / 2,
                val25 + 1.3,
                f"{val25:.1f}%{tag25}\n(n={int(row['n_2025']):,})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=MUTED,
            )

        # 2026 bar
        if row["n_2026"] > 0 and pd.notna(row["rate_2026"]):
            val26 = float(row["rate_2026"]) * 100.0
            low26 = bool(row["low_sample_2026"])
            ax.bar(
                x[idx] + width / 2,
                val26,
                width=width * 0.90,
                color=ACCENT,
                alpha=0.45 if low26 else 0.94,
                hatch="///" if low26 else None,
                edgecolor=ACCENT if low26 else "none",
            )
            tag26 = " ⚠" if low26 else ""
            ax.text(
                x[idx] + width / 2,
                val26 + 1.3,
                f"{val26:.1f}%{tag26}\n(n={int(row['n_2026']):,})",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold" if not low26 else "normal",
                color=INK,
            )

            # Delta callout when both years are reliable and shift is notable
            if (
                not low26
                and not bool(row["low_sample_2025"])
                and pd.notna(row["delta_pp"])
                and abs(float(row["delta_pp"])) >= 2.0
            ):
                d_val = float(row["delta_pp"])
                badge_y = max(val26, float(row["rate_2025"]) * 100.0) + 10.5
                ax.text(
                    x[idx],
                    min(badge_y, 111.0),
                    f"{d_val:+.1f} pp",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    fontweight="bold",
                    color=ACCENT if d_val > 0 else GREY_DARK,
                )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="2025 Survey (baseline)"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="2026 Survey"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper right", fontsize=9.0)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.3, color=INK, rotation=12 if n_cats >= 7 else 0, ha="right" if n_cats >= 7 else "center")
    ax.set_ylim(0, 118)
    ylabel = "Share of respondents using AI (%)" if metric == ax1.METRIC_ADOPTION else "Share of AI users using AI daily (%)"
    ax.set_ylabel(ylabel, fontsize=9.6, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.3)
    declutter(ax, grid_axis="y")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.01)
    return fig


def _plot_role_dumbbell(
    role_df: pd.DataFrame,
    metric: str,
    overall_2026: float | None,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal 2025 -> 2026 dumbbell ranking across developer roles or curriculum tracks."""
    n_rows = len(role_df)
    fig_h = max(4.3, min(9.5, 0.42 * n_rows + 1.7))
    fig, ax = plt.subplots(figsize=(9.8, fig_h))

    y = np.arange(n_rows)

    if overall_2026 is not None:
        avg_pct = overall_2026 * 100.0
        ax.axvline(avg_pct, color=GREY_DARK, linestyle=":", linewidth=1.2, alpha=0.85, zorder=1)
        ax.text(
            avg_pct + 0.8,
            n_rows - 0.55,
            f"2026 avg: {avg_pct:.1f}%",
            fontsize=8.3,
            color=GREY_DARK,
            va="bottom",
            ha="left",
        )

    for idx, row in role_df.iterrows():
        has25 = row["n_2025"] > 0 and pd.notna(row["rate_2025"])
        has26 = row["n_2026"] > 0 and pd.notna(row["rate_2026"])
        low25 = bool(row["low_sample_2025"])
        low26 = bool(row["low_sample_2026"])

        v25 = float(row["rate_2025"]) * 100.0 if has25 else np.nan
        v26 = float(row["rate_2026"]) * 100.0 if has26 else np.nan

        # Connecting segment
        if has25 and has26:
            seg_color = ACCENT_SOFT if v26 >= v25 else GREY_DARK
            ax.plot(
                [v25, v26],
                [y[idx], y[idx]],
                color=seg_color,
                linewidth=2.2,
                alpha=0.45 if (low25 or low26) else 0.78,
                zorder=2,
            )

        # 2025 marker
        if has25:
            ax.scatter(
                v25,
                y[idx],
                s=52,
                color="white" if low25 else GREY,
                edgecolors=GREY_DARK,
                linewidths=1.2,
                zorder=3,
            )

        # 2026 marker
        if has26:
            ax.scatter(
                v26,
                y[idx],
                s=76,
                color="white" if low26 else ACCENT,
                edgecolors=ACCENT,
                linewidths=1.8,
                zorder=4,
            )
            tag = " ⚠" if low26 else ""
            delta_str = ""
            if has25 and not low25 and not low26 and pd.notna(row["delta_pp"]):
                delta_str = f" ({float(row['delta_pp']):+.1f} pp)"
            label_x = max(v26, v25) + 1.6 if has25 else v26 + 1.6
            ax.text(
                label_x,
                y[idx],
                f"{v26:.1f}%{tag}{delta_str} · n={int(row['n_2026']):,}",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if not low26 else "normal",
                color=INK if not low26 else MUTED,
            )

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=GREY, markeredgecolor=GREY_DARK, markersize=7, label="2025 Survey"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ACCENT, markeredgecolor=ACCENT, markersize=8, label="2026 Survey"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=ACCENT, markersize=7, label=f"Low sample (n < {logic.MIN_GROUP_RESPONDENTS})"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, -0.15 if n_rows <= 8 else -0.10), fontsize=8.8)

    ax.set_yticks(y)
    ax.set_yticklabels(role_df["role"].tolist(), fontsize=9.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 126)
    xlabel = "Share of respondents using AI (%)" if metric == ax1.METRIC_ADOPTION else "Share of AI users using AI daily (%)"
    ax.set_xlabel(xlabel, fontsize=9.6, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.3)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.03)
    return fig


def _plot_education_comparison(
    edu_df: pd.DataFrame,
    metric: str,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal grouped bar chart by degree level, emphasizing Master's / Engineering degree."""
    # Reverse order so Doctorate / Master's / Bachelor's appear near the top
    ordered = edu_df.iloc[::-1].reset_index(drop=True)
    n_rows = len(ordered)
    fig, ax = plt.subplots(figsize=(9.8, max(4.2, 0.56 * n_rows + 1.5)))

    y = np.arange(n_rows)
    height = 0.35

    for idx, row in ordered.iterrows():
        is_masters = str(row["category"]) == "Master's / Engineering degree"
        color_26 = ACCENT if is_masters else ACCENT_SOFT

        if row["n_2025"] > 0 and pd.notna(row["rate_2025"]):
            v25 = float(row["rate_2025"]) * 100.0
            low25 = bool(row["low_sample_2025"])
            ax.barh(
                y[idx] - height / 2,
                v25,
                height=height * 0.90,
                color=GREY,
                alpha=0.45 if low25 else 0.90,
                hatch="///" if low25 else None,
                edgecolor=GREY_DARK if low25 else "none",
            )
            tag25 = " ⚠" if low25 else ""
            ax.text(
                v25 + 1.0,
                y[idx] - height / 2,
                f"{v25:.1f}%{tag25} (n={int(row['n_2025']):,})",
                va="center",
                ha="left",
                fontsize=7.9,
                color=MUTED,
            )

        if row["n_2026"] > 0 and pd.notna(row["rate_2026"]):
            v26 = float(row["rate_2026"]) * 100.0
            low26 = bool(row["low_sample_2026"])
            ax.barh(
                y[idx] + height / 2,
                v26,
                height=height * 0.90,
                color=color_26,
                alpha=0.45 if low26 else (0.98 if is_masters else 0.80),
                hatch="///" if low26 else None,
                edgecolor=color_26 if low26 else "none",
            )
            tag26 = " ⚠" if low26 else ""
            ax.text(
                v26 + 1.0,
                y[idx] + height / 2,
                f"{v26:.1f}%{tag26} (n={int(row['n_2026']):,})",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if (is_masters and not low26) else "normal",
                color=ACCENT if (is_masters and not low26) else INK,
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="2025 Survey"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="2026 · Master's / Engineering (school target)"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT_SOFT, alpha=0.80, label="2026 · Other education levels"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper right", fontsize=8.4)

    ax.set_yticks(y)
    ax.set_yticklabels(ordered["category"].astype(str).tolist(), fontsize=9.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    xlabel = "Share of respondents using AI (%)" if metric == ax1.METRIC_ADOPTION else "Share of AI users using AI daily (%)"
    ax.set_xlabel(xlabel, fontsize=9.6, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.3)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def _format_comparison_table(df: pd.DataFrame, label_col: str, label_header: str) -> pd.DataFrame:
    """Format a 2025 vs 2026 comparison table cleanly for Streamlit display."""
    tbl = df.copy()
    for col in ("rate_2025", "rate_2026", "me_2026"):
        if col in tbl.columns:
            tbl[col] = tbl[col] * 100.0
    cols = [
        label_col,
        "n_2025",
        "rate_2025",
        "n_2026",
        "rate_2026",
        "delta_pp",
        "me_2026",
        "low_sample_2026",
    ]
    tbl = tbl[[c for c in cols if c in tbl.columns]].rename(
        columns={
            label_col: label_header,
            "n_2025": "n (2025)",
            "rate_2025": "2025 (%)",
            "n_2026": "n (2026)",
            "rate_2026": "2026 (%)",
            "delta_pp": "Δ 26−25 (pp)",
            "me_2026": "±95% ME 2026 (pp)",
            "low_sample_2026": f"Low sample 2026 (n < {logic.MIN_GROUP_RESPONDENTS})",
        }
    )
    return tbl


def render_axis_1(
    selection: pd.DataFrame,
    scope_label: str,
    filters_version: int,
) -> None:
    """Render Tab 1 — Axis 1: Profiles, Seniority, Degrees & Developer Roles."""
    st.subheader("Axis 1 — AI Adoption by Profile, Seniority, Degree & Developer Role")
    st.caption(
        "Which profiles (age, coding experience, degree, and engineering specialization) are driving AI adoption "
        "and daily usage between 2025 and 2026? Voluntary Stack Overflow survey respondents."
    )

    enriched = ax1.enrich_axis1_frame(selection)

    # ------------------------------------------------------------------
    # Local exploration controls (sync reset with sidebar filters_version)
    # ------------------------------------------------------------------
    with st.container(border=True):
        r1_c1, r1_c2, r1_c3 = st.columns([1.2, 1.2, 1.0])
        with r1_c1:
            metric = st.radio(
                "Metric to analyze",
                options=ax1.METRIC_OPTIONS,
                index=0,
                horizontal=True,
                key=f"ax1_metric_{filters_version}",
                help="Switch between overall AI tool adoption and daily usage intensity among AI users.",
            )
        with r1_c2:
            profile_dim_label = st.selectbox(
                "Profile breakdown (Figure 1)",
                options=list(ax1.PROFILE_DIMENSIONS.keys()),
                index=0,
                key=f"ax1_dim_{filters_version}",
                help="Compare 2025 vs 2026 across Age bracket, Coding experience (YearsCode), or Employment status.",
            )
        with r1_c3:
            role_granularity = st.radio(
                "Role grouping (Figure 2)",
                options=ax1.ROLE_GRANULARITIES,
                index=0,
                key=f"ax1_role_gran_{filters_version}",
            )

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns([1.2, 1.2, 1.0, 0.8])
        with r2_c1:
            selected_families = st.multiselect(
                "Filter by curriculum track",
                options=ax1.ROLE_FAMILY_ORDER,
                default=[],
                placeholder="All role tracks",
                key=f"ax1_families_{filters_version}",
            )
        with r2_c2:
            selected_edu = st.multiselect(
                "Filter by education level",
                options=logic.EDUCATION_ORDER,
                default=[],
                placeholder="All education levels",
                key=f"ax1_edu_{filters_version}",
            )
        with r2_c3:
            selected_exp = st.multiselect(
                "Filter by coding experience",
                options=ax1.EXP_BAND_ORDER,
                default=[],
                placeholder="All experience bands",
                key=f"ax1_exp_{filters_version}",
            )
        with r2_c4:
            top_n_roles = st.slider(
                "Top roles shown",
                min_value=6,
                max_value=22,
                value=15,
                step=1,
                disabled=(role_granularity != "Individual roles"),
                key=f"ax1_topn_{filters_version}",
            )

    axis_df = ax1.filter_axis1_respondents(
        enriched,
        education_groups=selected_edu,
        role_families=selected_families,
        exp_bands=selected_exp,
    )
    active_scope = ax1.build_axis1_scope_label(
        scope_label,
        education_groups=selected_edu,
        role_families=selected_families,
        exp_bands=selected_exp,
    )

    kpis = ax1.compute_axis1_kpis(axis_df, metric=metric)
    n26 = kpis["n_valid_2026"]
    n25 = kpis["n_valid_2025"]
    pop_noun = "respondents answering AISelect" if metric == ax1.METRIC_ADOPTION else "AI users reporting frequency"

    # ------------------------------------------------------------------
    # Guardrail: stop chart rendering below MIN_RESPONDENTS (50)
    # ------------------------------------------------------------------
    if n26 == 0 and n25 == 0:
        st.warning(
            f"No valid {pop_noun} match the active filters (**{active_scope}**). "
            "Clear one or more local filters or click **Reset filters** in the sidebar."
        )
        return

    if n26 < logic.MIN_RESPONDENTS:
        st.warning(
            f"Insufficient 2026 sample size in Axis 1: only **{n26:,} {pop_noun}** "
            f"(minimum threshold: **{logic.MIN_RESPONDENTS}** to cap worst-case 95% margin of error around ±14 pp). "
            f"Active scope: **{active_scope}**. Charts are hidden to prevent misleading comparisons."
        )
        return

    # ------------------------------------------------------------------
    # KPI Row
    # ------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        me_txt = f"±{kpis['overall_me_2026'] * 100:.1f} pp (95%)" if kpis["overall_me_2026"] is not None else ""
        rate26_txt = f"{kpis['overall_rate_2026']:.1%}" if kpis["overall_rate_2026"] is not None else "N/A"
        delta26_txt = (
            f"{kpis['overall_delta_pp']:+.1f} pp vs 2025"
            if (kpis["overall_delta_pp"] is not None and n25 >= logic.MIN_GROUP_RESPONDENTS)
            else None
        )
        st.metric(
            label=f"Active Selection · 2026 (n = {n26:,})",
            value=rate26_txt,
            delta=delta26_txt,
            help=(
                f"{metric} in 2026 across {n26:,} valid {pop_noun} (95% ME: {me_txt}) "
                f"vs 2025 (n = {n25:,})."
            ),
        )

    with c2:
        if kpis["masters_rate_2026"] is not None and kpis["masters_n_2026"] >= logic.MIN_GROUP_RESPONDENTS:
            m_val = f"{kpis['masters_rate_2026']:.1%}"
            m_delta = (
                f"{kpis['masters_delta_pp']:+.1f} pp vs 2025"
                if (kpis["masters_delta_pp"] is not None and kpis["masters_n_2025"] >= logic.MIN_GROUP_RESPONDENTS)
                else None
            )
            m_help = (
                f"Master's / Engineering degree (Bac+5 benchmark) in 2026: "
                f"n = {kpis['masters_n_2026']:,} (vs n = {kpis['masters_n_2025']:,} in 2025)."
            )
        else:
            m_val = "N/A"
            m_delta = None
            m_help = (
                f"Master's / Engineering degree slice has fewer than {logic.MIN_GROUP_RESPONDENTS} "
                f"respondents in 2026 (n = {kpis['masters_n_2026']:,})."
            )
        st.metric(
            label="Master's / Engineering · 2026",
            value=m_val,
            delta=m_delta,
            help=m_help,
        )

    with c3:
        gap26 = kpis["senior_minus_junior_2026_pp"]
        gap25 = kpis["senior_minus_junior_2025_pp"]
        if gap26 is not None:
            s_val = f"{gap26:+.1f} pp"
            s_delta = f"{gap26 - gap25:+.1f} pp shift vs 2025" if gap25 is not None else None
            s_help = (
                f"Senior (11+ yrs coding): {kpis['senior_rate_2026']:.1%} (n={kpis['senior_n_2026']:,}) vs "
                f"Junior (0–5 yrs coding): {kpis['junior_rate_2026']:.1%} (n={kpis['junior_n_2026']:,}) in 2026."
                + (f" In 2025, this gap was {gap25:+.1f} pp." if gap25 is not None else "")
            )
        else:
            s_val = "N/A"
            s_delta = None
            s_help = (
                f"Displayed when both Senior (11+ yrs, n={kpis['senior_n_2026']:,}) and Junior "
                f"(0–5 yrs, n={kpis['junior_n_2026']:,}) reach at least {logic.MIN_GROUP_RESPONDENTS} respondents in 2026."
            )
        st.metric(
            label="Senior (11+ yrs) − Junior (0–5 yrs)",
            value=s_val,
            delta=s_delta,
            help=s_help,
        )

    with c4:
        if kpis["role_spread_pp"] is not None:
            r_val = f"{kpis['role_spread_pp']:.1f} pp"
            r_help = (
                f"Spread across reliable 2026 roles (n ≥ {logic.MIN_GROUP_RESPONDENTS}, excl. Other/Retired): "
                f"highest = {kpis['top_role_name']} ({kpis['top_role_rate']:.1%}, n={kpis['top_role_n']:,}); "
                f"lowest = {kpis['bot_role_name']} ({kpis['bot_role_rate']:.1%}, n={kpis['bot_role_n']:,})."
            )
        else:
            r_val = "N/A"
            r_help = f"Requires at least 2 individual roles with n ≥ {logic.MIN_GROUP_RESPONDENTS} in 2026."
        st.metric(
            label="Role Spread · 2026 (Max − Min)",
            value=r_val,
            help=r_help,
        )

    st.divider()

    # ------------------------------------------------------------------
    # Figure 1: Profile dimension comparison (Age / Experience / Status)
    # ------------------------------------------------------------------
    dim_col = ax1.PROFILE_DIMENSIONS[profile_dim_label]
    dim_df = ax1.metric_by_dimension(
        axis_df,
        dimension_col=dim_col,
        metric=metric,
        drop_prefer_not=(dim_col in {"age_group", "employment_group"}),
    )

    if not dim_df.empty:
        title_1 = ax1.build_profile_claim_title(dim_df, profile_dim_label, metric)
        subtitle_1 = (
            f"{metric} by {profile_dim_label.lower()} (2025 vs 2026) · Scope: {active_scope} · "
            f"n₂₀₂₅ = {n25:,} | n₂₀₂₆ = {n26:,}"
        )
        source_1 = (
            f"Source: Stack Overflow Developer Survey 2025 (n = {n25:,}) & 2026 (n = {n26:,}), ODbL · "
            f"Voluntary {pop_noun} · Bars hatched & marked ⚠ when n < {logic.MIN_GROUP_RESPONDENTS}."
        )
        fig_dim = _plot_profile_comparison(dim_df, metric, title_1, subtitle_1, source_1)
        st.pyplot(fig_dim, width="stretch")
        plt.close(fig_dim)

        low_dim = dim_df[(dim_df["n_2026"] > 0) & dim_df["low_sample_2026"]]
        if not low_dim.empty:
            flagged = ", ".join(f"{r['category']} (n={int(r['n_2026'])})" for _, r in low_dim.iterrows())
            st.info(
                f"Low-sample caution in 2026 (< {logic.MIN_GROUP_RESPONDENTS} respondents): {flagged}. "
                "Interpret these hatched bars with caution."
            )
    else:
        st.info(f"No respondents have a valid value for **{profile_dim_label}** under the current filters.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 2: Developer Role / Track Dumbbell Ranking (2025 -> 2026)
    # ------------------------------------------------------------------
    role_df = ax1.role_ranking_comparison(
        axis_df,
        metric=metric,
        granularity=role_granularity,
        top_n=top_n_roles,
    )

    if not role_df.empty:
        title_2 = ax1.build_role_claim_title(role_df, metric, role_granularity)
        subtitle_2 = (
            f"{metric} by {role_granularity.lower()} (2025 baseline → 2026) · Scope: {active_scope} · "
            f"n₂₀₂₅ = {n25:,} | n₂₀₂₆ = {n26:,}"
        )
        source_2 = (
            f"Source: Stack Overflow Developer Survey 2025 (DevType) & 2026 (Role), ODbL · "
            f"Voluntary {pop_noun} · Excludes 'Other' and 'Retired' · Hollow markers when n < {logic.MIN_GROUP_RESPONDENTS}."
        )
        fig_role = _plot_role_dumbbell(role_df, metric, kpis["overall_rate_2026"], title_2, subtitle_2, source_2)
        st.pyplot(fig_role, width="stretch")
        plt.close(fig_role)

        low_roles = role_df[(role_df["n_2026"] > 0) & role_df["low_sample_2026"]]
        if not low_roles.empty:
            flagged_r = ", ".join(f"{r['role']} (n={int(r['n_2026'])})" for _, r in low_roles.iterrows())
            st.info(
                f"Low-sample roles in 2026 (< {logic.MIN_GROUP_RESPONDENTS} respondents): {flagged_r}. "
                "Switch to **Curriculum tracks (Role families)** for stronger sample sizes on smaller geographies like France."
            )
    else:
        st.info("No developer roles match the current filter combination.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 3: Education Level Comparison (2025 vs 2026)
    # ------------------------------------------------------------------
    edu_df = ax1.metric_by_dimension(axis_df, dimension_col="education_group", metric=metric)
    if not edu_df.empty:
        title_3 = ax1.build_education_claim_title(edu_df, metric)
        subtitle_3 = (
            f"{metric} by highest education level (2025 vs 2026) · Scope: {active_scope} · "
            f"n₂₀₂₅ = {n25:,} | n₂₀₂₆ = {n26:,}"
        )
        source_3 = (
            f"Source: Stack Overflow Developer Survey 2025 (EdLevel) & 2026 (Education), ODbL · "
            f"Voluntary {pop_noun} · Master's / Engineering highlighted as the school's target degree."
        )
        fig_edu = _plot_education_comparison(edu_df, metric, title_3, subtitle_3, source_3)
        st.pyplot(fig_edu, width="stretch")
        plt.close(fig_edu)

    # ------------------------------------------------------------------
    # Key Academic Takeaways & Methodological Guardrails
    # ------------------------------------------------------------------
    with st.expander("Axis 1 Takeaways for the Academic Director", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### What the profile & role data show")
            st.markdown(
                "- **Seniority inversion (2025 → 2026):** mid-career and senior developers (ages **35–64**, **11+ yrs** coding) "
                "surged ahead in 2026, reversing 2025 when 18–24 and junior coders led adoption. AI is now an experienced-engineer standard.\n"
                "- **Master's / Engineering graduates lead:** Bac+5 holders reach **87.2%** worldwide (+7.6 pp vs 2025) and represent the "
                "majority of French respondents (**n = 379** in 2026).\n"
                "- **Track-specific reality:** AI/ML (**94–98%**), Architecture/Cloud (**91%**), Engineering Management (**93%**), "
                "and Web/Back-end (**87–90%**) already treat AI as baseline infrastructure, whereas Embedded (**74.6%**), "
                "Academic Research (**74.8%**), and Game/Graphics (**57.6%**) adopt more selectively."
            )
        with col_b:
            st.markdown("#### Curriculum implications & cautions")
            st.markdown(
                "- **Tailor depth by engineering major:** make AI workflows mandatory across Software, Web, Data/AI, and Cloud tracks, "
                "while teaching domain-specific constraints (memory, determinism, IP, validation) in Embedded and Graphics tracks.\n"
                "- **Close the faculty–industry gap:** Academic researchers (**74.8%** worldwide; **57.6%** in France, `n=33`) "
                "report markedly lower adoption than industry architects and managers — signaling a need for **faculty upskilling**.\n"
                "- **Self-selection & wording caveat:** survey respondents are volunteers, and 2026 `AISelect` references *'your role at work'*, "
                "which may slightly under-report personal student usage."
            )

    # ------------------------------------------------------------------
    # Underlying Data Tables & Role Harmonization Notes
    # ------------------------------------------------------------------
    with st.expander("Underlying Data Tables & Role Harmonization (Axis 1)"):
        t1, t2, t3, t4 = st.tabs(
            [
                f"By {profile_dim_label}",
                f"By {role_granularity}",
                "By Education Level",
                "2025 ↔ 2026 Role Harmonization",
            ]
        )
        col_cfg = {
            "n (2025)": st.column_config.NumberColumn(format="%d"),
            "2025 (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "n (2026)": st.column_config.NumberColumn(format="%d"),
            "2026 (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Δ 26−25 (pp)": st.column_config.NumberColumn(format="%+.1f"),
            "±95% ME 2026 (pp)": st.column_config.NumberColumn(format="±%.1f"),
        }
        with t1:
            st.dataframe(
                _format_comparison_table(dim_df, "category", profile_dim_label),
                hide_index=True,
                width="stretch",
                column_config=col_cfg,
            )
        with t2:
            st.dataframe(
                _format_comparison_table(role_df, "role", role_granularity),
                hide_index=True,
                width="stretch",
                column_config=col_cfg,
            )
        with t3:
            st.dataframe(
                _format_comparison_table(edu_df, "category", "Education Level"),
                hide_index=True,
                width="stretch",
                column_config=col_cfg,
            )
        with t4:
            st.dataframe(ax1.ROLE_HARMONIZATION_NOTES, hide_index=True, width="stretch")