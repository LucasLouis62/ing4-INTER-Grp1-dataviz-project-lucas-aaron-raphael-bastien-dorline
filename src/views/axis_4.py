"""Axis 4 Streamlit View — Trust, Costly AI Mistakes, Verification Habits & Avoidance Reasons.

Strict separation rule: UI controls and Matplotlib rendering only.
All data parsing, aggregations, and claim titles live in `src/logic/axis_4.py`.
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
from src.logic import axis_4 as ax4


def _plot_trust_bars(
    trust_df: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bar chart for 2026 conditional AI trust (`AITrust`)."""
    n_rows = len(trust_df)
    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    y = np.arange(n_rows)
    vals = (trust_df["share"].fillna(0.0) * 100.0).to_numpy()

    for idx, row in trust_df.iterrows():
        lvl = str(row["level"])
        is_verifiable = lvl == "Trust when output is easily verifiable"
        is_uncond = lvl == "Trust incl. important work decisions"
        color = ACCENT if is_verifiable else ("#9A3412" if is_uncond else GREY)
        ax.barh(y[idx], vals[idx], height=0.60, color=color, alpha=0.94)
        ax.text(
            vals[idx] + 1.0,
            y[idx],
            f"{vals[idx]:.1f}% (n={int(row['count']):,})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if (is_verifiable or is_uncond) else "normal",
            color=ACCENT if is_verifiable else INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(trust_df["level"].tolist(), fontsize=9.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(65.0, float(np.nanmax(vals)) + 18.0))
    ax.set_xlabel("Share of 2026 respondents (excl. 'Not sure / do not use AI') (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.2)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def _plot_yearly_distribution(
    df_ord: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Grouped bar chart comparing 2025 (grey) vs 2026 (accent) ordinal distributions."""
    labels = df_ord["level"].tolist()
    n_cats = len(labels)
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    x = np.arange(n_cats)
    w = 0.36

    v25 = (df_ord["share_2025"].fillna(0.0) * 100.0).to_numpy()
    v26 = (df_ord["share_2026"].fillna(0.0) * 100.0).to_numpy()

    ax.bar(x - w / 2, v25, width=w * 0.90, color=GREY, alpha=0.92, label="2025 Survey")
    ax.bar(x + w / 2, v26, width=w * 0.90, color=ACCENT, alpha=0.94, label="2026 Survey")

    for idx in range(n_cats):
        if pd.notna(df_ord["share_2025"].iloc[idx]):
            ax.text(x[idx] - w / 2, v25[idx] + 0.9, f"{v25[idx]:.1f}%", ha="center", va="bottom", fontsize=8.1, color=MUTED)
        if pd.notna(df_ord["share_2026"].iloc[idx]):
            ax.text(x[idx] + w / 2, v26[idx] + 0.9, f"{v26[idx]:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
        if pd.notna(df_ord["delta_pp"].iloc[idx]) and abs(float(df_ord["delta_pp"].iloc[idx])) >= 2.0:
            d = float(df_ord["delta_pp"].iloc[idx])
            top_y = max(v25[idx], v26[idx]) + 5.2
            ax.text(
                x[idx],
                top_y,
                f"{d:+.1f} pp",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=ACCENT if d > 0 else GREY_DARK,
            )

    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.3, color=INK)
    ax.set_ylim(0, max(52.0, float(np.nanmax(np.concatenate([v25, v26]))) + 13.0))
    ax.set_ylabel("Share of valid respondents (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.2)
    declutter(ax, grid_axis="y")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.01)
    return fig


def _plot_disruption_bars(
    dis_df: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bar chart ranking 2026 costly AI mistakes (`Disruption`)."""
    n_rows = len(dis_df)
    fig, ax = plt.subplots(figsize=(9.6, max(4.2, 0.44 * n_rows + 1.5)))
    y = np.arange(n_rows)
    vals = (dis_df["share"].fillna(0.0) * 100.0).to_numpy()

    for idx, row in dis_df.iterrows():
        color = ACCENT if idx < 2 else (ACCENT_SOFT if idx < 4 else GREY)
        ax.barh(y[idx], vals[idx], height=0.62, color=color, alpha=0.93)
        ax.text(
            vals[idx] + 1.0,
            y[idx],
            f"{vals[idx]:.1f}% (n={int(row['count']):,})",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if idx < 3 else "normal",
            color=INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(dis_df["mistake"].tolist(), fontsize=9.3, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(88.0, float(np.nanmax(vals)) + 19.0))
    ax.set_xlabel("Share of 2026 respondents reporting this time-costing mistake (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.2)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def _plot_verification_habits(
    ver_df: pd.DataFrame,
    n_emp: int,
    n_stud: int,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bar chart of 2026 verification habits (`AIWorkNext`), comparing Employed vs Students when available."""
    n_rows = len(ver_df)
    can_compare = bool(ver_df["has_status_comparison"].iloc[0]) if not ver_df.empty else False
    fig, ax = plt.subplots(figsize=(9.6, max(4.3, 0.56 * n_rows + 1.6)))
    y = np.arange(n_rows)

    if can_compare:
        h = 0.35
        emp_vals = (ver_df["employed_share"].fillna(0.0) * 100.0).to_numpy()
        stud_vals = (ver_df["student_share"].fillna(0.0) * 100.0).to_numpy()

        ax.barh(y - h / 2, emp_vals, height=h * 0.90, color="#374151", alpha=0.88, label=f"Employed professionals (n={n_emp:,})")
        ax.barh(y + h / 2, stud_vals, height=h * 0.90, color=ACCENT, alpha=0.92, label=f"Students (n={n_stud:,})")

        for idx in range(n_rows):
            is_unv = bool(ver_df["is_unverified"].iloc[idx])
            ax.text(emp_vals[idx] + 1.0, y[idx] - h / 2, f"{emp_vals[idx]:.1f}%", va="center", ha="left", fontsize=8.0, color=MUTED)
            ax.text(
                stud_vals[idx] + 1.0,
                y[idx] + h / 2,
                f"{stud_vals[idx]:.1f}%" + ("  ⚠ higher risk" if (is_unv and stud_vals[idx] > emp_vals[idx] + 2.0) else ""),
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color=ACCENT if is_unv else INK,
            )
        ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=8.8)
        max_x = max(float(np.nanmax(emp_vals)), float(np.nanmax(stud_vals)))
    else:
        vals = (ver_df["share_all"].fillna(0.0) * 100.0).to_numpy()
        for idx, row in ver_df.iterrows():
            is_unv = bool(row["is_unverified"])
            color = "#9A3412" if is_unv else (ACCENT if idx < 3 else GREY)
            ax.barh(y[idx], vals[idx], height=0.60, color=color, alpha=0.92)
            ax.text(
                vals[idx] + 1.0,
                y[idx],
                f"{vals[idx]:.1f}% (n={int(row['count_all']):,})",
                va="center",
                ha="left",
                fontsize=8.4,
                fontweight="bold" if (idx < 3 or is_unv) else "normal",
                color="#9A3412" if is_unv else INK,
            )
        max_x = float(np.nanmax(vals))

    ax.set_yticks(y)
    ax.set_yticklabels(ver_df["habit"].tolist(), fontsize=9.3, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(92.0, max_x + 20.0))
    ax.set_xlabel("Share of 2026 respondents performing each step before using AI output (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.1)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def _plot_avoidance_bars(
    av_df: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bar chart of 2026 AI avoidance reasons (`AIAvoid`)."""
    n_rows = len(av_df)
    fig, ax = plt.subplots(figsize=(9.6, max(4.0, 0.48 * n_rows + 1.5)))
    y = np.arange(n_rows)
    vals = (av_df["share"].fillna(0.0) * 100.0).to_numpy()

    for idx, row in av_df.iterrows():
        is_no_av = bool(row["is_no_avoid"])
        color = GREY if is_no_av else (ACCENT if idx < 2 else ACCENT_SOFT)
        ax.barh(y[idx], vals[idx], height=0.60, color=color, alpha=0.90 if not is_no_av else 0.78)
        ax.text(
            vals[idx] + 0.9,
            y[idx],
            f"{vals[idx]:.1f}% (n={int(row['count']):,})",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if (not is_no_av and idx < 3) else "normal",
            color=INK if not is_no_av else MUTED,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(av_df["reason"].tolist(), fontsize=9.3, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(54.0, float(np.nanmax(vals)) + 16.0))
    ax.set_xlabel("Share of 2026 respondents (single-choice primary reasoning) (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.1)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def render_axis_4(
    selection_all: pd.DataFrame,
    selection_2026: pd.DataFrame,
    scope_label: str,
    filters_version: int,
) -> None:
    """Render Tab 4 — Axis 4: Trust, Costly AI Mistakes & Critical Verification Habits."""
    st.subheader("Axis 4 — Trust, Costly AI Mistakes & Critical Verification Habits")
    st.caption(
        "Why do respondents remain cautious about AI output, which mistakes waste the most engineering time, "
        "and which verification habits should the school mandate? Voluntary Stack Overflow 2025 & 2026 respondents."
    )

    # ------------------------------------------------------------------
    # Local Axis 4 controls (synced with filters_version)
    # ------------------------------------------------------------------
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1.0, 1.2])
        with c1:
            trust_lens = st.radio(
                "Trust & perception lens (Figure 1)",
                options=ax4.TRUST_LENS_OPTIONS,
                index=0,
                key=f"ax4_lens_{filters_version}",
            )
        with c2:
            user_slice = st.radio(
                "AI adoption slice",
                options=ax4.USER_SLICE_OPTIONS,
                index=0,
                key=f"ax4_slice_{filters_version}",
                help="Compare all respondents against active AI users or non-AI users.",
            )
        with c3:
            selected_families = st.multiselect(
                "Filter by curriculum track",
                options=ax1.ROLE_FAMILY_ORDER,
                default=[],
                placeholder="All role tracks",
                key=f"ax4_families_{filters_version}",
            )

    df_all_f = ax4.filter_axis4_respondents(
        selection_all,
        role_families=selected_families,
        user_slice=user_slice,
    )
    df_2026_f = ax4.filter_axis4_respondents(
        selection_2026,
        role_families=selected_families,
        user_slice=user_slice,
    )
    active_scope = ax4.build_axis4_scope_label(
        scope_label,
        role_families=selected_families,
        user_slice=user_slice,
    )

    kpis = ax4.compute_axis4_kpis(df_all_f, df_2026_f)
    n_base = max(kpis["n_trust_valid"], kpis["n_avoid_valid"], kpis["n_disruption_valid"])

    # ------------------------------------------------------------------
    # Guardrail: stop chart rendering below MIN_RESPONDENTS (50)
    # ------------------------------------------------------------------
    if n_base == 0:
        st.warning(
            f"No 2026 respondents with trust, risk, or avoidance responses match the active filters "
            f"(**{active_scope}**). Widen your selection or click **Reset filters**."
        )
        return

    if n_base < logic.MIN_RESPONDENTS:
        st.warning(
            f"Insufficient 2026 sample size in Axis 4: at most **{n_base:,} valid respondents** across trust & risk "
            f"questions (minimum reliability threshold: **{logic.MIN_RESPONDENTS}**). Active scope: **{active_scope}**. "
            "Charts are hidden to avoid misleading percentages."
        )
        return

    # ------------------------------------------------------------------
    # KPI Row
    # ------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        if kpis["cautious_or_conditional_share"] is not None and kpis["n_trust_valid"] >= logic.MIN_GROUP_RESPONDENTS:
            val1 = f"{kpis['cautious_or_conditional_share']:.1%}"
            del1 = f"Only {kpis['unconditional_trust_share']:.1%} trust important decisions"
            help1 = (
                f"Share of 2026 respondents (n = {kpis['n_trust_valid']:,}, excl. Not sure) who do NOT unconditionally "
                f"trust AI for important work decisions ({kpis['verifiable_trust_share']:.1%} trust only when easily verifiable)."
            )
        else:
            val1, del1, help1 = "N/A", None, f"Fewer than {logic.MIN_GROUP_RESPONDENTS} valid AITrust responses (n = {kpis['n_trust_valid']:,})."
        st.metric(label="Conditional / Cautious Trust", value=val1, delta=del1, delta_color="off", help=help1)

    with k2:
        if kpis["top_disruption_rate"] is not None and kpis["n_disruption_valid"] >= logic.MIN_GROUP_RESPONDENTS:
            val2 = f"{kpis['top_disruption_rate']:.1%}"
            del2 = kpis["top_disruption_name"]
            help2 = f"#1 time-costing AI mistake reported in 2026 (n = {kpis['n_disruption_valid']:,})."
        else:
            val2, del2, help2 = "N/A", None, f"Fewer than {logic.MIN_GROUP_RESPONDENTS} Disruption responses (n = {kpis['n_disruption_valid']:,})."
        st.metric(label="#1 Costly AI Mistake (2026)", value=val2, delta=del2, delta_color="off", help=help2)

    with k3:
        if kpis["source_attr_important_share"] is not None and kpis["n_source_attr_valid"] >= logic.MIN_GROUP_RESPONDENTS:
            val3 = f"{kpis['source_attr_important_share']:.1%}"
            del3 = f"n = {kpis['n_source_attr_valid']:,} respondents"
            help3 = "Share rating source attribution as 'Very important' or 'Important' when trusting an AI answer (KnowledgeSourceAI, 2026)."
        else:
            val3, del3, help3 = "N/A", None, "Insufficient KnowledgeSourceAI responses."
        st.metric(label="Source Attribution Important", value=val3, delta=del3, delta_color="off", help=help3)

    with k4:
        if kpis["avoid_any_share"] is not None and kpis["n_avoid_valid"] >= logic.MIN_GROUP_RESPONDENTS:
            val4 = f"{kpis['avoid_any_share']:.1%}"
            del4 = f"#1: {kpis['top_avoid_reason']} ({kpis['top_avoid_share']:.0%})" if kpis["top_avoid_reason"] else None
            help4 = f"Share of 2026 respondents (n = {kpis['n_avoid_valid']:,}) citing a specific reason to avoid AI at work or school (AIAvoid)."
        else:
            val4, del4, help4 = "N/A", None, "Insufficient AIAvoid responses."
        st.metric(label="Cite a Reason to Avoid AI", value=val4, delta=del4, delta_color="off", help=help4)

    st.divider()

    # ------------------------------------------------------------------
    # Figure 1: Switchable Trust / Complex Tasks / Sentiment
    # ------------------------------------------------------------------
    trust_df, n_trust, n_trust_ns = ax4.trust_distribution(df_2026_f)
    comp_df, n_comp25, n_comp26 = ax4.complex_comparison_25_26(df_all_f)
    sent_df, n_sent25, n_sent26 = ax4.sentiment_comparison_25_26(df_all_f)

    title_1 = ax4.build_trust_lens_claim_title(
        trust_lens, trust_df, comp_df, sent_df, n_trust, n_comp25, n_comp26, n_sent25, n_sent26
    )

    if trust_lens == ax4.LENS_TRUST:
        if n_trust >= logic.MIN_RESPONDENTS:
            sub1 = f"2026 AI output trust (`AITrust`, excl. {n_trust_ns:,} 'Not sure') · Scope: {active_scope} · n = {n_trust:,}"
            src1 = f"Source: Stack Overflow Developer Survey 2026 (`AITrust`, n = {n_trust:,}), ODbL · Voluntary respondents."
            fig1 = _plot_trust_bars(trust_df, title_1, sub1, src1)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)
        else:
            st.info(f"Too few 2026 `AITrust` responses (n = {n_trust:,} < {logic.MIN_RESPONDENTS}) under this slice.")
    elif trust_lens == ax4.LENS_COMPLEX:
        if n_comp26 >= logic.MIN_RESPONDENTS:
            sub1 = f"2025 vs 2026 complex task handling (`AIComplex`, excl. Don't use/know) · Scope: {active_scope} · n₂₀₂₅ = {n_comp25:,} | n₂₀₂₆ = {n_comp26:,}"
            src1 = f"Source: Stack Overflow Developer Survey 2025 (n = {n_comp25:,}) & 2026 (n = {n_comp26:,}), ODbL · Identical question options."
            fig1 = _plot_yearly_distribution(comp_df, title_1, sub1, src1)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)
        else:
            st.info(f"Too few 2026 `AIComplex` responses (n = {n_comp26:,} < {logic.MIN_RESPONDENTS}) under this slice.")
    else:
        if n_sent26 >= logic.MIN_RESPONDENTS:
            sub1 = f"2025 vs 2026 harmonized AI sentiment (`AISent` ↔ `AISentiment`) · Scope: {active_scope} · n₂₀₂₅ = {n_sent25:,} | n₂₀₂₆ = {n_sent26:,}"
            src1 = f"Source: Stack Overflow Developer Survey 2025 (n = {n_sent25:,}) & 2026 (n = {n_sent26:,}), ODbL · Harmonized 5-point scale."
            fig1 = _plot_yearly_distribution(sent_df, title_1, sub1, src1)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)
        else:
            st.info(f"Too few 2026 sentiment responses (n = {n_sent26:,} < {logic.MIN_RESPONDENTS}) under this slice.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 2: Costly AI Mistakes (Disruption, 2026)
    # ------------------------------------------------------------------
    dis_df, n_dis = ax4.disruption_ranking(df_2026_f)
    if not dis_df.empty and n_dis >= logic.MIN_RESPONDENTS:
        title_2 = ax4.build_disruption_claim_title(dis_df, n_dis)
        sub2 = f"AI mistakes costing teams the most time in 2026 (`Disruption`, multi-select) · Scope: {active_scope} · n = {n_dis:,}"
        src2 = f"Source: Stack Overflow Developer Survey 2026 (`Disruption`, n = {n_dis:,}), ODbL · Voluntary respondents · Excludes 'Other'."
        fig2 = _plot_disruption_bars(dis_df, title_2, sub2, src2)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)
    else:
        st.info(f"Too few 2026 `Disruption` responses (n = {n_dis:,} < {logic.MIN_RESPONDENTS}) under this slice.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 3: Verification Habits Before Using AI Output (AIWorkNext, 2026)
    # ------------------------------------------------------------------
    ver_df, n_ver, n_emp, n_stud = ax4.verification_habits_table(df_2026_f)
    if not ver_df.empty and n_ver >= logic.MIN_RESPONDENTS:
        title_3 = ax4.build_verification_claim_title(ver_df, n_ver, n_emp, n_stud)
        can_cmp = bool(ver_df["has_status_comparison"].iloc[0])
        sub3 = (
            f"Verification habits before using AI code (`AIWorkNext`) · Scope: {active_scope} · "
            + (f"Employed n = {n_emp:,} vs Students n = {n_stud:,}" if can_cmp else f"n = {n_ver:,}")
        )
        src3 = (
            f"Source: Stack Overflow Developer Survey 2026 (`AIWorkNext`, n = {n_ver:,}), ODbL · "
            "Excludes 'I do not use AI tools.' · Multi-select."
        )
        fig3 = _plot_verification_habits(ver_df, n_emp, n_stud, title_3, sub3, src3)
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)
    else:
        st.info(f"Too few 2026 `AIWorkNext` responses (n = {n_ver:,} < {logic.MIN_RESPONDENTS}) under this slice.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 4: Why Respondents Avoid AI at Work or School (AIAvoid, 2026)
    # ------------------------------------------------------------------
    av_df, n_av = ax4.avoidance_distribution(df_2026_f)
    if not av_df.empty and n_av >= logic.MIN_RESPONDENTS:
        title_4 = ax4.build_avoidance_claim_title(av_df, n_av)
        sub4 = f"Primary reason for avoiding AI at work or school (`AIAvoid`, single-choice) · Scope: {active_scope} · n = {n_av:,}"
        src4 = f"Source: Stack Overflow Developer Survey 2026 (`AIAvoid`, n = {n_av:,}), ODbL · Voluntary respondents."
        fig4 = _plot_avoidance_bars(av_df, title_4, sub4, src4)
        st.pyplot(fig4, width="stretch")
        plt.close(fig4)
    else:
        st.info(f"Too few 2026 `AIAvoid` responses (n = {n_av:,} < {logic.MIN_RESPONDENTS}) under this slice.")

    # ------------------------------------------------------------------
    # Academic Charter & Risk Takeaways Expander
    # ------------------------------------------------------------------
    with st.expander("Axis 4 Takeaways: Mandatory Verification & School AI Charter", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### What the trust & risk data reveal")
            st.markdown(
                "- **Trust is earned through verification, not blind faith:** only **6.7%** of 2026 respondents trust AI "
                "unconditionally for important work decisions, while **48.3%** trust it *only when easily verifiable* and "
                "**78.7%** require **source attribution**.\n"
                "- **Plausible bugs dominate engineering losses:** *Plausible but wrong code* (**69.3%**) and "
                "*Hard-to-review generated code* (**54.2%**, **58.1%** in France) are the #1 and #2 time sinks.\n"
                "- **Student verification gap:** students inspect tests/security **12 pp less** than employed engineers "
                "(**42.6%** vs **54.5%**) and paste AI code **as-is 1.6× more often** (**13.8%** vs **8.8%**)."
            )
        with col_b:
            st.markdown("#### Actionable guardrails for the Academic Director")
            st.markdown(
                "- **Mandate verification-graded assessments:** grade students on automated unit/security tests, PR diffs, "
                "code review oral defenses, and catching planted *plausible-but-wrong* AI bugs.\n"
                "- **Address student & French avoidance directly:** **84.5%** of students cite a reason to avoid AI — led by "
                "**fear of losing core skills (28.2%)** and **ethical concerns (27.5%)** — while in France **environmental "
                "impact jumps 2.3× to 18.7%**. Publish an explicit **School AI Charter** (academic integrity + frugal/Green AI "
                "guidelines + skill-preserving milestones)."
            )

    # ------------------------------------------------------------------
    # Underlying Data Tables
    # ------------------------------------------------------------------
    with st.expander("Underlying Data Tables (Axis 4)"):
        t1, t2, t3, t4, t5 = st.tabs(
            ["Trust (2026)", "Complex Tasks (25 vs 26)", "Costly Mistakes (2026)", "Verification Habits", "Avoidance Reasons"]
        )
        with t1:
            tt = trust_df.copy()
            tt["share"] *= 100.0
            tt["me_95"] *= 100.0
            st.dataframe(
                tt[["level", "count", "share", "me_95"]].rename(
                    columns={"level": "Trust Level", "count": "n (2026)", "share": "Share (%)", "me_95": "±95% ME (pp)"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t2:
            tc = comp_df.copy()
            tc["share_2025"] *= 100.0
            tc["share_2026"] *= 100.0
            st.dataframe(
                tc[["level", "n_2025", "share_2025", "n_2026", "share_2026", "delta_pp"]].rename(
                    columns={
                        "level": "Complex Task Rating",
                        "n_2025": "n (2025)",
                        "share_2025": "2025 (%)",
                        "n_2026": "n (2026)",
                        "share_2026": "2026 (%)",
                        "delta_pp": "Δ 26−25 (pp)",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2025)": st.column_config.NumberColumn(format="%d"),
                    "2025 (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    "2026 (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Δ 26−25 (pp)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
        with t3:
            td = dis_df.copy()
            td["share"] *= 100.0
            td["me_95"] *= 100.0
            st.dataframe(
                td.rename(columns={"mistake": "AI Mistake", "count": "n (2026)", "share": "Share (%)", "me_95": "±95% ME (pp)"}),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t4:
            tv = ver_df.copy()
            for col in ("share_all", "employed_share", "student_share"):
                tv[col] *= 100.0
            st.dataframe(
                tv[["habit", "count_all", "share_all", "employed_share", "student_share", "student_minus_employed_pp"]].rename(
                    columns={
                        "habit": "Verification Habit",
                        "count_all": "All (n)",
                        "share_all": "All (%)",
                        "employed_share": "Employed (%)",
                        "student_share": "Students (%)",
                        "student_minus_employed_pp": "Student − Pro (pp)",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "All (n)": st.column_config.NumberColumn(format="%d"),
                    "All (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Employed (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Students (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Student − Pro (pp)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
        with t5:
            ta = av_df.copy()
            ta["share"] *= 100.0
            ta["me_95"] *= 100.0
            st.dataframe(
                ta[["reason", "count", "share", "me_95"]].rename(
                    columns={"reason": "Avoidance Reasoning", "count": "n (2026)", "share": "Share (%)", "me_95": "±95% ME (pp)"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )