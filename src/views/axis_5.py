"""Axis 5 Streamlit View — AI Learning Channels, School Gap & Curriculum Roadmap.

Strict separation rule: UI controls and Matplotlib rendering only.
All data parsing, aggregations, and claim titles live in `src/logic/axis_5.py`.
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
from src.logic import axis_5 as ax5


def _plot_learning_trend(
    trend_df: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Grouped bar chart comparing 2025 vs 2026 active AI learning by activity status."""
    present = (
        trend_df.groupby("segment", observed=False)["n_respondents"]
        .sum()
        .loc[lambda s: s > 0]
        .index.tolist()
    )
    sub = trend_df[trend_df["segment"].isin(present)].copy()
    p_rate = sub.pivot(index="segment", columns="SurveyYear", values="learn_rate").reindex(present)
    p_n = sub.pivot(index="segment", columns="SurveyYear", values="n_respondents").reindex(present).fillna(0)

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(present))
    w = 0.34

    for year, offset, color in [(2025, -w / 2, GREY), (2026, w / 2, ACCENT)]:
        if year not in p_rate.columns:
            continue
        rates = (p_rate[year].fillna(0.0) * 100.0).to_numpy()
        counts = p_n[year].to_numpy().astype(int)
        for idx, (val, cnt) in enumerate(zip(rates, counts)):
            if cnt == 0:
                continue
            is_low = cnt < logic.MIN_GROUP_RESPONDENTS
            ax.bar(
                x[idx] + offset,
                val,
                width=w * 0.90,
                color=color,
                alpha=0.45 if is_low else 0.94,
                hatch="///" if is_low else None,
                edgecolor=color if is_low else "none",
            )
            tag = " ⚠" if is_low else ""
            ax.text(
                x[idx] + offset,
                val + 1.3,
                f"{val:.1f}%{tag}\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if (year == 2026 and not is_low) else "normal",
                color=INK if year == 2026 else MUTED,
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="2025 (LearnCodeAI)"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="2026 (LearnAI)"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper right", fontsize=9.0)
    ax.set_xticks(x)
    ax.set_xticklabels(present, fontsize=9.6, color=INK)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share who spent time learning AI in past year (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.1)
    declutter(ax, grid_axis="y")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.01)
    return fig


def _plot_learning_channels(
    ch_df: pd.DataFrame,
    show_code_baseline: bool,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bars comparing 2026 AI learning channels vs Coding learning channels, highlighting School."""
    n_rows = len(ch_df)
    fig, ax = plt.subplots(figsize=(9.8, max(4.8, 0.48 * n_rows + 1.6)))
    y = np.arange(n_rows)

    ai_vals = (ch_df["ai_share"].fillna(0.0) * 100.0).to_numpy()
    code_vals = (ch_df["code_share"].fillna(0.0) * 100.0).to_numpy()

    for idx, row in ch_df.iterrows():
        is_sch = bool(row["is_school"])
        if is_sch:
            ax.axhspan(idx - 0.44, idx + 0.44, color="#FFF7ED", zorder=0)

        if show_code_baseline:
            h = 0.35
            ax.barh(
                y[idx] - h / 2,
                ai_vals[idx],
                height=h * 0.90,
                color=ACCENT if is_sch else ("#374151" if idx < 4 else "#64748B"),
                alpha=0.95 if is_sch else 0.88,
                zorder=2,
            )
            ax.barh(
                y[idx] + h / 2,
                code_vals[idx],
                height=h * 0.90,
                color=ACCENT_SOFT if is_sch else GREY,
                alpha=0.88,
                zorder=2,
            )
            ax.text(
                ai_vals[idx] + 0.9,
                y[idx] - h / 2,
                f"{ai_vals[idx]:.1f}% (AI)",
                va="center",
                ha="left",
                fontsize=8.1,
                fontweight="bold" if is_sch else "normal",
                color=ACCENT if is_sch else INK,
            )
            ax.text(
                code_vals[idx] + 0.9,
                y[idx] + h / 2,
                f"{code_vals[idx]:.1f}% (Code)",
                va="center",
                ha="left",
                fontsize=7.9,
                fontweight="bold" if is_sch else "normal",
                color="#9A3412" if is_sch else MUTED,
            )
        else:
            ax.barh(
                y[idx],
                ai_vals[idx],
                height=0.60,
                color=ACCENT if is_sch else (ACCENT_SOFT if idx < 3 else GREY),
                alpha=0.94,
                zorder=2,
            )
            ax.text(
                ai_vals[idx] + 1.0,
                y[idx],
                f"{ai_vals[idx]:.1f}% (n={int(row['ai_count']):,})",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if (is_sch or idx < 3) else "normal",
                color=ACCENT if is_sch else INK,
            )

    if show_code_baseline:
        handles = [
            plt.Rectangle((0, 0), 1, 1, color="#374151", label="Learning AI (LearnAIHow)"),
            plt.Rectangle((0, 0), 1, 1, color=GREY, label="Learning to code (LearnCodeHow)"),
            plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="School / University (highlighted gap)"),
        ]
        ax.legend(handles=handles, frameon=False, ncol=3, loc="lower right", fontsize=8.4)
        max_x = max(float(np.nanmax(ai_vals)), float(np.nanmax(code_vals)))
    else:
        max_x = float(np.nanmax(ai_vals))

    ax.set_yticks(y)
    ax.set_yticklabels(ch_df["channel"].tolist(), fontsize=9.2, color=INK)
    for tick_label, is_sch in zip(ax.get_yticklabels(), ch_df["is_school"].tolist()):
        if is_sch:
            tick_label.set_fontweight("bold")
            tick_label.set_color(ACCENT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(68.0, max_x + 18.0))
    ax.set_xlabel("Share of valid 2026 respondents selecting each learning channel (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.1)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def _plot_signals_bars(
    df: pd.DataFrame,
    lens: str,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bar chart for 2026 `CommunitySkills` drivers or `AITry` employer tooling strategy."""
    n_rows = len(df)
    fig, ax = plt.subplots(figsize=(9.6, max(4.1, 0.44 * n_rows + 1.5)))
    y = np.arange(n_rows)
    vals = (df["share"].fillna(0.0) * 100.0).to_numpy()

    is_skills = lens == ax5.LENS_SKILLS
    labels = df["source"].tolist() if is_skills else df["approach"].tolist()

    for idx, row in df.iterrows():
        if is_skills:
            is_hi = idx < 2
            is_course = bool(row["is_formal_course"])
            color = ACCENT if is_hi else ("#9A3412" if is_course else GREY)
        else:
            is_hi = bool(row["is_standardized"])
            color = ACCENT if is_hi else GREY
            is_course = False

        ax.barh(y[idx], vals[idx], height=0.60, color=color, alpha=0.92)
        suffix = "  ← formal courses" if is_course else ""
        ax.text(
            vals[idx] + 0.9,
            y[idx],
            f"{vals[idx]:.1f}% (n={int(row['count']):,}){suffix}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if (is_hi or is_course) else "normal",
            color="#9A3412" if is_course else INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(58.0, float(np.nanmax(vals)) + 20.0))
    xlabel = (
        "Share selecting each driver (up to 3 choices, CommunitySkills) (%)"
        if is_skills
        else "Share of 2026 respondents (excl. 'Not sure', AITry) (%)"
    )
    ax.set_xlabel(xlabel, fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.1)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def render_axis_5(
    selection_all: pd.DataFrame,
    selection_2026: pd.DataFrame,
    scope_label: str,
    filters_version: int,
) -> None:
    """Render Tab 5 — Axis 5: AI Learning Channels, School Gap & Curriculum Roadmap."""
    st.subheader("Axis 5 — AI Learning Channels, School Gap & Curriculum Roadmap")
    st.caption(
        "How are developers and students actually learning AI in 2026, how wide is the school curriculum gap, "
        "and what concrete roadmap emerges for the Academic Director? Voluntary 2025 & 2026 survey respondents."
    )

    # ------------------------------------------------------------------
    # Local Axis 5 controls (synced with filters_version)
    # ------------------------------------------------------------------
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.3, 1.0])
        with c1:
            selected_families = st.multiselect(
                "Filter by curriculum track",
                options=ax1.ROLE_FAMILY_ORDER,
                default=[],
                placeholder="All role tracks",
                key=f"ax5_families_{filters_version}",
            )
        with c2:
            signals_lens = st.radio(
                "Curriculum ecosystem lens (Figure 3)",
                options=ax5.SIGNALS_LENS_OPTIONS,
                index=0,
                key=f"ax5_lens_{filters_version}",
            )
        with c3:
            show_code_baseline = st.checkbox(
                "Compare with 'Learning to code' baseline (Figure 2)",
                value=True,
                key=f"ax5_code_cmp_{filters_version}",
                help="Overlay LearnCodeHow alongside LearnAIHow to highlight the exact School / University AI gap.",
            )

    df_all_f = ax5.filter_axis5_respondents(selection_all, role_families=selected_families)
    df_2026_f = ax5.filter_axis5_respondents(selection_2026, role_families=selected_families)
    active_scope = ax5.build_axis5_scope_label(scope_label, role_families=selected_families)

    kpis = ax5.compute_axis5_kpis(df_all_f, df_2026_f)
    n_learn26 = kpis["n_learn_2026"]
    n_learn25 = kpis["n_learn_2025"]

    # ------------------------------------------------------------------
    # Guardrail: stop chart rendering below MIN_RESPONDENTS (50)
    # ------------------------------------------------------------------
    if n_learn26 == 0 and n_learn25 == 0:
        st.warning(
            f"No respondents with AI learning answers (`LearnAI` / `LearnCodeAI`) match the active filters "
            f"(**{active_scope}**). Widen your selection or click **Reset filters**."
        )
        return

    if n_learn26 < logic.MIN_RESPONDENTS:
        st.warning(
            f"Insufficient 2026 sample size in Axis 5: only **{n_learn26:,} valid respondents** on `LearnAI` "
            f"(minimum reliability threshold: **{logic.MIN_RESPONDENTS}**). Active scope: **{active_scope}**. "
            "Charts are hidden to avoid misleading percentages."
        )
        return

    # ------------------------------------------------------------------
    # KPI Row
    # ------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        val1 = f"{kpis['learn_rate_2026']:.1%}" if kpis["learn_rate_2026"] is not None else "N/A"
        del1 = (
            f"{kpis['learn_delta_pp']:+.1f} pp vs 2025"
            if (kpis["learn_delta_pp"] is not None and n_learn25 >= logic.MIN_GROUP_RESPONDENTS)
            else None
        )
        st.metric(
            label=f"Learned AI in Past Year · 2026",
            value=val1,
            delta=del1,
            help=(
                f"Share who spent time learning AI tooling 'on your own or at work' in 2026 (n = {n_learn26:,}) "
                f"vs 2025 (n = {n_learn25:,})."
            ),
        )

    with k2:
        if kpis["pro_minus_student_learn_pp"] is not None:
            val2 = f"{kpis['pro_minus_student_learn_pp']:+.1f} pp"
            help2 = (
                f"Employed 2026: {kpis['pro_learn_2026']:.1%} (n={kpis['n_pro_learn_2026']:,}) vs "
                f"Students 2026: {kpis['student_learn_2026']:.1%} (n={kpis['n_student_learn_2026']:,}). "
                "LearnAI explicitly includes both self-study and workplace learning."
            )
        else:
            val2 = "N/A"
            help2 = (
                f"Displayed when both Employed (n={kpis['n_pro_learn_2026']:,}) and Students "
                f"(n={kpis['n_student_learn_2026']:,}) reach at least {logic.MIN_GROUP_RESPONDENTS} respondents."
            )
        st.metric(label="Employed − Student Learning Gap", value=val2, help=help2)

    with k3:
        if kpis["school_ai_share"] is not None and kpis["n_ai_how"] >= logic.MIN_GROUP_RESPONDENTS:
            val3 = f"{kpis['school_ai_share']:.1%}"
            del3 = (
                f"{kpis['school_gap_pp']:+.1f} pp vs coding ({kpis['school_code_share']:.1%})"
                if (kpis["school_gap_pp"] is not None and kpis["n_code_how"] >= logic.MIN_GROUP_RESPONDENTS)
                else None
            )
            help3 = (
                f"Share citing 'School / University' in LearnAIHow (n = {kpis['n_ai_how']:,}) "
                f"vs LearnCodeHow (n = {kpis['n_code_how']:,})."
            )
        else:
            val3, del3, help3 = "N/A", None, f"Fewer than {logic.MIN_GROUP_RESPONDENTS} LearnAIHow responses."
        st.metric(label="School Share of AI Learning", value=val3, delta=del3, delta_color="off", help=help3)

    with k4:
        if kpis["employer_standardized_share"] is not None and kpis["n_aitry_valid"] >= logic.MIN_GROUP_RESPONDENTS:
            val4 = f"{kpis['employer_standardized_share']:.1%}"
            del4 = f"n = {kpis['n_aitry_valid']:,} respondents"
            help4 = "Share whose organization standardizes on one or a few approved AI tools/models (AITry, 2026, excl. 'Not sure')."
        else:
            val4, del4, help4 = "N/A", None, f"Fewer than {logic.MIN_GROUP_RESPONDENTS} AITry responses."
        st.metric(label="Approved Enterprise Toolsets", value=val4, delta=del4, delta_color="off", help=help4)

    st.divider()

    # ------------------------------------------------------------------
    # Figure 1: Active AI Learning Rate by Status (2025 vs 2026)
    # ------------------------------------------------------------------
    trend_df = ax5.learning_trend_by_status(df_all_f)
    title_1 = ax5.build_learning_trend_claim_title(kpis)
    sub1 = (
        f"Active AI learning ('on your own or at work', 2025 vs 2026) · Scope: {active_scope} · "
        f"n₂₀₂₅ = {n_learn25:,} | n₂₀₂₆ = {n_learn26:,}"
    )
    src1 = (
        f"Source: Stack Overflow Developer Survey 2025 (`LearnCodeAI`, n = {n_learn25:,}) & "
        f"2026 (`LearnAI`, n = {n_learn26:,}), ODbL · Voluntary respondents · Hatched when n < {logic.MIN_GROUP_RESPONDENTS}."
    )
    fig1 = _plot_learning_trend(trend_df, title_1, sub1, src1)
    st.pyplot(fig1, width="stretch")
    plt.close(fig1)

    st.divider()

    # ------------------------------------------------------------------
    # Figure 2: AI Learning Channels vs Coding Learning Channels (School Gap)
    # ------------------------------------------------------------------
    ch_df, n_ai_how, n_code_how = ax5.learning_channels_comparison(df_2026_f)
    if not ch_df.empty and n_ai_how >= logic.MIN_RESPONDENTS:
        title_2 = ax5.build_channels_claim_title(ch_df, n_ai_how, n_code_how, show_code_baseline)
        sub2 = (
            f"2026 learning channels · Scope: {active_scope} · "
            + (f"LearnAIHow n = {n_ai_how:,} | LearnCodeHow n = {n_code_how:,}" if show_code_baseline else f"LearnAIHow n = {n_ai_how:,}")
        )
        src2 = (
            f"Source: Stack Overflow Developer Survey 2026 (`LearnAIHow` n = {n_ai_how:,}; "
            f"`LearnCodeHow` n = {n_code_how:,}), ODbL · Multi-select · Excludes 'Other'."
        )
        fig2 = _plot_learning_channels(ch_df, show_code_baseline, title_2, sub2, src2)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)
    else:
        st.info(f"Too few 2026 `LearnAIHow` responses (n = {n_ai_how:,} < {logic.MIN_RESPONDENTS}) under this slice.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 3: Skill Drivers (CommunitySkills) OR Employer Tooling (AITry)
    # ------------------------------------------------------------------
    skills_df, n_skills = ax5.community_skills_ranking(df_2026_f)
    aitry_df, n_aitry, n_aitry_ns = ax5.employer_ai_try_distribution(df_2026_f)
    title_3 = ax5.build_signals_claim_title(signals_lens, skills_df, n_skills, aitry_df, n_aitry)

    if signals_lens == ax5.LENS_SKILLS:
        if not skills_df.empty and n_skills >= logic.MIN_RESPONDENTS:
            sub3 = f"2026 skill-choice drivers (`CommunitySkills`, up to 3 selections) · Scope: {active_scope} · n = {n_skills:,}"
            src3 = f"Source: Stack Overflow Developer Survey 2026 (`CommunitySkills`, n = {n_skills:,}), ODbL · Voluntary respondents."
            fig3 = _plot_signals_bars(skills_df, signals_lens, title_3, sub3, src3)
            st.pyplot(fig3, width="stretch")
            plt.close(fig3)
        else:
            st.info(f"Too few 2026 `CommunitySkills` responses (n = {n_skills:,} < {logic.MIN_RESPONDENTS}) under this slice.")
    else:
        if not aitry_df.empty and n_aitry >= logic.MIN_RESPONDENTS:
            sub3 = f"2026 employer AI tooling approach (`AITry`, excl. {n_aitry_ns:,} 'Not sure') · Scope: {active_scope} · n = {n_aitry:,}"
            src3 = f"Source: Stack Overflow Developer Survey 2026 (`AITry`, n = {n_aitry:,}), ODbL · Voluntary respondents."
            fig3 = _plot_signals_bars(aitry_df, signals_lens, title_3, sub3, src3)
            st.pyplot(fig3, width="stretch")
            plt.close(fig3)
        else:
            st.info(f"Too few 2026 `AITry` responses (n = {n_aitry:,} < {logic.MIN_RESPONDENTS}) under this slice.")

    st.divider()

    # ------------------------------------------------------------------
    # Synthesized 4-Pillar Curriculum Integration Roadmap for the Sponsor
    # ------------------------------------------------------------------
    st.markdown("### Prioritized Curriculum Integration Roadmap (Synthesized from Axes 1–5)")
    st.caption(
        "Actionable recommendation matrix for the Academic Director of a French Computer Science / Engineering School, "
        "grounded in 2025–2026 Stack Overflow survey evidence (voluntary respondents)."
    )
    st.dataframe(ax5.CURRICULUM_ROADMAP, hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # Underlying Data Tables
    # ------------------------------------------------------------------
    with st.expander("Underlying Data Tables (Axis 5)"):
        t1, t2, t3, t4 = st.tabs(
            ["AI Learning (2025 vs 2026)", "Learning Channels (School Gap)", "Skill Drivers (CommunitySkills)", "Employer Tooling (AITry)"]
        )
        with t1:
            t_tr = trend_df.copy()
            t_tr["learn_rate"] *= 100.0
            t_tr["margin_of_error"] *= 100.0
            st.dataframe(
                t_tr.rename(
                    columns={
                        "segment": "Segment",
                        "SurveyYear": "Survey Year",
                        "n_respondents": "Respondents (n)",
                        "learn_rate": "Learned AI (%)",
                        "margin_of_error": "±95% ME (pp)",
                        "low_sample": f"Low sample (n < {logic.MIN_GROUP_RESPONDENTS})",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Respondents (n)": st.column_config.NumberColumn(format="%d"),
                    "Learned AI (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t2:
            t_ch = ch_df.copy()
            t_ch["ai_share"] *= 100.0
            t_ch["code_share"] *= 100.0
            st.dataframe(
                t_ch[["channel", "ai_count", "ai_share", "code_count", "code_share", "ai_minus_code_pp"]].rename(
                    columns={
                        "channel": "Learning Channel",
                        "ai_count": "Learn AI (n)",
                        "ai_share": "Learn AI (%)",
                        "code_count": "Learn Code (n)",
                        "code_share": "Learn Code (%)",
                        "ai_minus_code_pp": "AI − Code (pp)",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Learn AI (n)": st.column_config.NumberColumn(format="%d"),
                    "Learn AI (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Learn Code (n)": st.column_config.NumberColumn(format="%d"),
                    "Learn Code (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "AI − Code (pp)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
        with t3:
            t_sk = skills_df.copy()
            t_sk["share"] *= 100.0
            t_sk["me_95"] *= 100.0
            st.dataframe(
                t_sk[["source", "count", "share", "me_95"]].rename(
                    columns={"source": "Skill Driver", "count": "n (2026)", "share": "Share (%)", "me_95": "±95% ME (pp)"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t4:
            t_at = aitry_df.copy()
            t_at["share"] *= 100.0
            t_at["me_95"] *= 100.0
            st.dataframe(
                t_at[["approach", "count", "share", "me_95"]].rename(
                    columns={"approach": "Employer AI Strategy", "count": "n (2026)", "share": "Share (%)", "me_95": "±95% ME (pp)"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )