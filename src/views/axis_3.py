"""Axis 3 Streamlit View — 2026 Workflow Uses, Perceived Usefulness, Coding Agents & Languages.

Strict separation rule: UI controls and Matplotlib rendering only.
All data parsing, aggregations, and claim titles live in `src/logic/axis_3.py`.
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
from src.logic import axis_3 as ax3

IMPACT_COLORS = {
    "Very useful": ACCENT,
    "Useful": ACCENT_SOFT,
    "No strong opinion": "#CBD5E1",
    "Impractical / Not useful": "#94A3B8",
}


def _plot_workflow_tasks(
    wf_df: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Paired horizontal bar chart comparing current AI workflow use vs expected growth (2026)."""
    n_rows = len(wf_df)
    fig, ax = plt.subplots(figsize=(9.8, max(5.2, 0.44 * n_rows + 1.6)))
    y = np.arange(n_rows)
    h = 0.36

    cur_vals = (wf_df["current_rate"].fillna(0.0) * 100.0).to_numpy()
    exp_vals = (wf_df["expect_more_rate"].fillna(0.0) * 100.0).to_numpy()

    # Highlight the #1 expected growth task with a subtle border/label callout
    max_exp_idx = int(np.argmax(exp_vals)) if len(exp_vals) > 0 else -1

    ax.barh(y - h / 2, cur_vals, height=h * 0.92, color=ACCENT, alpha=0.92, label="Currently use AI / agents (2026)")
    ax.barh(y + h / 2, exp_vals, height=h * 0.92, color=GREY, alpha=0.90, label="Expect to use AI more next year")

    for idx in range(n_rows):
        ax.text(
            cur_vals[idx] + 1.0,
            y[idx] - h / 2,
            f"{cur_vals[idx]:.1f}%",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold" if idx < 4 else "normal",
            color=INK,
        )
        is_top_exp = idx == max_exp_idx and exp_vals[idx] > 0
        exp_lbl = f"{exp_vals[idx]:.1f}%  ★ #1 growth" if is_top_exp else f"{exp_vals[idx]:.1f}%"
        ax.text(
            exp_vals[idx] + 1.0,
            y[idx] + h / 2,
            exp_lbl,
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if is_top_exp else "normal",
            color=ACCENT if is_top_exp else MUTED,
        )

    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=8.8)
    ax.set_yticks(y)
    ax.set_yticklabels(wf_df["task"].tolist(), fontsize=9.1, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(92.0, float(np.nanmax(cur_vals)) + 16.0))
    ax.set_xlabel("Share of valid respondents selecting each task (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.1)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def _plot_impact_stacked(
    imp_df: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """100% horizontal stacked bar chart for 2026 `AIImpact_1..7` perceived usefulness."""
    n_rows = len(imp_df)
    fig, ax = plt.subplots(figsize=(9.8, max(4.1, 0.56 * n_rows + 1.7)))
    y = np.arange(n_rows)
    bar_h = 0.58

    left = np.zeros(n_rows)
    for level in ax3.AI_IMPACT_SCALE_ORDER:
        vals = imp_df[level].to_numpy(dtype=float) * 100.0
        for idx in range(n_rows):
            is_low = bool(imp_df["low_sample"].iloc[idx])
            ax.barh(
                y[idx],
                vals[idx],
                left=left[idx],
                height=bar_h,
                color=IMPACT_COLORS[level],
                alpha=0.45 if is_low else 0.95,
                hatch="///" if is_low else None,
                edgecolor="white",
                linewidth=0.7,
            )
            if vals[idx] >= 10.0 and not is_low:
                dark_bg = level in {"Very useful", "Impractical / Not useful"}
                ax.text(
                    left[idx] + vals[idx] / 2.0,
                    y[idx],
                    f"{vals[idx]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.1,
                    fontweight="bold" if level == "Very useful" else "normal",
                    color="white" if dark_bg else INK,
                )
        left += vals

    for idx, row in imp_df.iterrows():
        is_low = bool(row["low_sample"])
        tag = " ⚠" if is_low else ""
        u_pct = float(row["useful_share"]) * 100.0
        ax.text(
            101.6,
            y[idx],
            f"{u_pct:.1f}% useful{tag} (n={int(row['n_applicable']):,})",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if idx < 2 and not is_low else "normal",
            color=ACCENT if idx < 2 and not is_low else INK,
        )

    handles = [plt.Rectangle((0, 0), 1, 1, color=IMPACT_COLORS[lvl], label=lvl) for lvl in ax3.AI_IMPACT_SCALE_ORDER]
    ax.legend(handles=handles, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0.0, -0.25), fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(imp_df["activity"].tolist(), fontsize=9.4, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of applicable 2026 respondents (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.2)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.04)
    return fig


def _plot_ecosystem_bars(
    eco_df: pd.DataFrame,
    view_name: str,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal bar chart for 2026 Coding Agents, LLM Vendors, or Language AI attachment rates."""
    n_rows = len(eco_df)
    fig, ax = plt.subplots(figsize=(9.8, max(4.3, 0.42 * n_rows + 1.6)))
    y = np.arange(n_rows)

    is_lang = view_name == ax3.ECO_LANGUAGES
    labels = eco_df["language"].tolist() if is_lang else eco_df["item"].tolist()
    vals = (eco_df["ai_attachment_rate" if is_lang else "share"].fillna(0.0) * 100.0).to_numpy()

    for idx in range(n_rows):
        lbl = labels[idx]
        is_low = bool(eco_df["low_sample"].iloc[idx]) if is_lang else False
        is_mistral = "Mistral" in lbl
        if is_lang:
            color = ACCENT if vals[idx] >= 85.0 else (ACCENT_SOFT if vals[idx] >= 75.0 else GREY)
        else:
            color = ACCENT if idx < 2 else (ACCENT_SOFT if (idx == 2 or is_mistral) else GREY)

        ax.barh(
            y[idx],
            vals[idx],
            height=0.64,
            color=color,
            alpha=0.45 if is_low else 0.92,
            hatch="///" if is_low else None,
            edgecolor=color if is_low else "none",
        )
        if is_lang:
            nw = int(eco_df["n_worked"].iloc[idx])
            na = int(eco_df["n_used_ai"].iloc[idx])
            tag = " ⚠" if is_low else ""
            txt = f"{vals[idx]:.1f}%{tag} ({na:,} / {nw:,} users)"
        else:
            cnt = int(eco_df["count"].iloc[idx])
            txt = f"{vals[idx]:.1f}% (n={cnt:,})"
            if is_mistral:
                txt += " · French AI vendor"

        ax.text(
            vals[idx] + 1.1,
            y[idx],
            txt,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if (idx < 3 or is_mistral) and not is_low else "normal",
            color=ACCENT if is_mistral else INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.3, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 125 if is_lang else max(95.0, float(np.nanmax(vals)) + 24.0))
    xlabel = (
        "Share of language developers using AI with that language (%)"
        if is_lang
        else "Share of valid respondents who used the tool/vendor in the past year (%)"
    )
    ax.set_xlabel(xlabel, fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.2)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


def render_axis_3(
    df_2026_selection: pd.DataFrame,
    scope_label: str,
    filters_version: int,
) -> None:
    """Render Tab 3 — Axis 3: Concrete 2026 Workflow Uses, Usefulness, Agents & Languages."""
    st.subheader("Axis 3 — Concrete Workflow Uses, Languages & Coding Agents (2026)")
    st.caption(
        "Which software lifecycle tasks, coding agents, LLM vendors, and programming languages see the highest "
        "AI integration and perceived usefulness in 2026? Voluntary Stack Overflow 2026 survey respondents."
    )

    # ------------------------------------------------------------------
    # Local Axis 3 exploration controls (synced with filters_version)
    # ------------------------------------------------------------------
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 0.7])
        with c1:
            intensity_filter = st.radio(
                "AI usage intensity (2026)",
                options=ax3.INTENSITY_OPTIONS,
                index=0,
                key=f"ax3_intensity_{filters_version}",
            )
        with c2:
            selected_families = st.multiselect(
                "Filter by curriculum track",
                options=ax1.ROLE_FAMILY_ORDER,
                default=[],
                placeholder="All role tracks",
                key=f"ax3_families_{filters_version}",
            )
        with c3:
            eco_view = st.selectbox(
                "AI ecosystem lens (Figure 3)",
                options=ax3.ECOSYSTEM_VIEWS,
                index=0,
                key=f"ax3_eco_{filters_version}",
                help="Explore 2026 coding agents, LLM vendors, or programming language AI attachment rates.",
            )
        with c4:
            top_n_eco = st.slider(
                "Top items",
                min_value=8,
                max_value=16,
                value=12,
                step=1,
                key=f"ax3_topn_{filters_version}",
            )

    axis_df = ax3.filter_axis3_respondents(
        df_2026_selection,
        role_families=selected_families,
        intensity_filter=intensity_filter,
    )
    active_scope = ax3.build_axis3_scope_label(
        scope_label,
        role_families=selected_families,
        intensity_filter=intensity_filter,
    )

    kpis = ax3.compute_axis3_kpis(axis_df)
    n_wf = kpis["n_workflow_valid"]

    # ------------------------------------------------------------------
    # Guardrail: stop chart rendering below MIN_RESPONDENTS (50)
    # ------------------------------------------------------------------
    if n_wf == 0:
        st.warning(
            f"No 2026 respondents with workflow answers (`AIWorkCurrentlyUse`) match the active filters "
            f"(**{active_scope}**). Widen your selection or click **Reset filters**."
        )
        return

    if n_wf < logic.MIN_RESPONDENTS:
        st.warning(
            f"Insufficient 2026 sample size in Axis 3: only **{n_wf:,} valid respondents** on `AIWorkCurrentlyUse` "
            f"(minimum reliability threshold: **{logic.MIN_RESPONDENTS}**). Active scope: **{active_scope}**. "
            "Charts are hidden to avoid misleading percentages."
        )
        return

    # ------------------------------------------------------------------
    # KPI Row
    # ------------------------------------------------------------------
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric(
            label="Workflow Respondents · 2026",
            value=f"{n_wf:,}",
            help=(
                f"2026 respondents answering AIWorkCurrentlyUse (n = {n_wf:,}); "
                f"AIWorkExpectMore: n = {kpis['n_expect_more_valid']:,}; "
                f"Coding agents: n = {kpis['n_agents_valid']:,}."
            ),
        )

    with m2:
        st.metric(
            label="#1 Current AI Task (2026)",
            value=f"{kpis['top_cur_rate']:.1%}" if kpis["top_cur_rate"] is not None else "N/A",
            delta=kpis["top_cur_task"],
            delta_color="off",
            help=f"Most frequently integrated workflow task in 2026 (n = {n_wf:,}).",
        )

    with m3:
        st.metric(
            label="#1 Expected Growth Task",
            value=f"{kpis['top_exp_rate']:.1%}" if kpis["top_exp_rate"] is not None else "N/A",
            delta=kpis["top_exp_task"],
            delta_color="off",
            help=f"Top task where respondents expect MORE AI integration next year (n = {kpis['n_expect_more_valid']:,}).",
        )

    with m4:
        ag_sub = (
            f"{kpis['top_agent_name']} (avg {kpis['avg_agents_used']:.1f} agents/dev)"
            if kpis["avg_agents_used"] is not None
            else kpis["top_agent_name"]
        )
        st.metric(
            label="#1 Coding Agent (2026)",
            value=f"{kpis['top_agent_rate']:.1%}" if kpis["top_agent_rate"] is not None else "N/A",
            delta=ag_sub,
            delta_color="off",
            help=f"Share among respondents who used coding agents in the past year (n = {kpis['n_agents_valid']:,}).",
        )

    st.divider()

    # ------------------------------------------------------------------
    # Figure 1: Workflow Tasks (Currently Use vs Expect More)
    # ------------------------------------------------------------------
    wf_df, n_cur, n_exp = ax3.workflow_tasks_table(axis_df, top_n=16)
    title_1 = ax3.build_workflow_claim_title(wf_df, n_cur)
    subtitle_1 = (
        f"2026 software workflow tasks: current AI use vs expected growth · Scope: {active_scope} · "
        f"n_current = {n_cur:,} | n_expect_more = {n_exp:,}"
    )
    source_1 = (
        f"Source: Stack Overflow Developer Survey 2026 (`AIWorkCurrentlyUse` n = {n_cur:,}; "
        f"`AIWorkExpectMore` n = {n_exp:,}), ODbL · Voluntary respondents · Multi-select."
    )
    fig_wf = _plot_workflow_tasks(wf_df, title_1, subtitle_1, source_1)
    st.pyplot(fig_wf, width="stretch")
    plt.close(fig_wf)

    st.divider()

    # ------------------------------------------------------------------
    # Figure 2: Perceived Usefulness by Engineering Activity (AIImpact_1..7)
    # ------------------------------------------------------------------
    imp_df = ax3.impact_usefulness_table(axis_df)
    if not imp_df.empty:
        title_2 = ax3.build_impact_claim_title(imp_df)
        min_n_imp = int(imp_df["n_applicable"].min())
        max_n_imp = int(imp_df["n_applicable"].max())
        subtitle_2 = (
            f"2026 perceived AI usefulness (`AIImpact_1..7`, excl. 'Not applicable') · Scope: {active_scope} · "
            f"n = {min_n_imp:,}–{max_n_imp:,} per activity"
        )
        source_2 = (
            "Source: Stack Overflow Developer Survey 2026 (`AIImpact_1`–`AIImpact_7`), ODbL · "
            f"Voluntary respondents · 'Not applicable' excluded from percentages · Hatched when n < {logic.MIN_GROUP_RESPONDENTS}."
        )
        fig_imp = _plot_impact_stacked(imp_df, title_2, subtitle_2, source_2)
        st.pyplot(fig_imp, width="stretch")
        plt.close(fig_imp)

    st.divider()

    # ------------------------------------------------------------------
    # Figure 3: 2026 Ecosystem Explorer (Coding Agents / LLM Vendors / Languages)
    # ------------------------------------------------------------------
    agents_df, n_agents = ax3.multiselect_ranking(axis_df, "AICodeAgentHaveWorkedWith", top_n=top_n_eco)
    llms_df, n_llms = ax3.multiselect_ranking(axis_df, "LLMHaveWorkedWith", top_n=top_n_eco)
    lang_df, n_lang_both = ax3.language_ai_attachment_table(axis_df, top_n=top_n_eco)

    if eco_view == ax3.ECO_AGENTS:
        eco_df, n_eco, q_col = agents_df, n_agents, "AICodeAgentHaveWorkedWith"
    elif eco_view == ax3.ECO_LLMS:
        eco_df, n_eco, q_col = llms_df, n_llms, "LLMHaveWorkedWith"
    else:
        eco_df, n_eco, q_col = lang_df, n_lang_both, "LanguagesUsedAI / LanguagesHaveWorkedWith"

    if not eco_df.empty and n_eco >= logic.MIN_GROUP_RESPONDENTS:
        title_3 = ax3.build_ecosystem_claim_title(eco_df, eco_view, n_eco)
        subtitle_3 = f"2026 {eco_view} · Scope: {active_scope} · n = {n_eco:,} valid respondents"
        source_3 = (
            f"Source: Stack Overflow Developer Survey 2026 (`{q_col}`, n = {n_eco:,}), ODbL · "
            "Voluntary respondents · Multi-select."
        )
        fig_eco = _plot_ecosystem_bars(eco_df, eco_view, title_3, subtitle_3, source_3)
        st.pyplot(fig_eco, width="stretch")
        plt.close(fig_eco)
    else:
        st.info(
            f"Too few valid 2026 respondents on `{q_col}` (n = {n_eco:,} < {logic.MIN_GROUP_RESPONDENTS}) "
            "to plot this ecosystem lens under the active filters."
        )

    # ------------------------------------------------------------------
    # Curriculum Takeaways Expander
    # ------------------------------------------------------------------
    with st.expander("Axis 3 Takeaways for Curriculum & Lab Design", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### What the 2026 workflow & ecosystem data show")
            st.markdown(
                "- **Beyond autocomplete to full lifecycle engineering:** AI is already mainstream for **code generation (75.0%)**, "
                "**debugging/refactoring (68.5%)**, **testing (61.7%)**, and **documentation (53.8%)**, while **security auditing & fixes "
                "(43.3%)** ranks #1 for expected growth over the next year.\n"
                "- **Clear usefulness hierarchy (`AIImpact`):** Implementation, debugging/refactoring, and documentation deliver the highest "
                "reported usefulness (~70–78% useful), whereas human **communication** remains poorly served by AI.\n"
                "- **Agentic & multi-vendor stack (with a French Mistral footprint):** **Claude Code (68.4%)** and **GitHub Copilot (61.3%)** "
                "lead coding agents; in France, **Mistral AI reaches 32.7%** (3.3× global share) and **Mistral Vibe reaches 12.0%**."
            )
        with col_b:
            st.markdown("#### Concrete syllabus recommendations")
            st.markdown(
                "- **Go AI-native in high-attachment labs:** Python (**92.9%**), Rust (**92.7%**), TypeScript (**91.1%**), Go (**88.7%**), "
                "and JavaScript (**86.0%**) should integrate coding agents into testing, refactoring, and codebase onboarding labs.\n"
                "- **Keep fundamentals-first checkpoints in systems courses:** C (**60.1%**), C++ (**71.2%**), and Assembly (**53.1%**) show "
                "substantially lower AI attachment — ideal courses to anchor core mental models before agentic delegation.\n"
                "- **Stay vendor-agnostic & include European open-weight models:** teach CLI/IDE agent workflows transferable across "
                "Anthropic, OpenAI, Google, and **Mistral** rather than locking labs to one proprietary assistant."
            )

    # ------------------------------------------------------------------
    # Underlying Data Tables
    # ------------------------------------------------------------------
    with st.expander("Underlying Data Tables (Axis 3 · 2026)"):
        t1, t2, t3, t4, t5 = st.tabs(
            ["Workflow Tasks", "Perceived Usefulness (AIImpact)", "Coding Agents", "LLM Vendors", "Languages & AI Attachment"]
        )
        with t1:
            tw = wf_df.copy()
            tw["current_rate"] *= 100.0
            tw["expect_more_rate"] *= 100.0
            st.dataframe(
                tw[["task", "current_count", "current_rate", "expect_more_count", "expect_more_rate"]].rename(
                    columns={
                        "task": "Workflow Task",
                        "current_count": "Current (n)",
                        "current_rate": "Currently Use (%)",
                        "expect_more_count": "Expect More (n)",
                        "expect_more_rate": "Expect More (%)",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Current (n)": st.column_config.NumberColumn(format="%d"),
                    "Currently Use (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Expect More (n)": st.column_config.NumberColumn(format="%d"),
                    "Expect More (%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )
        with t2:
            ti = imp_df.copy()
            for col in [*ax3.AI_IMPACT_SCALE_ORDER, "useful_share"]:
                ti[col] *= 100.0
            st.dataframe(
                ti[["activity", "n_applicable", "n_not_applicable", *ax3.AI_IMPACT_SCALE_ORDER, "useful_share"]].rename(
                    columns={
                        "activity": "Activity",
                        "n_applicable": "Applicable (n)",
                        "n_not_applicable": "Not applicable (n)",
                        "useful_share": "Useful + Very Useful (%)",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Applicable (n)": st.column_config.NumberColumn(format="%d"),
                    "Not applicable (n)": st.column_config.NumberColumn(format="%d"),
                    **{c: st.column_config.NumberColumn(format="%.1f%%") for c in [*ax3.AI_IMPACT_SCALE_ORDER, "Useful + Very Useful (%)"]},
                },
            )
        with t3:
            ta = agents_df.copy()
            ta["share"] *= 100.0
            ta["me_95"] *= 100.0
            st.dataframe(
                ta.rename(columns={"item": "Coding Agent", "count": "Users (n)", "share": "Share (%)", "me_95": "±95% ME (pp)"}),
                hide_index=True,
                width="stretch",
                column_config={
                    "Users (n)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t4:
            tl = llms_df.copy()
            tl["share"] *= 100.0
            tl["me_95"] *= 100.0
            st.dataframe(
                tl.rename(columns={"item": "LLM Vendor", "count": "Users (n)", "share": "Share (%)", "me_95": "±95% ME (pp)"}),
                hide_index=True,
                width="stretch",
                column_config={
                    "Users (n)": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% ME (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t5:
            tlg = lang_df.copy()
            tlg["ai_attachment_rate"] *= 100.0
            tlg["overall_ai_share"] *= 100.0
            st.dataframe(
                tlg[["language", "n_worked", "n_used_ai", "ai_attachment_rate", "overall_ai_share"]].rename(
                    columns={
                        "language": "Language",
                        "n_worked": "Worked With (n)",
                        "n_used_ai": "Used AI With (n)",
                        "ai_attachment_rate": "AI Attachment (%)",
                        "overall_ai_share": "Share of All AI Language Users (%)",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Worked With (n)": st.column_config.NumberColumn(format="%d"),
                    "Used AI With (n)": st.column_config.NumberColumn(format="%d"),
                    "AI Attachment (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Share of All AI Language Users (%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )
