"""Stack Overflow Developer Survey 2025–2026 Analytics App.

Sponsor: Academic Director of a French Computer Science / Engineering School.
Decision: Where and how to integrate AI tools into the curriculum?

Strict separation rule: UI, widgets, and chart rendering only — all data loading,
cleaning, harmonization, filtering, and aggregations live in `logic.py` and `src/logic/`.
All displayed UI text is 100% in English.
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import logic
from src.charts import ACCENT, GREY, INK, MUTED, add_source_footer, declutter, set_claim_title
from src.views.axis_1 import render_axis_1
from src.views.axis_2 import render_axis_2
from src.views.axis_3 import render_axis_3

# Must be the first Streamlit command in the script.
st.set_page_config(
    page_title="Stack Overflow 2026 · AI & Academic Curriculum",
    layout="wide",
)


@st.cache_data(show_spinner="Loading Stack Overflow 2025 & 2026 survey datasets…")
def get_survey_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and cache the harmonized 2025–2026 table and enriched 2026 table."""
    return logic.load_surveys()


start = time.perf_counter()
try:
    df_all, df_2026 = get_survey_data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("uv run python get_data.py", language="bash")
    st.stop()
load_seconds = time.perf_counter() - start

st.session_state.reruns = st.session_state.get("reruns", 0) + 1
st.session_state.filters_version = st.session_state.get("filters_version", 0)
v = st.session_state.filters_version

available_countries = sorted(df_all["Country"].dropna().unique().tolist())

# ---------------------------------------------------------------------------
# Sidebar: Sponsor context, global filters, reset button & bias notice
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Sponsor & Decision")
    st.info(
        "**Academic Director** (French CS / Engineering School)\n\n"
        "**Decision:** Where and how should generative and agentic AI be integrated into the curriculum?"
    )

    st.header("Global Filters")

    geo_scope = st.radio(
        "Geographic scope",
        options=logic.GEO_SCOPES,
        index=0,
        key=f"geo_scope_{v}",
        help=(
            "Compare global trends with the French market ('France only') "
            "or European peers."
        ),
    )

    selected_countries: list[str] = []
    if geo_scope == "Custom country selection":
        default_custom = [
            c
            for c in ("France", "Germany", "United Kingdom of Great Britain and Northern Ireland")
            if c in available_countries
        ]
        selected_countries = st.multiselect(
            "Countries to include",
            options=available_countries,
            default=default_custom,
            key=f"countries_{v}",
            placeholder="Select one or more countries",
        )

    selected_employment = st.multiselect(
        "Employment status",
        options=logic.EMPLOYMENT_ORDER,
        default=[],
        placeholder="All statuses",
        key=f"employment_{v}",
        help="Leave empty to include all statuses (employed, freelance, students, etc.).",
    )

    selected_ages = st.multiselect(
        "Age bracket",
        options=logic.AGE_ORDER,
        default=[],
        placeholder="All age brackets",
        key=f"age_{v}",
    )

    if st.button("Reset filters", width="stretch"):
        st.session_state.filters_version += 1
        st.rerun()

    st.divider()
    st.markdown("#### Methodological Note")
    st.caption(
        "Data come from a **voluntary online survey** "
        "(Stack Overflow Developer Survey 2025 & 2026, ODbL license). Respondents "
        "self-select: these metrics describe **survey respondents**, not all developers "
        "worldwide or in France."
    )
    st.caption(
        f"Data load (cached): {load_seconds:.2f} s · Session reruns: {st.session_state.reruns}"
    )

# ---------------------------------------------------------------------------
# Apply global filters (via logic.py, never mutating cached DataFrames)
# ---------------------------------------------------------------------------
selection = logic.filter_respondents(
    df_all,
    geo_scope=geo_scope,
    countries=selected_countries,
    employment_groups=selected_employment,
    age_groups=selected_ages,
)
selection_2026 = logic.filter_respondents(
    df_2026,
    geo_scope=geo_scope,
    countries=selected_countries,
    employment_groups=selected_employment,
    age_groups=selected_ages,
)
scope_label = logic.build_scope_label(
    geo_scope=geo_scope,
    countries=selected_countries,
    employment_groups=selected_employment,
    age_groups=selected_ages,
)


# ---------------------------------------------------------------------------
# Chart rendering helpers for the Main Dashboard (visual layer only)
# ---------------------------------------------------------------------------
def plot_adoption_by_status(
    df_status: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Grouped bar chart comparing 2025 (grey) vs 2026 (accent) AI adoption by status."""
    present_segments = (
        df_status.groupby("segment", observed=False)["n_respondents"]
        .sum()
        .loc[lambda s: s > 0]
        .index.tolist()
    )
    sub = df_status[df_status["segment"].isin(present_segments)].copy()

    pivot_rate = sub.pivot(index="segment", columns="SurveyYear", values="adoption_rate").reindex(present_segments)
    pivot_n = sub.pivot(index="segment", columns="SurveyYear", values="n_respondents").reindex(present_segments).fillna(0)

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(present_segments))
    width = 0.34

    for year, offset, color in [
        (2025, -width / 2, GREY),
        (2026, width / 2, ACCENT),
    ]:
        if year not in pivot_rate.columns:
            continue
        rates = (pivot_rate[year].fillna(0.0) * 100.0).to_numpy()
        counts = pivot_n[year].to_numpy().astype(int)

        for idx, (val, cnt) in enumerate(zip(rates, counts)):
            if cnt == 0:
                continue
            is_low = cnt < logic.MIN_GROUP_RESPONDENTS
            ax.bar(
                x[idx] + offset,
                val,
                width=width * 0.92,
                color=color,
                alpha=0.45 if is_low else 0.94,
                hatch="///" if is_low else None,
                edgecolor=color if is_low else "none",
            )
            tag = " ⚠" if is_low else ""
            ax.text(
                x[idx] + offset,
                val + 1.4,
                f"{val:.1f}%{tag}\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold" if (year == 2026 and not is_low) else "normal",
                color=INK if year == 2026 else MUTED,
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="2025 Survey (baseline)"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="2026 Survey"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper right", fontsize=9.2)

    ax.set_xticks(x)
    ax.set_xticklabels(present_segments, fontsize=9.8, color=INK)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of respondents using AI (%)", fontsize=9.8, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.5)
    declutter(ax, grid_axis="y")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.01)
    return fig


def plot_frequency_shift(
    df_freq: pd.DataFrame,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal grouped bar chart showing the shift toward daily AI usage (2025 vs 2026)."""
    order = logic.FREQUENCY_ORDER
    pivot_share = df_freq.pivot(index="ai_frequency", columns="SurveyYear", values="share").reindex(order)
    pivot_low = df_freq.pivot(index="ai_frequency", columns="SurveyYear", values="low_sample").reindex(order).fillna(True)

    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    y = np.arange(len(order))
    height = 0.34

    for year, offset, color in [
        (2025, -height / 2, GREY),
        (2026, height / 2, ACCENT),
    ]:
        if year not in pivot_share.columns:
            continue
        vals = (pivot_share[year].fillna(0.0) * 100.0).to_numpy()
        lows = pivot_low[year].to_numpy().astype(bool)

        for idx, (val, is_low) in enumerate(zip(vals, lows)):
            if pd.isna(pivot_share[year].iloc[idx]):
                continue
            ax.barh(
                y[idx] + offset,
                val,
                height=height * 0.9,
                color=color,
                alpha=0.45 if is_low else 0.94,
                hatch="///" if is_low else None,
                edgecolor=color if is_low else "none",
            )
            ax.text(
                val + 1.2,
                y[idx] + offset,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold" if (year == 2026 and idx == 0 and not is_low) else "normal",
                color=INK if year == 2026 else MUTED,
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="AI users · 2025"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="AI users · 2026"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="lower right", fontsize=9.2)

    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 95)
    ax.set_xlabel("Share among AI tool users (%)", fontsize=9.8, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.5)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.02)
    return fig


# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
st.title("AI in Software Development: Where Should It Sit in the Curriculum?")
st.caption(
    f"Stack Overflow Developer Survey **2025 vs 2026** (voluntary online respondents) · "
    f"Active scope: **{scope_label}**"
)

# ---------------------------------------------------------------------------
# Navigation tabs: Tab 0 (Main Dashboard) + 5 Axes (incremental group work)
# ---------------------------------------------------------------------------
(
    tab_main,
    tab_axis1,
    tab_axis2,
    tab_axis3,
    tab_axis4,
    tab_axis5,
) = st.tabs(
    [
        "Main Dashboard",
        "Axis 1: Profiles & Roles",
        "Axis 2: France vs Europe",
        "Axis 3: Workflow & AI Agents",
        "Axis 4: Trust & Risks",
        "Axis 5: Learning & Curriculum",
    ]
)

with tab_main:
    kpis = logic.compute_dashboard_kpis(selection)
    n26 = kpis["n_ai_valid_2026"]
    n25 = kpis["n_ai_valid_2025"]

    if n26 == 0 and n25 == 0:
        st.warning(
            "No respondents with valid AI answers match the active filters "
            f"(**{scope_label}**). Widen your selection or click **Reset filters**."
        )
    elif n26 < logic.MIN_RESPONDENTS:
        st.warning(
            f"Insufficient 2026 sample size: only **{n26:,} valid respondents** on `AISelect` "
            f"(minimum reliability threshold: **{logic.MIN_RESPONDENTS} respondents**, keeping the "
            "worst-case 95% margin of error around ±14 pp). Charts are hidden to avoid misleading "
            "percentages. Widen your filters in the sidebar."
        )
    else:
        # --- KPI Row ---
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            me_txt = (
                f"±{kpis['me_adoption_2026'] * 100:.1f} pp (95%)"
                if kpis["me_adoption_2026"] is not None
                else ""
            )
            st.metric(
                label="AI Respondents · 2026",
                value=f"{n26:,}",
                help=(
                    f"Respondents with a valid answer to AISelect in 2026 within this scope "
                    f"(vs n = {n25:,} in 2025). 95% margin of error on 2026 adoption rate: {me_txt}."
                ),
            )

        with c2:
            ad26_txt = f"{kpis['adoption_2026']:.1%}" if kpis["adoption_2026"] is not None else "N/A"
            ad_delta_txt = (
                f"{kpis['adoption_delta_pp']:+.1f} pp vs 2025"
                if (kpis["adoption_delta_pp"] is not None and n25 >= logic.MIN_GROUP_RESPONDENTS)
                else None
            )
            st.metric(
                label="AI Adoption · 2026",
                value=ad26_txt,
                delta=ad_delta_txt,
                help=(
                    f"Share of respondents using at least one AI tool in 2026 (n = {n26:,}) "
                    f"compared with 2025 ({kpis['adoption_2025']:.1%}, n = {n25:,})."
                    if kpis["adoption_2025"] is not None
                    else "Share of respondents using at least one AI tool in 2026."
                ),
            )

        with c3:
            daily26_txt = f"{kpis['daily_share_2026']:.1%}" if kpis["daily_share_2026"] is not None else "N/A"
            daily_delta_txt = (
                f"{kpis['daily_delta_pp']:+.1f} pp vs 2025"
                if (
                    kpis["daily_delta_pp"] is not None
                    and kpis["n_users_2025"] >= logic.MIN_GROUP_RESPONDENTS
                    and kpis["n_users_2026"] >= logic.MIN_GROUP_RESPONDENTS
                )
                else None
            )
            st.metric(
                label="Daily Usage · 2026",
                value=daily26_txt,
                delta=daily_delta_txt,
                help=(
                    f"Among AI users with reported usage frequency in 2026 (n = {kpis['n_users_2026']:,}) "
                    f"vs 2025 (n = {kpis['n_users_2025']:,})."
                ),
            )

        with c4:
            if (
                kpis["pro_minus_student_pp_2026"] is not None
                and kpis["n_pro_2026"] >= logic.MIN_GROUP_RESPONDENTS
                and kpis["n_student_2026"] >= logic.MIN_GROUP_RESPONDENTS
            ):
                gap_val = f"{kpis['pro_minus_student_pp_2026']:+.1f} pp"
                gap_help = (
                    f"Employed 2026: {kpis['pro_adoption_2026']:.1%} (n = {kpis['n_pro_2026']:,}) vs "
                    f"Students 2026: {kpis['student_adoption_2026']:.1%} (n = {kpis['n_student_2026']:,})."
                )
            else:
                gap_val = "N/A"
                gap_help = (
                    f"Displayed when both Employed (n = {kpis['n_pro_2026']:,}) and Student "
                    f"(n = {kpis['n_student_2026']:,}) reach at least {logic.MIN_GROUP_RESPONDENTS} respondents in 2026."
                )
            st.metric(
                label="Employed − Student Gap (2026)",
                value=gap_val,
                help=gap_help,
            )

        st.divider()

        # --- Key Figure 1: Adoption 2025 vs 2026 by activity status ---
        status_df = logic.adoption_by_status(selection)
        claim_title_1 = logic.build_dashboard_claim_title(kpis, geo_scope)
        subtitle_1 = (
            f"AI tool adoption rate (2025 vs 2026) · Scope: {scope_label} · "
            f"n₂₀₂₅ = {n25:,} | n₂₀₂₆ = {n26:,}"
        )
        source_1 = (
            f"Source: Stack Overflow Developer Survey 2025 (n = {n25:,}) & 2026 (n = {n26:,}), ODbL · "
            f"Voluntary respondents answering AISelect · Bars hatched when n < {logic.MIN_GROUP_RESPONDENTS}."
        )

        fig_status = plot_adoption_by_status(status_df, claim_title_1, subtitle_1, source_1)
        st.pyplot(fig_status, width="stretch")
        plt.close(fig_status)

        low_status = status_df[(status_df["n_respondents"] > 0) & (status_df["low_sample"])]
        if not low_status.empty:
            flagged = ", ".join(
                f"{r['segment']} {int(r['SurveyYear'])} (n={int(r['n_respondents'])})"
                for _, r in low_status.iterrows()
            )
            st.info(
                f"Low-sample caution (< {logic.MIN_GROUP_RESPONDENTS} respondents): {flagged}. "
                "Those bars are hatched and marked ⚠."
            )

        # --- Key Figure 2: Usage frequency intensification (2025 vs 2026) ---
        freq_df = logic.frequency_distribution(selection)
        if kpis["n_users_2026"] >= logic.MIN_GROUP_RESPONDENTS:
            claim_title_2 = logic.build_frequency_claim_title(kpis)
            subtitle_2 = (
                f"Highest declared usage frequency among AI users · Scope: {scope_label} · "
                f"n₂₀₂₅ = {kpis['n_users_2025']:,} | n₂₀₂₆ = {kpis['n_users_2026']:,}"
            )
            source_2 = (
                f"Source: Stack Overflow Developer Survey 2025 (n = {kpis['n_users_2025']:,} AI users) "
                f"& 2026 (n = {kpis['n_users_2026']:,} AI users), ODbL · "
                "2026 uses max declared frequency across AIFreq_1 to AIFreq_4."
            )
            fig_freq = plot_frequency_shift(freq_df, claim_title_2, subtitle_2, source_2)
            st.pyplot(fig_freq, width="stretch")
            plt.close(fig_freq)
        else:
            st.info(
                f"Too few 2026 AI users with reported frequency "
                f"(n = {kpis['n_users_2026']:,} < {logic.MIN_GROUP_RESPONDENTS}) to plot the frequency distribution."
            )

        # --- Executive synthesis for the sponsor ---
        with st.expander("Executive Summary for the Academic Director", expanded=True):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown("#### What the data shows")
                st.markdown(
                    "- **Rapid mainstream adoption:** across all respondents, AI adoption climbs from "
                    "**78.5% (2025)** to **83.4% (2026)** worldwide, and from **72.2%** to **76.1%** in France.\n"
                    "- **Shift to daily habits:** among AI users, daily reliance jumps from "
                    "**60.0%** to **75.9%** worldwide (+15.8 pp) and from **50.8%** to **70.8%** in France (+20.0 pp).\n"
                    "- **Academic warning signal:** in 2026, **employed professionals (87.3% worldwide; 77.7% France)** "
                    "significantly outpace **students (70.9% worldwide; 63.4% France)**."
                )
            with col_b:
                st.markdown("#### Limitations & caveats")
                st.markdown(
                    "- **Self-selection bias:** voluntary Stack Overflow respondents are not a statistically "
                    "weighted sample of all developers or all French students.\n"
                    "- **2026 wording change:** `AISelect` shifted from single-choice to multi-select referencing "
                    "*'in your role at work'*, which may widen the apparent student gap — though `LearnAI` "
                    "(*'on your own or at work'*) confirms the same pattern (**83.6%** employed vs **58.4%** students)."
                )
            with col_c:
                st.markdown("#### Recommended curriculum direction")
                st.markdown(
                    "- **Move beyond electives:** embed AI-assisted engineering directly into the **core curriculum** "
                    "as industry practices now move faster than student self-adoption.\n"
                    "- **Teach critical verification:** prioritize automated testing, code review, security auditing, "
                    "and agentic workflows over passive code generation.\n"
                    "- **Use the 5 axes** to target priority roles, tools, risks, and learning channels."
                )

        # --- Underlying data table ---
        with st.expander("Underlying Data Table (Main Dashboard)"):
            display_tbl = status_df.copy()
            display_tbl["adoption_rate"] = display_tbl["adoption_rate"] * 100.0
            display_tbl["margin_of_error"] = display_tbl["margin_of_error"] * 100.0
            display_tbl = display_tbl.rename(
                columns={
                    "segment": "Segment",
                    "SurveyYear": "Survey Year",
                    "n_respondents": "Respondents (n)",
                    "adoption_rate": "AI Adoption (%)",
                    "margin_of_error": "±95% Margin (pp)",
                    "low_sample": f"Low sample (n < {logic.MIN_GROUP_RESPONDENTS})",
                }
            )
            st.dataframe(
                display_tbl,
                hide_index=True,
                width="stretch",
                column_config={
                    "Respondents (n)": st.column_config.NumberColumn(format="%d"),
                    "AI Adoption (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "±95% Margin (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )

        # --- Explicit 2025 <-> 2026 harmonization documentation ---
        with st.expander("2025 ↔ 2026 Methodological Harmonization Table"):
            st.dataframe(logic.HARMONIZATION_TABLE, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 1 — Axis 1: Profiles, Seniority, Degrees & Developer Roles (Step 2)
# ---------------------------------------------------------------------------
with tab_axis1:
    render_axis_1(selection, scope_label=scope_label, filters_version=v)

# ---------------------------------------------------------------------------
# Tab 2 — Axis 2: France vs European Peers & Global Benchmark (Step 3)
# ---------------------------------------------------------------------------
with tab_axis2:
    render_axis_2(
        df_all=df_all,
        df_2026=df_2026,
        geo_scope=geo_scope,
        selected_countries=selected_countries,
        selected_employment=selected_employment,
        selected_ages=selected_ages,
        filters_version=v,
    )


# ---------------------------------------------------------------------------
# Tab 3 — Axis 3: Concrete Workflow Uses, Languages & Coding Agents (Step 4)
# ---------------------------------------------------------------------------
with tab_axis3:
    render_axis_3(selection_2026, scope_label=scope_label, filters_version=v)


# ---------------------------------------------------------------------------
# Placeholders for Axes 4 and 5 (implemented incrementally in Steps 5 to 6)
# ---------------------------------------------------------------------------
AXIS_PLACEHOLDERS = [
    (
        tab_axis4,
        "Axis 4 — Trust, Costly AI Mistakes & Critical Verification Habits",
        "axis-4-aaron",
        "Step 5",
        "Why do respondents remain cautious about AI (plausible but wrong code, complex tasks, security, "
        "skill atrophy) and which verification habits (`AIWorkNext`) should the school mandate?",
        "`AISentiment`/`AISent`, `AITrust`/`AIAcc`, `AIComplex`, `Disruption`, `AIWorkNext`, `AIAvoid`, `KnowledgeSourceAI`",
    ),
    (
        tab_axis5,
        "Axis 5 — AI Learning Channels, School Gap & Curriculum Roadmap",
        "axis-5-raphael",
        "Step 6",
        "How are developers and students actually learning AI in 2026 (school share vs self-learning), "
        "what organizational policies await graduates, and what curriculum priorities emerge?",
        "`LearnAI`, `LearnAIHow`, `LearnCode`, `LearnCodeHow`, `CommunitySkills`, `AIUse`, `AITry`, `Employment`",
    ),
]

for tab_obj, heading, branch, step_label, question, cols_desc in AXIS_PLACEHOLDERS:
    with tab_obj:
        st.subheader(heading)
        st.info(
            f"**Module scheduled for implementation ({step_label} · branch `{branch}`)**\n\n"
            f"- **Sponsor question:** {question}\n"
            f"- **Target columns:** {cols_desc}\n"
            f"- **Target architecture:** pure logic in `src/logic/{branch.split('-')[0]}_{branch.split('-')[1]}.py` "
            f"and Streamlit view in `src/views/{branch.split('-')[0]}_{branch.split('-')[1]}.py`."
        )