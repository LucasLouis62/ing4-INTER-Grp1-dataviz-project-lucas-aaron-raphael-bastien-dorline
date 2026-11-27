"""Axis 2 Streamlit View — France vs European Peers & Global Benchmark.

Strict separation rule: UI controls and Matplotlib rendering only.
All data transformations, aggregations, and claim titles live in `src/logic/axis_2.py`.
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
from src.logic import axis_2 as ax2

# Ordered palettes for 100% stacked charts (context in neutral greys, key message in warm accents)
DAILY_BAND_COLORS = {
    "<1 h (not daily)": "#E5E7EB",
    "<1 h / day": "#CBD5E1",
    "1–2 h / day": "#94A3B8",
    "2–4 h / day": ACCENT_SOFT,
    "4+ h / day": ACCENT,
}

POLICY_BAND_COLORS = {
    "Measured in performance": "#9A3412",  # Deep burnt rust
    "Expected for some work": ACCENT,
    "Approved tools & guidance": ACCENT_SOFT,
    "Varies by team": "#CBD5E1",
    "Optional / individual": "#E2E8F0",
    "No AI at work": "#94A3B8",
}


def _plot_country_benchmark(
    ctry_df: pd.DataFrame,
    metric: str,
    eu_avg_2026: float | None,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """Horizontal 2025 -> 2026 dumbbell chart highlighting France against European & global peers."""
    n_rows = len(ctry_df)
    fig_h = max(4.8, min(9.8, 0.42 * n_rows + 1.8))
    fig, ax = plt.subplots(figsize=(9.8, fig_h))
    y = np.arange(n_rows)

    if eu_avg_2026 is not None:
        eu_pct = eu_avg_2026 * 100.0
        ax.axvline(eu_pct, color=GREY_DARK, linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)
        ax.text(
            eu_pct + 0.7,
            n_rows - 0.55,
            f"Europe (excl. FR) 2026: {eu_pct:.1f}%",
            fontsize=8.3,
            color=GREY_DARK,
            va="bottom",
            ha="left",
        )

    for idx, row in ctry_df.iterrows():
        is_fr = bool(row["is_france"])
        has25 = row["n_2025"] > 0 and pd.notna(row["rate_2025"])
        has26 = row["n_2026"] > 0 and pd.notna(row["rate_2026"])
        low25 = bool(row["low_sample_2025"])
        low26 = bool(row["low_sample_2026"])

        v25 = float(row["rate_2025"]) * 100.0 if has25 else np.nan
        v26 = float(row["rate_2026"]) * 100.0 if has26 else np.nan

        if is_fr:
            ax.axhspan(idx - 0.42, idx + 0.42, color="#FFF7ED", zorder=0)

        dot26_color = ACCENT if is_fr else ("#374151" if bool(row["is_europe"]) else "#64748B")
        seg_color = ACCENT if is_fr else "#9CA3AF"

        if has25 and has26:
            ax.plot(
                [v25, v26],
                [y[idx], y[idx]],
                color=seg_color,
                linewidth=2.8 if is_fr else 1.8,
                alpha=0.92 if is_fr else 0.70,
                zorder=2,
            )

        if has25:
            ax.scatter(
                v25,
                y[idx],
                s=58 if is_fr else 44,
                color="white" if low25 else GREY,
                edgecolors=ACCENT if is_fr else GREY_DARK,
                linewidths=1.2,
                zorder=3,
            )

        if has26:
            ax.scatter(
                v26,
                y[idx],
                s=95 if is_fr else 62,
                color="white" if low26 else dot26_color,
                edgecolors=dot26_color,
                linewidths=1.8 if is_fr else 1.4,
                zorder=4,
            )
            tag = " ⚠" if low26 else ""
            delta_str = ""
            if has25 and not low25 and not low26 and pd.notna(row["delta_pp"]):
                delta_str = f" ({float(row['delta_pp']):+.1f} pp)"
            label_x = max(v26, v25) + 1.5 if has25 else v26 + 1.5
            ax.text(
                label_x,
                y[idx],
                f"{v26:.1f}%{tag}{delta_str} · n={int(row['n_2026']):,}",
                va="center",
                ha="left",
                fontsize=8.5 if is_fr else 8.1,
                fontweight="bold" if is_fr else "normal",
                color=ACCENT if is_fr else INK,
            )

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=GREY, markeredgecolor=GREY_DARK, markersize=6.5, label="2025 Survey"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#374151", markeredgecolor="#374151", markersize=7, label="2026 · European peers"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#64748B", markeredgecolor="#64748B", markersize=7, label="2026 · Non-European peers"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ACCENT, markeredgecolor=ACCENT, markersize=8.5, label="2026 · France"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.17 if n_rows <= 10 else -0.11),
        fontsize=8.6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(ctry_df["country"].tolist(), fontsize=9.4, color=INK)
    for tick_label, is_fr in zip(ax.get_yticklabels(), ctry_df["is_france"].tolist()):
        if is_fr:
            tick_label.set_fontweight("bold")
            tick_label.set_color(ACCENT)
    ax.invert_yaxis()
    ax.set_xlim(40, 124)
    xlabel = "Share of respondents using AI (%)" if metric == ax2.METRIC_ADOPTION else "Share of AI users using AI daily (%)"
    ax.set_xlabel(xlabel, fontsize=9.6, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.3)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.03)
    return fig


def _plot_stacked_100(
    df: pd.DataFrame,
    band_order: list[str],
    color_map: dict[str, str],
    summary_col: str,
    summary_suffix: str,
    title: str,
    subtitle: str,
    source_text: str,
) -> plt.Figure:
    """100% horizontal stacked bar chart with France emphasized and right-side summary callout."""
    n_rows = len(df)
    fig_h = max(3.6, 0.58 * n_rows + 1.9)
    fig, ax = plt.subplots(figsize=(9.8, fig_h))
    y = np.arange(n_rows)
    bar_h = 0.56

    left = np.zeros(n_rows)
    for band in band_order:
        vals = df[band].to_numpy(dtype=float) * 100.0
        for idx in range(n_rows):
            is_low = bool(df["low_sample"].iloc[idx])
            ax.barh(
                y[idx],
                vals[idx],
                left=left[idx],
                height=bar_h,
                color=color_map[band],
                alpha=0.45 if is_low else 0.96,
                hatch="///" if is_low else None,
                edgecolor="white",
                linewidth=0.7,
            )
            if vals[idx] >= 9.0 and not is_low:
                dark_bg = color_map[band] in {ACCENT, "#9A3412", "#94A3B8"}
                ax.text(
                    left[idx] + vals[idx] / 2.0,
                    y[idx],
                    f"{vals[idx]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold" if dark_bg else "normal",
                    color="white" if dark_bg else INK,
                )
        left += vals

    for idx, row in df.iterrows():
        is_fr = bool(row["is_france"])
        is_low = bool(row["low_sample"])
        tag = " ⚠" if is_low else ""
        s_pct = float(row[summary_col]) * 100.0
        ax.text(
            101.6,
            y[idx],
            f"{s_pct:.1f}% {summary_suffix}{tag} (n={int(row['n_respondents']):,})",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if is_fr else "normal",
            color=ACCENT if is_fr else INK,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color_map[b], label=b)
        for b in band_order
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=min(3, len(band_order)),
        loc="lower left",
        bbox_to_anchor=(0.0, -0.32 if len(band_order) > 5 else -0.24),
        fontsize=8.3,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(df["entity"].tolist(), fontsize=9.4, color=INK)
    for tick_label, is_fr in zip(ax.get_yticklabels(), df["is_france"].tolist()):
        if is_fr:
            tick_label.set_fontweight("bold")
            tick_label.set_color(ACCENT)
    ax.invert_yaxis()
    ax.set_xlim(0, 146)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of 2026 respondents (%)", fontsize=9.5, color=MUTED)
    set_claim_title(ax, title, subtitle=subtitle, fontsize=11.2)
    declutter(ax, grid_axis="x")

    fig.tight_layout()
    add_source_footer(fig, source_text, y=-0.04)
    return fig


def render_axis_2(
    df_all: pd.DataFrame,
    df_2026: pd.DataFrame,
    geo_scope: str,
    selected_countries: list[str],
    selected_employment: list[str],
    selected_ages: list[str],
    filters_version: int,
) -> None:
    """Render Tab 2 — Axis 2: France vs European Peers & Global Benchmark."""
    st.subheader("Axis 2 — France vs European Peers & Global Benchmark")
    st.caption(
        "How does the French market compare with major European hubs and North America on AI adoption, "
        "daily workday intensity (`AIDaily`), and workplace AI policies (`AIUse`)? Voluntary survey respondents."
    )

    if geo_scope != "Worldwide":
        st.info(
            f"Sidebar geographic filter is set to **{geo_scope}**. To keep the territorial benchmark meaningful, "
            "Axis 2 retains all benchmark geographies while applying your global **Employment status** and **Age bracket** filters."
        )

    df_all_demo = ax2.filter_benchmark_demographics(
        df_all,
        employment_groups=selected_employment,
        age_groups=selected_ages,
    )
    df_2026_demo = ax2.filter_benchmark_demographics(
        df_2026,
        employment_groups=selected_employment,
        age_groups=selected_ages,
    )
    demo_scope_label = ax2.build_benchmark_scope_label(
        employment_groups=selected_employment,
        age_groups=selected_ages,
    )

    # ------------------------------------------------------------------
    # Local Axis 2 controls (synced with filters_version)
    # ------------------------------------------------------------------
    peer_choices = [c for c in ax2.MAJOR_EUROPEAN_AND_NA_HUBS if c != "France"]
    with st.container(border=True):
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.1, 1.2, 1.3])
        with c_ctrl1:
            metric = st.radio(
                "Adoption benchmark metric (Figure 1)",
                options=ax2.METRIC_OPTIONS,
                index=0,
                horizontal=True,
                key=f"ax2_metric_{filters_version}",
            )
        with c_ctrl2:
            peer_preset = st.selectbox(
                "Peer country scope (Figure 1)",
                options=ax2.PEER_PRESETS,
                index=0,
                key=f"ax2_preset_{filters_version}",
            )
        with c_ctrl3:
            focus_peers = st.multiselect(
                "Peer countries added to Figures 2 & 3",
                options=peer_choices,
                default=ax2.DEFAULT_FOCUS_PEERS,
                format_func=ax2.short_country_name,
                placeholder="Regions only (France, Europe, North America, Other)",
                key=f"ax2_peers_{filters_version}",
                help="Add specific countries alongside regional aggregates in the 2026 intensity and policy charts.",
            )

    kpis = ax2.compute_axis2_kpis(df_all_demo, df_2026_demo, metric=metric)
    n_fr_26 = kpis["n_fr_2026"]
    n_fr_25 = kpis["n_fr_2025"]
    pop_noun = "respondents answering AISelect" if metric == ax2.METRIC_ADOPTION else "AI users reporting frequency"

    # ------------------------------------------------------------------
    # Guardrail: France benchmark must meet MIN_RESPONDENTS (50) in 2026
    # ------------------------------------------------------------------
    if n_fr_26 == 0:
        st.warning(
            f"No French {pop_noun} match the active demographic filters (**{demo_scope_label}**). "
            "Widen Employment status or Age bracket filters in the sidebar."
        )
        return

    if n_fr_26 < logic.MIN_RESPONDENTS:
        st.warning(
            f"Insufficient 2026 French sample size for territorial benchmarking: only **{n_fr_26:,} French {pop_noun}** "
            f"(minimum reliability threshold: **{logic.MIN_RESPONDENTS}**). Active demographic slice: **{demo_scope_label}**. "
            "Charts are hidden to avoid misleading country comparisons."
        )
        return

    # ------------------------------------------------------------------
    # KPI Row
    # ------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        me_txt = f"±{kpis['fr_me_2026'] * 100:.1f} pp (95%)" if kpis["fr_me_2026"] is not None else ""
        fr_val = f"{kpis['fr_rate_2026']:.1%}" if kpis["fr_rate_2026"] is not None else "N/A"
        fr_delta = (
            f"{kpis['fr_delta_pp']:+.1f} pp vs 2025"
            if (kpis["fr_delta_pp"] is not None and n_fr_25 >= logic.MIN_GROUP_RESPONDENTS)
            else None
        )
        st.metric(
            label=f"France · 2026 (n = {n_fr_26:,})",
            value=fr_val,
            delta=fr_delta,
            help=(
                f"France 2026 {metric} across n = {n_fr_26:,} {pop_noun} (95% ME: {me_txt}), "
                f"vs {kpis['fr_rate_2025']:.1%} in 2025 (n = {n_fr_25:,})."
                if kpis["fr_rate_2025"] is not None
                else f"France 2026 {metric} (n = {n_fr_26:,})."
            ),
        )

    with k2:
        gap = kpis["fr_minus_eu_pp"]
        rank_txt = (
            f"Rank #{kpis['fr_eu_rank']} / {kpis['eu_peer_count']} European countries (n ≥ {logic.MIN_RESPONDENTS})"
            if kpis["fr_eu_rank"] is not None
            else "European peer rank unavailable"
        )
        st.metric(
            label="France − Europe (excl. FR) · 2026",
            value=f"{gap:+.1f} pp" if gap is not None else "N/A",
            help=(
                f"Europe (excl. France) 2026: {kpis['eu_rate_2026']:.1%} (n = {kpis['n_eu_2026']:,}). {rank_txt}."
                if kpis["eu_rate_2026"] is not None
                else rank_txt
            ),
        )

    with k3:
        if kpis["fr_heavy_2h"] is not None and kpis["fr_daily_n"] >= logic.MIN_GROUP_RESPONDENTS:
            h_val = f"{kpis['fr_heavy_2h']:.1%}"
            h_delta = (
                f"{kpis['heavy_gap_pp']:+.1f} pp vs Europe (excl. FR)"
                if (kpis["heavy_gap_pp"] is not None and kpis["eu_daily_n"] >= logic.MIN_GROUP_RESPONDENTS)
                else None
            )
            h_help = (
                f"Share of 2026 daily AI users in France spending 2+ hours/day with AI "
                f"(n = {kpis['fr_daily_n']:,}) vs Europe excl. FR ({kpis['eu_heavy_2h']:.1%}, n = {kpis['eu_daily_n']:,})."
                if kpis["eu_heavy_2h"] is not None
                else f"2026 daily AI users in France spending 2+ hours/day (n = {kpis['fr_daily_n']:,})."
            )
        else:
            h_val = "N/A"
            h_delta = None
            h_help = f"Requires at least {logic.MIN_GROUP_RESPONDENTS} French daily users answering AIDaily (n = {kpis['fr_daily_n']:,})."
        st.metric(
            label="Heavy Daily Use (2+ h/day) · France",
            value=h_val,
            delta=h_delta,
            help=h_help,
        )

    with k4:
        if kpis["fr_formal_policy"] is not None and kpis["fr_policy_n"] >= logic.MIN_GROUP_RESPONDENTS:
            p_val = f"{kpis['fr_formal_policy']:.1%}"
            p_delta = (
                f"{kpis['formal_gap_pp']:+.1f} pp vs Europe (excl. FR)"
                if (kpis["formal_gap_pp"] is not None and kpis["eu_policy_n"] >= logic.MIN_GROUP_RESPONDENTS)
                else None
            )
            p_help = (
                f"Share of 2026 French respondents (n = {kpis['fr_policy_n']:,}, excl. 'Not sure') whose organization "
                "provides approved tools & guidance, expects AI use, or evaluates it in performance "
                f"(Europe excl. FR: {kpis['eu_formal_policy']:.1%}, n = {kpis['eu_policy_n']:,})."
                if kpis["eu_formal_policy"] is not None
                else f"Formal/expected workplace AI policy in France (n = {kpis['fr_policy_n']:,})."
            )
        else:
            p_val = "N/A"
            p_delta = None
            p_help = f"Requires at least {logic.MIN_GROUP_RESPONDENTS} French AIUse responses (n = {kpis['fr_policy_n']:,})."
        st.metric(
            label="Formal / Expected Org Policy · France",
            value=p_val,
            delta=p_delta,
            help=p_help,
        )

    st.divider()

    # ------------------------------------------------------------------
    # Figure 1: France vs Peer Countries (2025 -> 2026 Dumbbell)
    # ------------------------------------------------------------------
    extra = selected_countries if geo_scope == "Custom country selection" else None
    ctry_df = ax2.country_benchmark_table(
        df_all_demo,
        peer_preset=peer_preset,
        metric=metric,
        extra_countries=extra,
    )
    reg_df = ax2.region_trend_summary(df_all_demo, metric=metric)

    if not ctry_df.empty:
        title_1 = ax2.build_country_claim_title(ctry_df, kpis, metric)
        subtitle_1 = (
            f"{metric} across {peer_preset.lower()} (2025 → 2026) · {demo_scope_label} · "
            f"France n₂₀₂₅ = {n_fr_25:,} | n₂₀₂₆ = {n_fr_26:,}"
        )
        source_1 = (
            f"Source: Stack Overflow Developer Survey 2025 & 2026, ODbL · Voluntary {pop_noun} · "
            f"France highlighted in burnt orange · Hollow markers when n < {logic.MIN_GROUP_RESPONDENTS}."
        )
        fig_ctry = _plot_country_benchmark(ctry_df, metric, kpis["eu_rate_2026"], title_1, subtitle_1, source_1)
        st.pyplot(fig_ctry, width="stretch")
        plt.close(fig_ctry)

        low_c = ctry_df[ctry_df["low_sample_2026"]]
        if not low_c.empty:
            flagged = ", ".join(f"{r['country']} (n={int(r['n_2026'])})" for _, r in low_c.iterrows())
            st.info(f"Low-sample countries in 2026 (< {logic.MIN_GROUP_RESPONDENTS} respondents): {flagged}.")

    st.divider()

    # ------------------------------------------------------------------
    # Figure 2: 2026 Daily Workday Intensity (AIDaily)
    # ------------------------------------------------------------------
    daily_df = ax2.daily_intensity_comparison(df_2026_demo, focus_countries=focus_peers)
    if not daily_df.empty:
        title_2 = ax2.build_daily_claim_title(daily_df)
        n_tot_daily = int(daily_df[~daily_df["entity"].str.startswith("Peer:")]["n_respondents"].sum())
        subtitle_2 = (
            f"2026 workday time using AI among daily users (`AIDaily`) · {demo_scope_label} · "
            f"France n = {kpis['fr_daily_n']:,} | All regions n = {n_tot_daily:,}"
        )
        source_2 = (
            "Source: Stack Overflow Developer Survey 2026 (`AIDaily`), ODbL · Asked only to daily AI users · "
            f"Voluntary respondents · Bars hatched & marked ⚠ when n < {logic.MIN_GROUP_RESPONDENTS}."
        )
        fig_daily = _plot_stacked_100(
            daily_df,
            band_order=ax2.AI_DAILY_LABEL_ORDER,
            color_map=DAILY_BAND_COLORS,
            summary_col="heavy_2h_share",
            summary_suffix="at 2+ h/day",
            title=title_2,
            subtitle=subtitle_2,
            source_text=source_2,
        )
        st.pyplot(fig_daily, width="stretch")
        plt.close(fig_daily)

    st.divider()

    # ------------------------------------------------------------------
    # Figure 3: 2026 Organizational AI Policy (AIUse)
    # ------------------------------------------------------------------
    pol_df = ax2.org_policy_comparison(df_2026_demo, focus_countries=focus_peers)
    if not pol_df.empty:
        title_3 = ax2.build_policy_claim_title(pol_df)
        n_tot_pol = int(pol_df[~pol_df["entity"].str.startswith("Peer:")]["n_respondents"].sum())
        subtitle_3 = (
            f"2026 workplace AI governance (`AIUse`, excl. 'Not sure') · {demo_scope_label} · "
            f"France n = {kpis['fr_policy_n']:,} | All regions n = {n_tot_pol:,}"
        )
        source_3 = (
            "Source: Stack Overflow Developer Survey 2026 (`AIUse`), ODbL · Voluntary respondents · "
            "Formal/expected combines Approved tools & guidance, Expected for some work, and Measured in performance."
        )
        fig_pol = _plot_stacked_100(
            pol_df,
            band_order=ax2.AI_USE_ORDER,
            color_map=POLICY_BAND_COLORS,
            summary_col="formal_policy_share",
            summary_suffix="formal/expected",
            title=title_3,
            subtitle=subtitle_3,
            source_text=source_3,
        )
        st.pyplot(fig_pol, width="stretch")
        plt.close(fig_pol)

    # ------------------------------------------------------------------
    # Strategic Takeaways for French Academic Leadership
    # ------------------------------------------------------------------
    with st.expander("Axis 2 Takeaways for a French Engineering School", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Territorial benchmark findings")
            st.markdown(
                "- **France trails continental European peers:** at **76.1%** (`n=648`) in 2026, French respondents sit "
                "**−8.3 pp** below Europe excl. France (**84.3%**, `n=7,673`) and trail neighboring hubs including "
                "Belgium (**91.6%**), Spain (**89.2%**), Switzerland (**87.5%**), Poland (**86.5%**), Netherlands (**84.0%**), "
                "and Germany (**83.4%**).\n"
                "- **Daily intensity is already high once adopted:** nearly half (**48.6%**, `n=346`) of French daily AI users "
                "work with AI **2+ hours/day** (including **27.7%** at **4+ hours/day**), close to Europe (**52.2%**) "
                "while North America reaches **58.2%**.\n"
                "- **Workplace policies are formalizing in France:** **44.4%** of French respondents (`n=500`) already work in "
                "organizations providing approved tools/guidance (**23.8%**), expecting AI use (**11.0%**), or evaluating it "
                "in performance (**9.6%**) — only **7.8%** report no AI use at work."
            )
        with col_b:
            st.markdown("#### Strategic implications & cautions")
            st.markdown(
                "- **Turn France's adoption lag into a school differentiator:** lower French baseline adoption is a "
                "**competitiveness risk** for graduates recruited by European or North American engineering teams, not a signal to wait.\n"
                "- **Prepare graduates for governed enterprise AI:** with nearly half of French employers providing approved tools "
                "or measuring AI usage, students must practice within **enterprise governance, privacy, and approved-tool workflows**.\n"
                "- **Sample & selection caveats:** country respondents are voluntary Stack Overflow users (not nationally weighted "
                "developer censuses), and differences in industry mix or employer size across countries may explain part of the gap."
            )

    # ------------------------------------------------------------------
    # Underlying Data Tables
    # ------------------------------------------------------------------
    with st.expander("Underlying Data Tables (Axis 2)"):
        t1, t2, t3, t4 = st.tabs(
            [
                "Country Benchmark (2025 vs 2026)",
                "Regional Summary",
                "2026 Daily Intensity (AIDaily)",
                "2026 Workplace Policy (AIUse)",
            ]
        )
        with t1:
            tbl_c = ctry_df.copy()
            for col in ("rate_2025", "rate_2026", "me_2026"):
                tbl_c[col] = tbl_c[col] * 100.0
            st.dataframe(
                tbl_c[["country", "region", "n_2025", "rate_2025", "n_2026", "rate_2026", "delta_pp", "me_2026"]].rename(
                    columns={
                        "country": "Country",
                        "region": "Region",
                        "n_2025": "n (2025)",
                        "rate_2025": "2025 (%)",
                        "n_2026": "n (2026)",
                        "rate_2026": "2026 (%)",
                        "delta_pp": "Δ 26−25 (pp)",
                        "me_2026": "±95% ME 2026 (pp)",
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
                    "±95% ME 2026 (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t2:
            tbl_r = reg_df.copy()
            for col in ("rate_2025", "rate_2026", "me_2026"):
                tbl_r[col] = tbl_r[col] * 100.0
            st.dataframe(
                tbl_r[["region", "n_2025", "rate_2025", "n_2026", "rate_2026", "delta_pp", "me_2026"]].rename(
                    columns={
                        "region": "Region",
                        "n_2025": "n (2025)",
                        "rate_2025": "2025 (%)",
                        "n_2026": "n (2026)",
                        "rate_2026": "2026 (%)",
                        "delta_pp": "Δ 26−25 (pp)",
                        "me_2026": "±95% ME 2026 (pp)",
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
                    "±95% ME 2026 (pp)": st.column_config.NumberColumn(format="±%.1f"),
                },
            )
        with t3:
            tbl_d = daily_df.copy()
            for col in [*ax2.AI_DAILY_LABEL_ORDER, "heavy_2h_share"]:
                tbl_d[col] = tbl_d[col] * 100.0
            st.dataframe(
                tbl_d[["entity", "n_respondents", *ax2.AI_DAILY_LABEL_ORDER, "heavy_2h_share"]].rename(
                    columns={"entity": "Region / Peer", "n_respondents": "n (2026)", "heavy_2h_share": "2+ h/day (%)"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    **{b: st.column_config.NumberColumn(format="%.1f%%") for b in [*ax2.AI_DAILY_LABEL_ORDER, "2+ h/day (%)"]},
                },
            )
        with t4:
            tbl_p = pol_df.copy()
            for col in [*ax2.AI_USE_ORDER, "formal_policy_share"]:
                tbl_p[col] = tbl_p[col] * 100.0
            st.dataframe(
                tbl_p[["entity", "n_respondents", *ax2.AI_USE_ORDER, "formal_policy_share"]].rename(
                    columns={"entity": "Region / Peer", "n_respondents": "n (2026)", "formal_policy_share": "Formal/Expected (%)"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "n (2026)": st.column_config.NumberColumn(format="%d"),
                    **{b: st.column_config.NumberColumn(format="%.1f%%") for b in [*ax2.AI_USE_ORDER, "Formal/Expected (%)"]},
                },
            )
