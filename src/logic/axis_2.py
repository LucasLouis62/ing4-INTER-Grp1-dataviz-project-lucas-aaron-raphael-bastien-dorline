"""Axis 2 analysis logic — France vs European Peers & Global Benchmark.

Strict separation rule: pure Python / NumPy / Pandas only — NEVER import Streamlit here.
All calculations consume the harmonized 2025–2026 DataFrame and enriched 2026 DataFrame
produced by `logic.load_surveys()` without mutating input DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import logic

METRIC_ADOPTION = "AI adoption rate (%)"
METRIC_DAILY = "Daily AI usage among users (%)"
METRIC_OPTIONS = [METRIC_ADOPTION, METRIC_DAILY]

PEER_PRESET_HUBS = "Major European hubs + US/Canada"
PEER_PRESET_EUROPE = "European peers (n ≥ 100 in 2026)"
PEER_PRESET_GLOBAL = "Top countries worldwide (n ≥ 100 in 2026)"
PEER_PRESETS = [
    PEER_PRESET_HUBS,
    PEER_PRESET_EUROPE,
    PEER_PRESET_GLOBAL,
]

MAJOR_EUROPEAN_AND_NA_HUBS = [
    "France",
    "Germany",
    "United Kingdom of Great Britain and Northern Ireland",
    "Netherlands",
    "Poland",
    "Italy",
    "Spain",
    "Sweden",
    "Switzerland",
    "Czech Republic",
    "Austria",
    "Belgium",
    "Denmark",
    "Portugal",
    "United States of America",
    "Canada",
]

DEFAULT_FOCUS_PEERS = [
    "Germany",
    "United Kingdom of Great Britain and Northern Ireland",
    "United States of America",
]

COUNTRY_SHORT_NAMES: dict[str, str] = {
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United States of America": "United States",
    "Russian Federation": "Russia",
    "Iran, Islamic Republic of...": "Iran",
    "Republic of Korea": "South Korea",
    "Viet Nam": "Vietnam",
    "Venezuela, Bolivarian Republic of...": "Venezuela",
}

REGION_ORDER = [
    "France",
    "Europe (excl. France)",
    "North America",
    "Other regions",
]

AI_DAILY_RAW_ORDER = [
    "<1 hour and not every day",
    "<1 hour every day",
    "1-2 hours/day",
    "2-4 hours/day",
    "4+ hours/day",
]

AI_DAILY_LABELS: dict[str, str] = {
    "<1 hour and not every day": "<1 h (not daily)",
    "<1 hour every day": "<1 h / day",
    "1-2 hours/day": "1–2 h / day",
    "2-4 hours/day": "2–4 h / day",
    "4+ hours/day": "4+ h / day",
}
AI_DAILY_LABEL_ORDER = [AI_DAILY_LABELS[k] for k in AI_DAILY_RAW_ORDER]
HEAVY_DAILY_LABELS = {"2–4 h / day", "4+ h / day"}

AI_USE_RAW_TO_SHORT: dict[str, str] = {
    "My organization measures or evaluates AI use as part of employee or team performance": "Measured in performance",
    "My organization expects some employees to use AI tools for certain types of work": "Expected for some work",
    "My organization provides approved AI tools and guidance for how to use them": "Approved tools & guidance",
    "Some teams actively encourage AI use, but practices vary across the organization": "Varies by team",
    "AI use is mostly optional and left up to individuals": "Optional / individual",
    "My organization does not currently use AI tools or agents for work": "No AI at work",
}

AI_USE_ORDER = [
    "Measured in performance",
    "Expected for some work",
    "Approved tools & guidance",
    "Varies by team",
    "Optional / individual",
    "No AI at work",
]

FORMAL_POLICY_CATEGORIES = {
    "Measured in performance",
    "Expected for some work",
    "Approved tools & guidance",
}
EXPECTED_OR_MEASURED_CATEGORIES = {
    "Measured in performance",
    "Expected for some work",
}


def short_country_name(country: str) -> str:
    """Return concise display label for long Stack Overflow country names."""
    return COUNTRY_SHORT_NAMES.get(country, country)


def filter_benchmark_demographics(
    df: pd.DataFrame,
    employment_groups: list[str] | None = None,
    age_groups: list[str] | None = None,
) -> pd.DataFrame:
    """Filter by global demographic dimensions while keeping all geographies for peer benchmarking."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)
    if employment_groups:
        mask &= df["employment_group"].isin(employment_groups)
    if age_groups:
        mask &= df["age_group"].isin(age_groups)
    return df.loc[mask].copy()


def build_benchmark_scope_label(
    employment_groups: list[str] | None = None,
    age_groups: list[str] | None = None,
) -> str:
    """Human-readable label describing the active demographic slice in Axis 2."""
    parts = ["All benchmark geographies"]
    if employment_groups:
        parts.append("statuses: " + ", ".join(employment_groups))
    else:
        parts.append("all statuses")
    if age_groups:
        parts.append("ages: " + ", ".join(age_groups))
    return " · ".join(parts)


def _metric_slice(df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return (valid_df, target_bool_series) for the selected adoption or daily usage metric."""
    if metric == METRIC_ADOPTION:
        valid = df[df["ai_answered"]].copy()
        return valid, valid["uses_ai"].eq(True)
    if metric == METRIC_DAILY:
        valid = df[df["ai_answered"] & df["uses_ai"].eq(True) & df["ai_frequency"].notna()].copy()
        return valid, valid["ai_frequency"].eq("Daily")
    raise ValueError(f"Unknown metric: {metric!r}")


def _rate_and_me(target: pd.Series) -> tuple[int, float | None, float | None]:
    n = int(len(target))
    if n == 0:
        return 0, None, None
    rate = float(target.mean())
    me = logic._proportion_margin_of_error(rate, n)
    return n, rate, me


def region_trend_summary(
    df_all_demo: pd.DataFrame,
    metric: str = METRIC_ADOPTION,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compute 2025 vs 2026 metric across France, Europe (excl. France), North America, and Other regions."""
    valid, target = _metric_slice(df_all_demo, metric)
    valid = valid.assign(_target=target)

    rows: list[dict] = []
    for reg in REGION_ORDER:
        sub = valid[valid["Region"] == reg]
        n25, r25, me25 = _rate_and_me(sub[sub["SurveyYear"] == 2025]["_target"])
        n26, r26, me26 = _rate_and_me(sub[sub["SurveyYear"] == 2026]["_target"])
        delta_pp = (r26 - r25) * 100.0 if (r25 is not None and r26 is not None) else np.nan
        rows.append(
            {
                "region": reg,
                "n_2025": n25,
                "rate_2025": np.nan if r25 is None else r25,
                "me_2025": np.nan if me25 is None else me25,
                "low_sample_2025": n25 < min_group_n,
                "n_2026": n26,
                "rate_2026": np.nan if r26 is None else r26,
                "me_2026": np.nan if me26 is None else me26,
                "low_sample_2026": n26 < min_group_n,
                "delta_pp": delta_pp,
            }
        )
    return pd.DataFrame(rows)


def country_benchmark_table(
    df_all_demo: pd.DataFrame,
    peer_preset: str = PEER_PRESET_HUBS,
    metric: str = METRIC_ADOPTION,
    extra_countries: list[str] | None = None,
    min_peer_n: int = 100,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Build 2025 vs 2026 country benchmark table with France explicitly flagged."""
    valid, target = _metric_slice(df_all_demo, metric)
    valid = valid.assign(_target=target)
    valid = valid[valid["Country"].notna()].copy()

    if valid.empty:
        return pd.DataFrame(
            columns=[
                "country_raw",
                "country",
                "region",
                "is_france",
                "is_europe",
                "n_2025",
                "rate_2025",
                "low_sample_2025",
                "n_2026",
                "rate_2026",
                "me_2026",
                "low_sample_2026",
                "delta_pp",
            ]
        )

    v25 = valid[valid["SurveyYear"] == 2025]
    v26 = valid[valid["SurveyYear"] == 2026]
    counts26 = v26["Country"].value_counts()

    if peer_preset == PEER_PRESET_HUBS:
        chosen = [c for c in MAJOR_EUROPEAN_AND_NA_HUBS if c in counts26.index]
    elif peer_preset == PEER_PRESET_EUROPE:
        eu_counts = counts26[counts26.index.isin(logic.EUROPEAN_COUNTRIES)]
        chosen = eu_counts[eu_counts >= min_peer_n].index.tolist()
        if len(chosen) < 4:
            chosen = eu_counts[eu_counts >= min_group_n].index.tolist()[:14]
    elif peer_preset == PEER_PRESET_GLOBAL:
        chosen = counts26[counts26 >= min_peer_n].index.tolist()[:20]
        if len(chosen) < 4:
            chosen = counts26[counts26 >= min_group_n].index.tolist()[:16]
    else:
        raise ValueError(f"Unknown peer_preset: {peer_preset!r}")

    if extra_countries:
        for c in extra_countries:
            if c in counts26.index and c not in chosen:
                chosen.append(c)

    if "France" in counts26.index and "France" not in chosen:
        chosen.append("France")

    rows: list[dict] = []
    for c_raw in chosen:
        sub25 = v25[v25["Country"] == c_raw]["_target"]
        sub26 = v26[v26["Country"] == c_raw]["_target"]
        n25, r25, _ = _rate_and_me(sub25)
        n26, r26, me26 = _rate_and_me(sub26)
        if n26 == 0:
            continue
        delta_pp = (r26 - r25) * 100.0 if (r25 is not None and r26 is not None) else np.nan
        if c_raw == "France":
            reg = "France"
        elif c_raw in logic.EUROPEAN_COUNTRIES:
            reg = "Europe (excl. France)"
        elif c_raw in logic.NORTH_AMERICA_COUNTRIES:
            reg = "North America"
        else:
            reg = "Other regions"

        rows.append(
            {
                "country_raw": c_raw,
                "country": short_country_name(c_raw),
                "region": reg,
                "is_france": c_raw == "France",
                "is_europe": c_raw in logic.EUROPEAN_COUNTRIES,
                "n_2025": n25,
                "rate_2025": np.nan if r25 is None else r25,
                "low_sample_2025": n25 < min_group_n,
                "n_2026": n26,
                "rate_2026": np.nan if r26 is None else r26,
                "me_2026": np.nan if me26 is None else me26,
                "low_sample_2026": n26 < min_group_n,
                "delta_pp": delta_pp,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by=["rate_2026", "n_2026"], ascending=[False, False]).reset_index(drop=True)
    return out


def _comparison_entities(
    df_2026_demo: pd.DataFrame,
    focus_countries: list[str] | None = None,
) -> list[tuple[str, pd.DataFrame, bool]]:
    """Build ordered list of (display_label, slice_df, is_france) for 2026 regional/peer comparisons."""
    entities: list[tuple[str, pd.DataFrame, bool]] = [
        ("France", df_2026_demo[df_2026_demo["Country"] == "France"], True),
        ("Europe (excl. France)", df_2026_demo[df_2026_demo["Region"] == "Europe (excl. France)"], False),
        ("North America", df_2026_demo[df_2026_demo["Region"] == "North America"], False),
        ("Other regions", df_2026_demo[df_2026_demo["Region"] == "Other regions"], False),
    ]
    if focus_countries:
        for c_raw in focus_countries:
            if c_raw == "France":
                continue
            sub = df_2026_demo[df_2026_demo["Country"] == c_raw]
            if not sub.empty:
                entities.append((f"Peer: {short_country_name(c_raw)}", sub, False))
    return entities


def daily_intensity_comparison(
    df_2026_demo: pd.DataFrame,
    focus_countries: list[str] | None = None,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compute 2026 `AIDaily` workday intensity distributions for France, regions, and selected peer countries."""
    expected_cols = [
        "entity",
        "is_france",
        "n_respondents",
        "low_sample",
        *AI_DAILY_LABEL_ORDER,
        "heavy_2h_share",
        "heavy_4h_share",
    ]
    rows: list[dict] = []
    for label, sub_df, is_fr in _comparison_entities(df_2026_demo, focus_countries):
        valid = sub_df["AIDaily"].map(AI_DAILY_LABELS).dropna()
        n = int(len(valid))
        if n == 0:
            continue
        counts = valid.value_counts()
        row: dict = {
            "entity": label,
            "is_france": is_fr,
            "n_respondents": n,
            "low_sample": n < min_group_n,
        }
        heavy_cnt = 0
        for band in AI_DAILY_LABEL_ORDER:
            c = int(counts.get(band, 0))
            row[band] = c / n
            if band in HEAVY_DAILY_LABELS:
                heavy_cnt += c
        row["heavy_2h_share"] = heavy_cnt / n
        row["heavy_4h_share"] = int(counts.get("4+ h / day", 0)) / n
        rows.append(row)
    return pd.DataFrame(rows, columns=expected_cols)


def org_policy_comparison(
    df_2026_demo: pd.DataFrame,
    focus_countries: list[str] | None = None,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compute 2026 `AIUse` organizational policy distributions (excluding 'Not sure')."""
    expected_cols = [
        "entity",
        "is_france",
        "n_respondents",
        "n_not_sure_excluded",
        "low_sample",
        *AI_USE_ORDER,
        "formal_policy_share",
        "expected_or_measured_share",
    ]
    rows: list[dict] = []
    for label, sub_df, is_fr in _comparison_entities(df_2026_demo, focus_countries):
        raw_non_null = sub_df["AIUse"].dropna()
        n_not_sure = int((raw_non_null == "Not sure").sum())
        mapped = raw_non_null.map(AI_USE_RAW_TO_SHORT).dropna()
        n = int(len(mapped))
        if n == 0:
            continue
        counts = mapped.value_counts()
        row: dict = {
            "entity": label,
            "is_france": is_fr,
            "n_respondents": n,
            "n_not_sure_excluded": n_not_sure,
            "low_sample": n < min_group_n,
        }
        formal_cnt = 0
        exp_meas_cnt = 0
        for cat in AI_USE_ORDER:
            c = int(counts.get(cat, 0))
            row[cat] = c / n
            if cat in FORMAL_POLICY_CATEGORIES:
                formal_cnt += c
            if cat in EXPECTED_OR_MEASURED_CATEGORIES:
                exp_meas_cnt += c
        row["formal_policy_share"] = formal_cnt / n
        row["expected_or_measured_share"] = exp_meas_cnt / n
        rows.append(row)
    return pd.DataFrame(rows, columns=expected_cols)


def compute_axis2_kpis(
    df_all_demo: pd.DataFrame,
    df_2026_demo: pd.DataFrame,
    metric: str = METRIC_ADOPTION,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> dict:
    """Compute headline KPIs comparing France against Europe (excl. France) and peer countries."""
    reg_df = region_trend_summary(df_all_demo, metric=metric, min_group_n=min_group_n)
    fr_row = reg_df[reg_df["region"] == "France"].iloc[0]
    eu_row = reg_df[reg_df["region"] == "Europe (excl. France)"].iloc[0]

    n_fr_26 = int(fr_row["n_2026"])
    n_fr_25 = int(fr_row["n_2025"])
    r_fr_26 = None if pd.isna(fr_row["rate_2026"]) else float(fr_row["rate_2026"])
    r_fr_25 = None if pd.isna(fr_row["rate_2025"]) else float(fr_row["rate_2025"])
    me_fr_26 = None if pd.isna(fr_row["me_2026"]) else float(fr_row["me_2026"])
    fr_delta_pp = None if pd.isna(fr_row["delta_pp"]) else float(fr_row["delta_pp"])

    n_eu_26 = int(eu_row["n_2026"])
    r_eu_26 = None if pd.isna(eu_row["rate_2026"]) else float(eu_row["rate_2026"])
    fr_minus_eu_pp = (
        (r_fr_26 - r_eu_26) * 100.0
        if (r_fr_26 is not None and r_eu_26 is not None)
        else None
    )

    # France rank among reliable European countries (n >= 50 in 2026)
    eu_peers = country_benchmark_table(
        df_all_demo,
        peer_preset=PEER_PRESET_EUROPE,
        metric=metric,
        min_peer_n=logic.MIN_RESPONDENTS,
        min_group_n=min_group_n,
    )
    rel_eu = eu_peers[eu_peers["n_2026"] >= logic.MIN_RESPONDENTS].reset_index(drop=True)
    fr_eu_rank: int | None = None
    eu_peer_count = int(len(rel_eu))
    if not rel_eu.empty and (rel_eu["is_france"]).any():
        fr_eu_rank = int(rel_eu.index[rel_eu["is_france"]][0]) + 1

    # 2026 AIDaily (2+ hours/day)
    daily_df = daily_intensity_comparison(df_2026_demo, focus_countries=None, min_group_n=min_group_n)
    fr_daily = daily_df[daily_df["entity"] == "France"]
    eu_daily = daily_df[daily_df["entity"] == "Europe (excl. France)"]
    fr_heavy_2h = float(fr_daily["heavy_2h_share"].iloc[0]) if not fr_daily.empty else None
    fr_daily_n = int(fr_daily["n_respondents"].iloc[0]) if not fr_daily.empty else 0
    eu_heavy_2h = float(eu_daily["heavy_2h_share"].iloc[0]) if not eu_daily.empty else None
    eu_daily_n = int(eu_daily["n_respondents"].iloc[0]) if not eu_daily.empty else 0
    heavy_gap_pp = (
        (fr_heavy_2h - eu_heavy_2h) * 100.0
        if (fr_heavy_2h is not None and eu_heavy_2h is not None)
        else None
    )

    # 2026 AIUse (formal guidance / expected / measured)
    pol_df = org_policy_comparison(df_2026_demo, focus_countries=None, min_group_n=min_group_n)
    fr_pol = pol_df[pol_df["entity"] == "France"]
    eu_pol = pol_df[pol_df["entity"] == "Europe (excl. France)"]
    fr_formal = float(fr_pol["formal_policy_share"].iloc[0]) if not fr_pol.empty else None
    fr_pol_n = int(fr_pol["n_respondents"].iloc[0]) if not fr_pol.empty else 0
    eu_formal = float(eu_pol["formal_policy_share"].iloc[0]) if not eu_pol.empty else None
    eu_pol_n = int(eu_pol["n_respondents"].iloc[0]) if not eu_pol.empty else 0
    formal_gap_pp = (
        (fr_formal - eu_formal) * 100.0
        if (fr_formal is not None and eu_formal is not None)
        else None
    )

    return {
        "n_fr_2025": n_fr_25,
        "n_fr_2026": n_fr_26,
        "fr_rate_2025": r_fr_25,
        "fr_rate_2026": r_fr_26,
        "fr_me_2026": me_fr_26,
        "fr_delta_pp": fr_delta_pp,
        "n_eu_2026": n_eu_26,
        "eu_rate_2026": r_eu_26,
        "fr_minus_eu_pp": fr_minus_eu_pp,
        "fr_eu_rank": fr_eu_rank,
        "eu_peer_count": eu_peer_count,
        "fr_heavy_2h": fr_heavy_2h,
        "fr_daily_n": fr_daily_n,
        "eu_heavy_2h": eu_heavy_2h,
        "eu_daily_n": eu_daily_n,
        "heavy_gap_pp": heavy_gap_pp,
        "fr_formal_policy": fr_formal,
        "fr_policy_n": fr_pol_n,
        "eu_formal_policy": eu_formal,
        "eu_policy_n": eu_pol_n,
        "formal_gap_pp": formal_gap_pp,
    }


def _metric_noun(metric: str) -> str:
    return "AI adoption" if metric == METRIC_ADOPTION else "daily AI usage"


def build_country_claim_title(
    ctry_df: pd.DataFrame,
    kpis: dict,
    metric: str,
) -> str:
    """Generate a truthful, filter-aware claim title for the territorial peer dumbbell chart."""
    noun = _metric_noun(metric)
    fr_r = kpis.get("fr_rate_2026")
    eu_r = kpis.get("eu_rate_2026")
    gap = kpis.get("fr_minus_eu_pp")
    if fr_r is not None and eu_r is not None and gap is not None:
        if gap <= -2.5:
            return (
                f"France ({fr_r:.1%}) trails Europe excl. France ({eu_r:.1%}) by {abs(gap):.1f} pp "
                f"on 2026 {noun}"
            )
        if gap >= 2.5:
            return (
                f"France ({fr_r:.1%}) outpaces Europe excl. France ({eu_r:.1%}) by {gap:.1f} pp "
                f"on 2026 {noun}"
            )
        return (
            f"France ({fr_r:.1%}) tracks close to Europe excl. France ({eu_r:.1%}) "
            f"on 2026 {noun}"
        )
    return f"France vs international peers on {noun} (2025 vs 2026)"


def build_daily_claim_title(daily_df: pd.DataFrame) -> str:
    """Generate a truthful claim title for the 2026 AIDaily intensity chart."""
    fr = daily_df[daily_df["entity"] == "France"]
    eu = daily_df[daily_df["entity"] == "Europe (excl. France)"]
    na = daily_df[daily_df["entity"] == "North America"]
    if not fr.empty and not fr["low_sample"].iloc[0]:
        fr_2h = float(fr["heavy_2h_share"].iloc[0]) * 100.0
        if not eu.empty and not eu["low_sample"].iloc[0] and not na.empty and not na["low_sample"].iloc[0]:
            eu_2h = float(eu["heavy_2h_share"].iloc[0]) * 100.0
            na_2h = float(na["heavy_2h_share"].iloc[0]) * 100.0
            return (
                f"Among daily users in France, {fr_2h:.0f}% rely on AI 2+ hours/day "
                f"(vs {eu_2h:.0f}% in Europe and {na_2h:.0f}% in North America)"
            )
        return f"Among daily AI users in France, {fr_2h:.0f}% use AI 2+ hours/day in 2026"
    return "Workday time spent with AI tools among 2026 daily users (AIDaily)"


def build_policy_claim_title(policy_df: pd.DataFrame) -> str:
    """Generate a truthful claim title for the 2026 AIUse workplace policy chart."""
    fr = policy_df[policy_df["entity"] == "France"]
    eu = policy_df[policy_df["entity"] == "Europe (excl. France)"]
    if not fr.empty and not fr["low_sample"].iloc[0]:
        fr_form = float(fr["formal_policy_share"].iloc[0]) * 100.0
        fr_exp = float(fr["expected_or_measured_share"].iloc[0]) * 100.0
        if not eu.empty and not eu["low_sample"].iloc[0]:
            eu_form = float(eu["formal_policy_share"].iloc[0]) * 100.0
            return (
                f"In France, {fr_form:.0f}% work under formal or expected AI policies "
                f"({fr_exp:.0f}% expected/measured; Europe excl. FR: {eu_form:.0f}%)"
            )
        return f"In France, {fr_form:.0f}% report formal AI guidance, expectations, or evaluation at work"
    return "Organizational AI governance & expectations in 2026 (AIUse)"
