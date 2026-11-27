"""Axis 1 analysis logic — AI adoption by profile, age, degree, experience, and developer role.

Strict separation rule: pure Python / NumPy / Pandas only — NEVER import Streamlit here.
All calculations consume the harmonized 2025–2026 DataFrame produced by `logic.load_surveys()`
without mutating input DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import logic

METRIC_ADOPTION = "AI adoption rate (%)"
METRIC_DAILY = "Daily AI usage among users (%)"
METRIC_OPTIONS = [METRIC_ADOPTION, METRIC_DAILY]

EXP_BAND_ORDER = [
    "0–2 yrs",
    "3–5 yrs",
    "6–10 yrs",
    "11–20 yrs",
    "21+ yrs",
]

PROFILE_DIMENSIONS: dict[str, str] = {
    "Age bracket": "age_group",
    "Coding experience (YearsCode)": "exp_band",
    "Employment status": "employment_group",
}

ROLE_GRANULARITIES = [
    "Individual roles",
    "Curriculum tracks (Role families)",
]

# Harmonize 2025 `DevType` and 2026 `Role` labels into concise, consistent English role names.
ROLE_CLEAN_MAP: dict[str, str] = {
    "Developer, full-stack": "Full-stack developer",
    "Developer, back-end": "Back-end developer",
    "Developer, front-end": "Front-end developer",
    "Developer, mobile": "Mobile developer",
    "Developer, desktop or enterprise applications": "Desktop / Enterprise dev",
    "Developer, embedded applications or devices": "Embedded developer",
    "Developer, game or graphics": "Game / Graphics developer",
    "Developer, QA or test": "QA / Test developer",
    "Developer, AI apps or physical AI": "AI apps / Physical AI dev",
    "Software engineer": "Software engineer (general)",
    "Architect, software or solutions": "Software / Solutions architect",
    "AI/ML engineer": "AI / ML engineer",
    "Data engineer": "Data engineer",
    "Data scientist": "Data scientist",
    "Data or business analyst": "Data / Business analyst",
    "Applied scientist": "Applied scientist",
    "DevOps engineer or professional": "DevOps engineer",
    "Cloud infrastructure engineer": "Cloud infrastructure eng.",
    "Site reliability engineer": "Site reliability engineer",
    "Platform engineer": "Platform engineer",
    "Cybersecurity or InfoSec professional": "Cybersecurity / InfoSec",
    "System administrator": "System administrator",
    "Database administrator or engineer": "Database administrator",
    "Hardware engineer": "Hardware engineer",
    "Engineering manager": "Engineering manager",
    "Senior executive (C-suite, VP, etc.)": "Senior executive (VP / C-suite)",
    "Founder, technology or otherwise": "Founder / Entrepreneur",
    "Founder or entrepreneur": "Founder / Entrepreneur",
    "Product manager": "Product manager",
    "Project manager": "Project manager",
    "Solutions engineer, implementation engineer, or forward-deployed engineer": "Solutions / Forward-deployed eng.",
    "Student": "Student",
    "Academic researcher": "Academic researcher",
    "Educator or instructor": "Educator / Instructor",
    "Retired": "Retired",
    "Support engineer or analyst": "Support engineer",
    "UX, Research Ops or UI design professional": "UX / UI designer",
    "UX, research, or UI design professional": "UX / UI designer",
    "Developer advocate or developer relations professional": "Developer relations",
    "Financial analyst or engineer": "Financial analyst / eng.",
    "Technical writer or documentation professional": "Technical writer",
    "Marketing/Sales professional": "Marketing / Sales",
    "Other (please specify):": "Other",
    "Other": "Other",
}

ROLE_FAMILY_ORDER = [
    "Software & Web Engineering",
    "AI, ML & Data",
    "Architecture, Cloud & Security",
    "Embedded & Hardware",
    "Leadership & Product",
    "Academia & Students",
    "Other / Retired",
]

ROLE_FAMILY_MAP: dict[str, str] = {
    "Full-stack developer": "Software & Web Engineering",
    "Back-end developer": "Software & Web Engineering",
    "Front-end developer": "Software & Web Engineering",
    "Mobile developer": "Software & Web Engineering",
    "Desktop / Enterprise dev": "Software & Web Engineering",
    "Game / Graphics developer": "Software & Web Engineering",
    "Software engineer (general)": "Software & Web Engineering",
    "QA / Test developer": "Software & Web Engineering",
    "AI / ML engineer": "AI, ML & Data",
    "AI apps / Physical AI dev": "AI, ML & Data",
    "Data engineer": "AI, ML & Data",
    "Data scientist": "AI, ML & Data",
    "Data / Business analyst": "AI, ML & Data",
    "Applied scientist": "AI, ML & Data",
    "Software / Solutions architect": "Architecture, Cloud & Security",
    "DevOps engineer": "Architecture, Cloud & Security",
    "Cloud infrastructure eng.": "Architecture, Cloud & Security",
    "Site reliability engineer": "Architecture, Cloud & Security",
    "Platform engineer": "Architecture, Cloud & Security",
    "Cybersecurity / InfoSec": "Architecture, Cloud & Security",
    "System administrator": "Architecture, Cloud & Security",
    "Database administrator": "Architecture, Cloud & Security",
    "Embedded developer": "Embedded & Hardware",
    "Hardware engineer": "Embedded & Hardware",
    "Engineering manager": "Leadership & Product",
    "Senior executive (VP / C-suite)": "Leadership & Product",
    "Founder / Entrepreneur": "Leadership & Product",
    "Product manager": "Leadership & Product",
    "Project manager": "Leadership & Product",
    "Solutions / Forward-deployed eng.": "Leadership & Product",
    "Student": "Academia & Students",
    "Academic researcher": "Academia & Students",
    "Educator / Instructor": "Academia & Students",
    "Retired": "Other / Retired",
    "Support engineer": "Other / Retired",
    "UX / UI designer": "Other / Retired",
    "Developer relations": "Other / Retired",
    "Financial analyst / eng.": "Other / Retired",
    "Technical writer": "Other / Retired",
    "Marketing / Sales": "Other / Retired",
    "Other": "Other / Retired",
}

ROLE_HARMONIZATION_NOTES = pd.DataFrame(
    [
        {
            "2025 (DevType)": "Founder, technology or otherwise",
            "2026 (Role)": "Founder or entrepreneur",
            "Harmonized Role": "Founder / Entrepreneur",
            "Notes": "Direct semantic match across survey editions.",
        },
        {
            "2025 (DevType)": "UX, Research Ops or UI design professional",
            "2026 (Role)": "UX, research, or UI design professional",
            "Harmonized Role": "UX / UI designer",
            "Notes": "Minor phrasing update between 2025 and 2026.",
        },
        {
            "2025 (DevType)": "Other (please specify):",
            "2026 (Role)": "Other",
            "Harmonized Role": "Other",
            "Notes": "Generic fallback category harmonized across years.",
        },
        {
            "2025 (DevType)": "(Not listed separately)",
            "2026 (Role)": "Software engineer; Educator or instructor; Hardware engineer; SRE; Platform engineer; Solutions engineer",
            "Harmonized Role": "Kept as 2026-only roles",
            "Notes": "2026 introduced finer role labels; 2025 comparison dots are omitted where no 2025 baseline exists.",
        },
        {
            "2025 (DevType)": "YearsCode (text incl. 'Less than 1 year')",
            "2026 (Role)": "YearsCode (numeric)",
            "Harmonized Role": "5 ordered experience bands",
            "Notes": "0–2 yrs, 3–5 yrs, 6–10 yrs, 11–20 yrs, 21+ yrs (total years coding, incl. education).",
        },
    ]
)


def enrich_axis1_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add Axis 1 profile features (`exp_band`, `role_label`, `role_family`) without mutating input."""
    out = df.copy()
    if out.empty:
        out["exp_band"] = pd.Categorical([], categories=EXP_BAND_ORDER, ordered=True)
        out["role_label"] = pd.Series(dtype="string")
        out["role_family"] = pd.Categorical([], categories=ROLE_FAMILY_ORDER, ordered=True)
        return out

    exp_bins = [-1.0, 2.0, 5.0, 10.0, 20.0, 1000.0]
    out["exp_band"] = pd.cut(
        out["years_code"],
        bins=exp_bins,
        labels=EXP_BAND_ORDER,
        ordered=True,
    )

    role_str = out["role_raw"].astype("string").str.strip()
    mapped_role = role_str.map(ROLE_CLEAN_MAP).fillna(role_str)
    out["role_label"] = mapped_role.astype("string")

    mapped_family = mapped_role.map(ROLE_FAMILY_MAP).fillna("Other / Retired")
    mapped_family = mapped_family.where(mapped_role.notna(), other=pd.NA)
    out["role_family"] = pd.Categorical(
        mapped_family,
        categories=ROLE_FAMILY_ORDER,
        ordered=True,
    )
    return out


def filter_axis1_respondents(
    df: pd.DataFrame,
    education_groups: list[str] | None = None,
    role_families: list[str] | None = None,
    exp_bands: list[str] | None = None,
) -> pd.DataFrame:
    """Apply Axis 1 local filters without mutating the source DataFrame."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)
    if education_groups:
        mask &= df["education_group"].isin(education_groups)
    if role_families:
        mask &= df["role_family"].isin(role_families)
    if exp_bands:
        mask &= df["exp_band"].isin(exp_bands)

    return df.loc[mask].copy()


def build_axis1_scope_label(
    base_scope_label: str,
    education_groups: list[str] | None = None,
    role_families: list[str] | None = None,
    exp_bands: list[str] | None = None,
) -> str:
    """Append Axis 1 local filters to the global scope label."""
    parts = [base_scope_label]
    if education_groups:
        parts.append("degrees: " + ", ".join(education_groups[:2]) + (f" (+{len(education_groups) - 2})" if len(education_groups) > 2 else ""))
    if role_families:
        parts.append("tracks: " + ", ".join(role_families[:2]) + (f" (+{len(role_families) - 2})" if len(role_families) > 2 else ""))
    if exp_bands:
        parts.append("experience: " + ", ".join(exp_bands))
    return " · ".join(parts)


def _metric_base_and_indicator(df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return the valid respondent slice and boolean target Series for the requested metric."""
    if metric == METRIC_ADOPTION:
        valid = df[df["ai_answered"]].copy()
        indicator = valid["uses_ai"].eq(True)
        return valid, indicator
    if metric == METRIC_DAILY:
        valid = df[df["ai_answered"] & df["uses_ai"].eq(True) & df["ai_frequency"].notna()].copy()
        indicator = valid["ai_frequency"].eq("Daily")
        return valid, indicator
    raise ValueError(f"Unknown metric: {metric!r}")


def _calc_rate_and_me(indicator: pd.Series) -> tuple[int, float | None, float | None]:
    """Return (n, rate, 95%_margin_of_error) for a boolean Series."""
    n = int(len(indicator))
    if n == 0:
        return 0, None, None
    rate = float(indicator.mean())
    me = logic._proportion_margin_of_error(rate, n)
    return n, rate, me


def metric_by_dimension(
    df: pd.DataFrame,
    dimension_col: str,
    metric: str = METRIC_ADOPTION,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
    drop_prefer_not: bool = False,
) -> pd.DataFrame:
    """Compute 2025 vs 2026 rate, counts, 95% ME, delta (pp), and low-sample flags by category."""
    valid, indicator = _metric_base_and_indicator(df, metric)
    valid = valid.assign(_target=indicator)

    if isinstance(df[dimension_col].dtype, pd.CategoricalDtype):
        categories = list(df[dimension_col].cat.categories)
    else:
        categories = sorted(valid[dimension_col].dropna().unique().tolist())

    if drop_prefer_not:
        categories = [c for c in categories if c != "Prefer not to say"]

    rows: list[dict] = []
    for cat in categories:
        cat_df = valid[valid[dimension_col] == cat]
        sub25 = cat_df[cat_df["SurveyYear"] == 2025]["_target"]
        sub26 = cat_df[cat_df["SurveyYear"] == 2026]["_target"]

        n25, r25, me25 = _calc_rate_and_me(sub25)
        n26, r26, me26 = _calc_rate_and_me(sub26)
        delta_pp = (r26 - r25) * 100.0 if (r25 is not None and r26 is not None) else np.nan

        rows.append(
            {
                "category": cat,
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

    out = pd.DataFrame(rows)
    if not out.empty:
        # Keep only categories with at least 1 respondent in 2025 or 2026
        out = out[(out["n_2025"] > 0) | (out["n_2026"] > 0)].reset_index(drop=True)
    return out


def role_ranking_comparison(
    df: pd.DataFrame,
    metric: str = METRIC_ADOPTION,
    granularity: str = "Individual roles",
    top_n: int = 15,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
    exclude_other_retired: bool = True,
) -> pd.DataFrame:
    """Rank developer roles or curriculum role families by 2026 metric, with 2025 baseline."""
    valid, indicator = _metric_base_and_indicator(df, metric)
    valid = valid.assign(_target=indicator)

    col = "role_label" if granularity == "Individual roles" else "role_family"
    valid = valid[valid[col].notna()].copy()

    if exclude_other_retired:
        if col == "role_label":
            valid = valid[~valid[col].isin({"Other", "Retired"})]
        else:
            valid = valid[valid[col] != "Other / Retired"]

    if valid.empty:
        return pd.DataFrame(
            columns=[
                "role",
                "n_2025",
                "rate_2025",
                "me_2025",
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

    counts26 = v26[col].value_counts()
    if granularity == "Individual roles":
        # Prefer roles with reliable 2026 sample size when available; otherwise top_n by 2026 volume
        reliable_roles = counts26[counts26 >= min_group_n].index.tolist()
        if len(reliable_roles) >= 3:
            chosen_roles = reliable_roles[:top_n]
        else:
            chosen_roles = counts26[counts26 > 0].index.tolist()[:top_n]
    else:
        chosen_roles = [r for r in ROLE_FAMILY_ORDER if r in counts26.index and counts26[r] > 0]

    rows: list[dict] = []
    for role in chosen_roles:
        sub25 = v25[v25[col] == role]["_target"]
        sub26 = v26[v26[col] == role]["_target"]
        n25, r25, me25 = _calc_rate_and_me(sub25)
        n26, r26, me26 = _calc_rate_and_me(sub26)
        delta_pp = (r26 - r25) * 100.0 if (r25 is not None and r26 is not None) else np.nan
        rows.append(
            {
                "role": str(role),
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

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by=["rate_2026", "n_2026"], ascending=[False, False]).reset_index(drop=True)
    return out


def compute_axis1_kpis(
    df: pd.DataFrame,
    metric: str = METRIC_ADOPTION,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> dict:
    """Compute headline KPIs for Axis 1 (sample, Master's rate, seniority gap, role spread)."""
    valid, indicator = _metric_base_and_indicator(df, metric)
    valid = valid.assign(_target=indicator)

    v25 = valid[valid["SurveyYear"] == 2025]
    v26 = valid[valid["SurveyYear"] == 2026]

    n25, r25, me25 = _calc_rate_and_me(v25["_target"])
    n26, r26, me26 = _calc_rate_and_me(v26["_target"])
    overall_delta_pp = (r26 - r25) * 100.0 if (r25 is not None and r26 is not None) else None

    # Master's / Engineering degree (direct benchmark for French engineering schools)
    m25 = v25[v25["education_group"] == "Master's / Engineering degree"]["_target"]
    m26 = v26[v26["education_group"] == "Master's / Engineering degree"]["_target"]
    n_m25, r_m25, _ = _calc_rate_and_me(m25)
    n_m26, r_m26, _ = _calc_rate_and_me(m26)
    masters_delta_pp = (r_m26 - r_m25) * 100.0 if (r_m25 is not None and r_m26 is not None) else None

    # Senior (11+ yrs coding) vs Junior (0-5 yrs coding) — captures the 2025 -> 2026 inversion
    senior_bands = {"11–20 yrs", "21+ yrs"}
    junior_bands = {"0–2 yrs", "3–5 yrs"}

    n_sen26, r_sen26, _ = _calc_rate_and_me(v26[v26["exp_band"].isin(senior_bands)]["_target"])
    n_jun26, r_jun26, _ = _calc_rate_and_me(v26[v26["exp_band"].isin(junior_bands)]["_target"])
    n_sen25, r_sen25, _ = _calc_rate_and_me(v25[v25["exp_band"].isin(senior_bands)]["_target"])
    n_jun25, r_jun25, _ = _calc_rate_and_me(v25[v25["exp_band"].isin(junior_bands)]["_target"])

    sen_minus_jun_26 = (
        (r_sen26 - r_jun26) * 100.0
        if (r_sen26 is not None and r_jun26 is not None and n_sen26 >= min_group_n and n_jun26 >= min_group_n)
        else None
    )
    sen_minus_jun_25 = (
        (r_sen25 - r_jun25) * 100.0
        if (r_sen25 is not None and r_jun25 is not None and n_sen25 >= min_group_n and n_jun25 >= min_group_n)
        else None
    )

    # Role spread across reliable individual roles (excluding Other / Retired)
    role_df = role_ranking_comparison(
        df,
        metric=metric,
        granularity="Individual roles",
        top_n=30,
        min_group_n=min_group_n,
        exclude_other_retired=True,
    )
    reliable_roles = role_df[~role_df["low_sample_2026"]] if not role_df.empty else pd.DataFrame()
    if len(reliable_roles) >= 2:
        top_row = reliable_roles.iloc[0]
        bot_row = reliable_roles.iloc[-1]
        top_role_name = str(top_row["role"])
        top_role_rate = float(top_row["rate_2026"])
        top_role_n = int(top_row["n_2026"])
        bot_role_name = str(bot_row["role"])
        bot_role_rate = float(bot_row["rate_2026"])
        bot_role_n = int(bot_row["n_2026"])
        role_spread_pp = (top_role_rate - bot_role_rate) * 100.0
    else:
        top_role_name = None
        top_role_rate = None
        top_role_n = 0
        bot_role_name = None
        bot_role_rate = None
        bot_role_n = 0
        role_spread_pp = None

    return {
        "n_valid_2025": n25,
        "n_valid_2026": n26,
        "overall_rate_2025": r25,
        "overall_rate_2026": r26,
        "overall_me_2026": me26,
        "overall_delta_pp": overall_delta_pp,
        "masters_rate_2026": r_m26,
        "masters_n_2026": n_m26,
        "masters_n_2025": n_m25,
        "masters_delta_pp": masters_delta_pp,
        "senior_rate_2026": r_sen26,
        "senior_n_2026": n_sen26,
        "junior_rate_2026": r_jun26,
        "junior_n_2026": n_jun26,
        "senior_minus_junior_2026_pp": sen_minus_jun_26,
        "senior_minus_junior_2025_pp": sen_minus_jun_25,
        "top_role_name": top_role_name,
        "top_role_rate": top_role_rate,
        "top_role_n": top_role_n,
        "bot_role_name": bot_role_name,
        "bot_role_rate": bot_role_rate,
        "bot_role_n": bot_role_n,
        "role_spread_pp": role_spread_pp,
    }


def _short_metric_noun(metric: str) -> str:
    return "AI adoption" if metric == METRIC_ADOPTION else "daily AI usage"


def build_profile_claim_title(
    dim_df: pd.DataFrame,
    dimension_label: str,
    metric: str,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful, filter-aware claim title for the profile breakdown chart."""
    noun = _short_metric_noun(metric)
    rel = dim_df[(dim_df["n_2026"] >= min_group_n) & dim_df["rate_2026"].notna()]
    if rel.empty:
        return f"{noun.capitalize()} by {dimension_label.lower()} (2025 vs 2026)"

    top_row = rel.loc[rel["rate_2026"].idxmax()]
    bot_row = rel.loc[rel["rate_2026"].idxmin()]

    # Check biggest 2025 -> 2026 surge among reliable categories in both years
    both = rel[(rel["n_2025"] >= min_group_n) & rel["delta_pp"].notna()]
    if not both.empty:
        surge_row = both.loc[both["delta_pp"].idxmax()]
        if surge_row["delta_pp"] >= 5.0 and len(rel) >= 2:
            return (
                f"In 2026, {noun} peaks at {top_row['rate_2026']:.1%} ({top_row['category']}), "
                f"with the sharpest gain in {surge_row['category']} ({surge_row['delta_pp']:+.1f} pp)"
            )

    if len(rel) >= 2 and (top_row["rate_2026"] - bot_row["rate_2026"]) * 100.0 >= 4.0:
        return (
            f"In 2026, {noun} ranges from {bot_row['rate_2026']:.1%} ({bot_row['category']}) "
            f"to {top_row['rate_2026']:.1%} ({top_row['category']})"
        )

    return f"In 2026, {noun} reaches {top_row['rate_2026']:.1%} in {top_row['category']} ({dimension_label.lower()})"


def build_role_claim_title(
    role_df: pd.DataFrame,
    metric: str,
    granularity: str,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful, filter-aware claim title for the role ranking dumbbell chart."""
    noun = _short_metric_noun(metric)
    rel = role_df[(role_df["n_2026"] >= min_group_n) & role_df["rate_2026"].notna()]
    if len(rel) >= 2:
        top_r = rel.iloc[0]
        bot_r = rel.iloc[-1]
        spread = (top_r["rate_2026"] - bot_r["rate_2026"]) * 100.0
        if spread >= 5.0:
            return (
                f"{top_r['role']} ({top_r['rate_2026']:.0%}) leads 2026 {noun} — "
                f"{spread:.0f} pp ahead of {bot_r['role']} ({bot_r['rate_2026']:.0%})"
            )
        return (
            f"Across reliable {granularity.lower()}, 2026 {noun} spans "
            f"{bot_r['rate_2026']:.0%} to {top_r['rate_2026']:.0%}"
        )
    if len(rel) == 1:
        r = rel.iloc[0]
        return f"In 2026, {r['role']} reaches {r['rate_2026']:.1%} {noun} (n = {int(r['n_2026']):,})"
    return f"2025 vs 2026 {noun} by {granularity.lower()}"


def build_education_claim_title(
    edu_df: pd.DataFrame,
    metric: str,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful, filter-aware claim title for the education level chart."""
    noun = _short_metric_noun(metric)
    rel = edu_df[(edu_df["n_2026"] >= min_group_n) & edu_df["rate_2026"].notna()]
    if rel.empty:
        return f"{noun.capitalize()} by education level (2025 vs 2026)"

    masters = rel[rel["category"] == "Master's / Engineering degree"]
    top_row = rel.loc[rel["rate_2026"].idxmax()]

    if not masters.empty:
        m_row = masters.iloc[0]
        if (
            m_row["n_2025"] >= min_group_n
            and pd.notna(m_row["delta_pp"])
            and abs(m_row["delta_pp"]) >= 2.0
        ):
            return (
                f"Master's / Engineering graduates reach {m_row['rate_2026']:.1%} {noun} in 2026 "
                f"({m_row['delta_pp']:+.1f} pp vs 2025)"
            )
        return (
            f"Master's / Engineering graduates stand at {m_row['rate_2026']:.1%} {noun} in 2026 "
            f"(n = {int(m_row['n_2026']):,})"
        )

    return f"In 2026, {noun} by degree peaks at {top_row['rate_2026']:.1%} ({top_row['category']})"