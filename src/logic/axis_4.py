"""Axis 4 analysis logic — Trust, Costly AI Mistakes, Verification Habits & Avoidance Reasons.

Strict separation rule: pure Python / NumPy / Pandas only — NEVER import Streamlit here.
All calculations consume the harmonized 2025–2026 DataFrame and enriched 2026 DataFrame
from `logic.load_surveys()` without mutating input DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import logic
from src.logic import axis_1 as ax1

LENS_TRUST = "Conditional trust (2026 AITrust)"
LENS_COMPLEX = "Complex task handling (2025 vs 2026)"
LENS_SENTIMENT = "Overall AI sentiment (2025 vs 2026)"
TRUST_LENS_OPTIONS = [LENS_TRUST, LENS_COMPLEX, LENS_SENTIMENT]

USER_SLICE_ALL = "All respondents"
USER_SLICE_USERS = "AI users only"
USER_SLICE_NON_USERS = "Non-AI users only"
USER_SLICE_OPTIONS = [USER_SLICE_ALL, USER_SLICE_USERS, USER_SLICE_NON_USERS]

AI_TRUST_MAP: dict[str, str] = {
    "I trust it for many tasks, including important work decisions": "Trust incl. important work decisions",
    "I trust it when I can easily verify the output": "Trust when output is easily verifiable",
    "I trust it for many tasks, but not important work decisions": "Trust, except important work decisions",
    "I trust it for low-risk work tasks only": "Trust for low-risk tasks only",
    "I do not trust it for most work tasks": "Do not trust for most tasks",
}

AI_TRUST_ORDER = [
    "Trust incl. important work decisions",
    "Trust when output is easily verifiable",
    "Trust, except important work decisions",
    "Trust for low-risk tasks only",
    "Do not trust for most tasks",
]

COMPLEX_ORDER = [
    "Very well",
    "Good, not great",
    "Neutral",
    "Bad",
    "Very poor",
]

AI_AVOID_MAP: dict[str, str] = {
    "I do not avoid using AI at work or school": "Do not avoid AI",
    "Concern over losing job skills or training an AI to replace you": "Fear of skill loss / replacement",
    "Moral or ethical concerns": "Moral or ethical concerns",
    "Issues with privacy or security": "Privacy or security concerns",
    "Environmental concerns": "Environmental concerns",
    "Difficulty or lack of training": "Difficulty or lack of training",
    "Other, please specify:": "Other reason",
}

AI_AVOID_ORDER = [
    "Fear of skill loss / replacement",
    "Moral or ethical concerns",
    "Privacy or security concerns",
    "Environmental concerns",
    "Difficulty or lack of training",
    "Other reason",
    "Do not avoid AI",
]

VERIFICATION_LABELS: dict[str, str] = {
    "Run it locally": "Run & test locally",
    "Compare against codebase context": "Compare against codebase context",
    "Inspect tests/security implications": "Inspect tests & security impact",
    "Read official docs": "Cross-check official docs",
    "Search Stack Overflow": "Search Stack Overflow",
    "Use as-is": "Use as-is (unverified)",
    "Ask a coworker": "Ask a peer / coworker",
}


def filter_axis4_respondents(
    df: pd.DataFrame,
    role_families: list[str] | None = None,
    user_slice: str = USER_SLICE_ALL,
) -> pd.DataFrame:
    """Apply Axis 4 local filters (curriculum track & AI user slice) without mutating input."""
    if df.empty:
        return df.copy()

    out = ax1.enrich_axis1_frame(df)
    mask = pd.Series(True, index=out.index)

    if role_families:
        mask &= out["role_family"].isin(role_families)

    if user_slice == USER_SLICE_USERS:
        mask &= out["ai_answered"] & out["uses_ai"].eq(True)
    elif user_slice == USER_SLICE_NON_USERS:
        mask &= out["ai_answered"] & out["uses_ai"].eq(False)
    elif user_slice != USER_SLICE_ALL:
        raise ValueError(f"Unknown user_slice: {user_slice!r}")

    return out.loc[mask].copy()


def build_axis4_scope_label(
    base_scope_label: str,
    role_families: list[str] | None = None,
    user_slice: str = USER_SLICE_ALL,
) -> str:
    """Append Axis 4 local filters to the global scope description."""
    parts = [base_scope_label]
    if role_families:
        parts.append(
            "tracks: "
            + ", ".join(role_families[:2])
            + (f" (+{len(role_families) - 2})" if len(role_families) > 2 else "")
        )
    if user_slice != USER_SLICE_ALL:
        parts.append(user_slice.lower())
    return " · ".join(parts)


def _explode_multiselect_counts(series: pd.Series) -> tuple[pd.Series, int]:
    """Split semicolon-separated multi-select values and return (counts, n_valid_respondents)."""
    valid = series.dropna().astype("string").str.strip()
    valid = valid[valid != ""]
    n_valid = int(len(valid))
    if n_valid == 0:
        return pd.Series(dtype="int64"), 0
    exploded = valid.str.split(";").explode().str.strip()
    exploded = exploded[exploded != ""]
    return exploded.value_counts(), n_valid


def trust_distribution(
    df_2026: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int, int]:
    """Compute 2026 `AITrust` distribution (excluding 'Not sure / I do not use AI tools')."""
    expected_cols = ["level", "count", "share", "me_95", "low_sample"]
    if df_2026.empty or "AITrust" not in df_2026.columns:
        return pd.DataFrame(columns=expected_cols), 0, 0

    raw = df_2026["AITrust"].dropna()
    n_not_sure = int((raw == "Not sure / I do not use AI tools").sum())
    mapped = raw.map(AI_TRUST_MAP).dropna()
    n_valid = int(len(mapped))
    if n_valid == 0:
        return pd.DataFrame(columns=expected_cols), 0, n_not_sure

    counts = mapped.value_counts()
    rows: list[dict] = []
    for lvl in AI_TRUST_ORDER:
        cnt = int(counts.get(lvl, 0))
        share = cnt / n_valid
        me = logic._proportion_margin_of_error(share, n_valid)
        rows.append(
            {
                "level": lvl,
                "count": cnt,
                "share": share,
                "me_95": np.nan if me is None else me,
                "low_sample": n_valid < min_group_n,
            }
        )
    return pd.DataFrame(rows, columns=expected_cols), n_valid, n_not_sure


def _yearly_ordinal_comparison(
    df_all: pd.DataFrame,
    col: str,
    order: list[str],
    exclude_values: set[str] | None = None,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int, int]:
    """Compute 2025 vs 2026 category share comparison for a harmonized ordinal column."""
    expected_cols = [
        "level",
        "n_2025",
        "share_2025",
        "low_sample_2025",
        "n_2026",
        "share_2026",
        "low_sample_2026",
        "delta_pp",
    ]
    if df_all.empty or col not in df_all.columns:
        return pd.DataFrame(columns=expected_cols), 0, 0

    valid = df_all[df_all[col].notna()].copy()
    if exclude_values:
        valid = valid[~valid[col].isin(exclude_values)]

    s25 = valid[valid["SurveyYear"] == 2025][col]
    s26 = valid[valid["SurveyYear"] == 2026][col]
    tot25, tot26 = int(len(s25)), int(len(s26))
    if tot25 == 0 and tot26 == 0:
        return pd.DataFrame(columns=expected_cols), 0, 0

    c25 = s25.value_counts()
    c26 = s26.value_counts()
    rows: list[dict] = []
    for lvl in order:
        n25 = int(c25.get(lvl, 0))
        n26 = int(c26.get(lvl, 0))
        sh25 = n25 / tot25 if tot25 > 0 else np.nan
        sh26 = n26 / tot26 if tot26 > 0 else np.nan
        delta = (sh26 - sh25) * 100.0 if (not np.isnan(sh25) and not np.isnan(sh26)) else np.nan
        rows.append(
            {
                "level": lvl,
                "n_2025": n25,
                "share_2025": sh25,
                "low_sample_2025": tot25 < min_group_n,
                "n_2026": n26,
                "share_2026": sh26,
                "low_sample_2026": tot26 < min_group_n,
                "delta_pp": delta,
            }
        )
    return pd.DataFrame(rows, columns=expected_cols), tot25, tot26


def complex_comparison_25_26(
    df_all: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int, int]:
    """Compare 2025 vs 2026 perceived AI capability on complex tasks (`AIComplex`, excl. Don't use/know)."""
    return _yearly_ordinal_comparison(
        df_all,
        col="ai_complex",
        order=COMPLEX_ORDER,
        exclude_values={"Don't use / Don't know"},
        min_group_n=min_group_n,
    )


def sentiment_comparison_25_26(
    df_all: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int, int]:
    """Compare 2025 vs 2026 harmonized AI sentiment (`AISent` ↔ `AISentiment`)."""
    return _yearly_ordinal_comparison(
        df_all,
        col="ai_sentiment",
        order=logic.SENTIMENT_ORDER,
        exclude_values=None,
        min_group_n=min_group_n,
    )


def disruption_ranking(
    df_2026: pd.DataFrame,
    exclude_other: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Rank costly AI mistakes (`Disruption`, 2026 multi-select) by share of respondents."""
    expected_cols = ["mistake", "count", "share", "me_95"]
    if df_2026.empty or "Disruption" not in df_2026.columns:
        return pd.DataFrame(columns=expected_cols), 0

    counts, n_valid = _explode_multiselect_counts(df_2026["Disruption"])
    if n_valid == 0:
        return pd.DataFrame(columns=expected_cols), 0

    if exclude_other:
        counts = counts[~counts.index.isin({"Other, please specify", "Other"})]

    rows: list[dict] = []
    for item, cnt in counts.items():
        sh = int(cnt) / n_valid
        me = logic._proportion_margin_of_error(sh, n_valid)
        rows.append(
            {
                "mistake": str(item),
                "count": int(cnt),
                "share": sh,
                "me_95": np.nan if me is None else me,
            }
        )
    return pd.DataFrame(rows, columns=expected_cols), n_valid


def verification_habits_table(
    df_2026: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int, int, int]:
    """Compute 2026 `AIWorkNext` verification habits overall and for Employed vs Students."""
    expected_cols = [
        "habit_raw",
        "habit",
        "is_unverified",
        "count_all",
        "share_all",
        "employed_share",
        "student_share",
        "student_minus_employed_pp",
        "has_status_comparison",
    ]
    if df_2026.empty or "AIWorkNext" not in df_2026.columns:
        return pd.DataFrame(columns=expected_cols), 0, 0, 0

    # Keep respondents answering AIWorkNext who did not strictly pick "I do not use AI tools."
    valid = df_2026[df_2026["AIWorkNext"].notna()].copy()
    valid = valid[valid["AIWorkNext"].astype("string").str.strip().ne("I do not use AI tools.")]

    all_counts, n_all = _explode_multiselect_counts(valid["AIWorkNext"])
    if n_all == 0:
        return pd.DataFrame(columns=expected_cols), 0, 0, 0

    emp_counts, n_emp = _explode_multiselect_counts(valid[valid["employment_group"] == "Employed"]["AIWorkNext"])
    stud_counts, n_stud = _explode_multiselect_counts(valid[valid["employment_group"] == "Student"]["AIWorkNext"])
    can_compare = n_emp >= min_group_n and n_stud >= min_group_n

    all_counts = all_counts[all_counts.index != "I do not use AI tools."]

    rows: list[dict] = []
    for raw_h, cnt in all_counts.items():
        sh_all = int(cnt) / n_all
        sh_emp = int(emp_counts.get(raw_h, 0)) / n_emp if n_emp > 0 else np.nan
        sh_stud = int(stud_counts.get(raw_h, 0)) / n_stud if n_stud > 0 else np.nan
        diff_pp = (sh_stud - sh_emp) * 100.0 if (not np.isnan(sh_emp) and not np.isnan(sh_stud)) else np.nan
        rows.append(
            {
                "habit_raw": str(raw_h),
                "habit": VERIFICATION_LABELS.get(str(raw_h), str(raw_h)),
                "is_unverified": str(raw_h) == "Use as-is",
                "count_all": int(cnt),
                "share_all": sh_all,
                "employed_share": sh_emp,
                "student_share": sh_stud,
                "student_minus_employed_pp": diff_pp,
                "has_status_comparison": can_compare,
            }
        )
    out = pd.DataFrame(rows, columns=expected_cols)
    return out, n_all, n_emp, n_stud


def avoidance_distribution(df_2026: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Compute 2026 `AIAvoid` distribution (reasons for avoiding AI at work or school)."""
    expected_cols = ["reason", "is_no_avoid", "count", "share", "me_95"]
    if df_2026.empty or "AIAvoid" not in df_2026.columns:
        return pd.DataFrame(columns=expected_cols), 0

    mapped = df_2026["AIAvoid"].map(AI_AVOID_MAP).dropna()
    n_valid = int(len(mapped))
    if n_valid == 0:
        return pd.DataFrame(columns=expected_cols), 0

    counts = mapped.value_counts()
    rows: list[dict] = []
    for reason in AI_AVOID_ORDER:
        cnt = int(counts.get(reason, 0))
        sh = cnt / n_valid
        me = logic._proportion_margin_of_error(sh, n_valid)
        rows.append(
            {
                "reason": reason,
                "is_no_avoid": reason == "Do not avoid AI",
                "count": cnt,
                "share": sh,
                "me_95": np.nan if me is None else me,
            }
        )
    out = pd.DataFrame(rows, columns=expected_cols)
    # Sort avoidance barriers descending while keeping "Do not avoid AI" at the bottom as reference
    barriers = out[~out["is_no_avoid"]].sort_values(by="share", ascending=False)
    ref = out[out["is_no_avoid"]]
    out = pd.concat([barriers, ref], ignore_index=True)
    return out, n_valid


def source_attribution_summary(df_2026: pd.DataFrame) -> dict:
    """Compute share of 2026 respondents rating source attribution (`KnowledgeSourceAI`) as Important/Very important."""
    if df_2026.empty or "KnowledgeSourceAI" not in df_2026.columns:
        return {"n_valid": 0, "important_or_very_share": None, "very_important_share": None}
    s = df_2026["KnowledgeSourceAI"].dropna()
    n = int(len(s))
    if n == 0:
        return {"n_valid": 0, "important_or_very_share": None, "very_important_share": None}
    return {
        "n_valid": n,
        "important_or_very_share": float(s.isin(["Very important", "Important"]).mean()),
        "very_important_share": float(s.eq("Very important").mean()),
    }


def compute_axis4_kpis(
    df_all_f: pd.DataFrame,
    df_2026_f: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> dict:
    """Compute headline Axis 4 KPIs across trust, costly mistakes, source attribution, and avoidance."""
    trust_df, n_trust, _ = trust_distribution(df_2026_f, min_group_n=min_group_n)
    dis_df, n_dis = disruption_ranking(df_2026_f)
    ver_df, n_ver, n_emp, n_stud = verification_habits_table(df_2026_f, min_group_n=min_group_n)
    av_df, n_av = avoidance_distribution(df_2026_f)
    src_attr = source_attribution_summary(df_2026_f)
    comp_df, n_comp25, n_comp26 = complex_comparison_25_26(df_all_f, min_group_n=min_group_n)

    uncond_trust = None
    cautious_trust = None
    verifiable_trust = None
    if not trust_df.empty:
        u_row = trust_df[trust_df["level"] == "Trust incl. important work decisions"]
        v_row = trust_df[trust_df["level"] == "Trust when output is easily verifiable"]
        if not u_row.empty:
            uncond_trust = float(u_row["share"].iloc[0])
            cautious_trust = 1.0 - uncond_trust
        if not v_row.empty:
            verifiable_trust = float(v_row["share"].iloc[0])

    top_dis_name = str(dis_df.iloc[0]["mistake"]) if not dis_df.empty else None
    top_dis_rate = float(dis_df.iloc[0]["share"]) if not dis_df.empty else None

    use_as_is_all = None
    use_as_is_stud = None
    use_as_is_emp = None
    if not ver_df.empty:
        asis = ver_df[ver_df["is_unverified"]]
        if not asis.empty:
            use_as_is_all = float(asis["share_all"].iloc[0])
            if pd.notna(asis["student_share"].iloc[0]):
                use_as_is_stud = float(asis["student_share"].iloc[0])
            if pd.notna(asis["employed_share"].iloc[0]):
                use_as_is_emp = float(asis["employed_share"].iloc[0])

    avoid_any_share = None
    top_avoid_reason = None
    top_avoid_share = None
    if not av_df.empty:
        no_av = av_df[av_df["is_no_avoid"]]
        if not no_av.empty:
            avoid_any_share = 1.0 - float(no_av["share"].iloc[0])
        barriers = av_df[~av_df["is_no_avoid"]]
        if not barriers.empty:
            top_avoid_reason = str(barriers.iloc[0]["reason"])
            top_avoid_share = float(barriers.iloc[0]["share"])

    complex_good_26 = None
    complex_good_delta = None
    if not comp_df.empty and n_comp26 > 0:
        good_rows = comp_df[comp_df["level"].isin(["Very well", "Good, not great"])]
        complex_good_26 = float(good_rows["share_2026"].sum())
        if n_comp25 >= min_group_n:
            complex_good_25 = float(good_rows["share_2025"].sum())
            complex_good_delta = (complex_good_26 - complex_good_25) * 100.0

    return {
        "n_trust_valid": n_trust,
        "unconditional_trust_share": uncond_trust,
        "cautious_or_conditional_share": cautious_trust,
        "verifiable_trust_share": verifiable_trust,
        "n_disruption_valid": n_dis,
        "top_disruption_name": top_dis_name,
        "top_disruption_rate": top_dis_rate,
        "n_verify_valid": n_ver,
        "n_verify_emp": n_emp,
        "n_verify_stud": n_stud,
        "use_as_is_all": use_as_is_all,
        "use_as_is_emp": use_as_is_emp,
        "use_as_is_stud": use_as_is_stud,
        "n_avoid_valid": n_av,
        "avoid_any_share": avoid_any_share,
        "top_avoid_reason": top_avoid_reason,
        "top_avoid_share": top_avoid_share,
        "n_source_attr_valid": src_attr["n_valid"],
        "source_attr_important_share": src_attr["important_or_very_share"],
        "complex_good_2026": complex_good_26,
        "complex_good_delta_pp": complex_good_delta,
        "n_complex_2026": n_comp26,
        "n_complex_2025": n_comp25,
    }


def build_trust_lens_claim_title(
    lens: str,
    trust_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    sent_df: pd.DataFrame,
    n_trust: int,
    n_comp25: int,
    n_comp26: int,
    n_sent25: int,
    n_sent26: int,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful claim title for Figure 1 depending on the active trust/perception lens."""
    if lens == LENS_TRUST:
        if not trust_df.empty and n_trust >= min_group_n:
            u = float(trust_df.loc[trust_df["level"] == "Trust incl. important work decisions", "share"].iloc[0])
            v = float(trust_df.loc[trust_df["level"] == "Trust when output is easily verifiable", "share"].iloc[0])
            return (
                f"Only {u:.1%} trust AI for important work decisions — "
                f"{v:.0%} trust it only when output is easily verifiable"
            )
        return "Conditional trust in AI tool outputs (2026 AITrust)"

    if lens == LENS_COMPLEX:
        if not comp_df.empty and n_comp26 >= min_group_n:
            g26 = float(comp_df[comp_df["level"].isin(["Very well", "Good, not great"])]["share_2026"].sum())
            if n_comp25 >= min_group_n:
                g25 = float(comp_df[comp_df["level"].isin(["Very well", "Good, not great"])]["share_2025"].sum())
                diff = (g26 - g25) * 100.0
                return (
                    f"Confidence in AI on complex tasks jumps from {g25:.0%} (2025) to {g26:.0%} (2026) "
                    f"({diff:+.1f} pp)"
                )
            return f"In 2026, {g26:.0%} rate AI as 'Good' or 'Very well' on complex tasks"
        return "Perceived AI handling of complex tasks (2025 vs 2026)"

    # Sentiment
    if not sent_df.empty and n_sent26 >= min_group_n:
        f26 = float(sent_df[sent_df["level"].isin(["Very favorable", "Favorable"])]["share_2026"].sum())
        u26 = float(sent_df[sent_df["level"].isin(["Unfavorable", "Very unfavorable"])]["share_2026"].sum())
        if n_sent25 >= min_group_n:
            f25 = float(sent_df[sent_df["level"].isin(["Very favorable", "Favorable"])]["share_2025"].sum())
            return (
                f"AI sentiment holds steady at {f26:.0%} favorable in 2026 (vs {f25:.0%} in 2025), "
                f"with {u26:.0%} unfavorable"
            )
        return f"In 2026, {f26:.0%} hold a favorable stance on AI tools ({u26:.0%} unfavorable)"
    return "Overall attitude toward AI tools (2025 vs 2026)"


def build_disruption_claim_title(dis_df: pd.DataFrame, n_dis: int) -> str:
    """Build a truthful claim title for Figure 2 (Costly AI Mistakes)."""
    if not dis_df.empty and n_dis > 0:
        r1 = dis_df.iloc[0]
        if len(dis_df) >= 2:
            r2 = dis_df.iloc[1]
            return (
                f"'{r1['mistake']}' ({r1['share']:.0%}) and '{r2['mistake'].lower()}' ({r2['share']:.0%}) "
                "cost teams the most time in 2026"
            )
        return f"'{r1['mistake']}' is the #1 time-costing AI mistake ({r1['share']:.0%}, 2026)"
    return "AI mistakes costing developers the most time in 2026 (Disruption)"


def build_verification_claim_title(
    ver_df: pd.DataFrame,
    n_all: int,
    n_emp: int,
    n_stud: int,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful claim title for Figure 3 (Verification Habits — AIWorkNext)."""
    if ver_df.empty or n_all == 0:
        return "Verification habits before using AI-generated code (2026)"

    top_h = ver_df.iloc[0]
    if n_emp >= min_group_n and n_stud >= min_group_n:
        insp = ver_df[ver_df["habit_raw"] == "Inspect tests/security implications"]
        asis = ver_df[ver_df["is_unverified"]]
        if not insp.empty and not asis.empty:
            emp_i = float(insp["employed_share"].iloc[0]) * 100.0
            stud_i = float(insp["student_share"].iloc[0]) * 100.0
            emp_a = float(asis["employed_share"].iloc[0]) * 100.0
            stud_a = float(asis["student_share"].iloc[0]) * 100.0
            if emp_i - stud_i >= 4.0:
                return (
                    f"Students check tests/security less than pros ({stud_i:.0f}% vs {emp_i:.0f}%) "
                    f"and use AI code as-is more often ({stud_a:.1f}% vs {emp_a:.1f}%)"
                )
    return f"{top_h['share_all']:.0%} run AI code locally before using it — verification dominates over 'use as-is'"


def build_avoidance_claim_title(av_df: pd.DataFrame, n_av: int) -> str:
    """Build a truthful claim title for Figure 4 (AI Avoidance Reasons — AIAvoid)."""
    if av_df.empty or n_av == 0:
        return "Reasons for avoiding AI tools at work or school (2026)"

    no_av = av_df[av_df["is_no_avoid"]]
    barriers = av_df[~av_df["is_no_avoid"]]
    if not no_av.empty and not barriers.empty:
        avoid_pct = (1.0 - float(no_av["share"].iloc[0])) * 100.0
        b1 = barriers.iloc[0]
        b2 = barriers.iloc[1] if len(barriers) >= 2 else None
        if b2 is not None:
            return (
                f"{avoid_pct:.0f}% report a reason to avoid AI — led by {b1['reason'].lower()} "
                f"({b1['share']:.0%}) and {b2['reason'].lower()} ({b2['share']:.0%})"
            )
        return f"{avoid_pct:.0f}% report avoiding AI, led by {b1['reason'].lower()} ({b1['share']:.0%})"
    return "Reasons for avoiding AI tools at work or school (2026)"