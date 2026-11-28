"""Axis 5 analysis logic — AI Learning Channels, School Gap, Employer Tooling & Curriculum Roadmap.

Strict separation rule: pure Python / NumPy / Pandas only — NEVER import Streamlit here.
All calculations consume the harmonized 2025–2026 DataFrame and enriched 2026 DataFrame
from `logic.load_surveys()` without mutating input DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import logic
from src.logic import axis_1 as ax1

LENS_SKILLS = "What drives next skills (CommunitySkills)"
LENS_AITRY = "Employer AI tooling strategy (AITry)"
SIGNALS_LENS_OPTIONS = [LENS_SKILLS, LENS_AITRY]

# Case-insensitive normalization aligning `LearnAIHow` and `LearnCodeHow` 1:1
CHANNEL_CANONICAL_MAP: dict[str, str] = {
    "ai codegen tools or ai-enabled apps": "AI CodeGen tools & apps",
    "other online resources (e.g. standard search, forum, online community)": "Online resources & forums",
    "technical documentation (is generated for/by the tool or system)": "Technical documentation",
    "videos (not associated with specific online course or certification)": "Videos (YouTube, etc.)",
    "colleague or on-the-job training": "Colleague / on-the-job training",
    "blogs or podcasts": "Blogs or podcasts",
    "online courses or certification (includes all media types)": "Online courses / certifications",
    "stack overflow or stack exchange": "Stack Overflow / Stack Exchange",
    "books / physical media": "Books / physical media",
    "school (i.e., university, college, etc)": "School / University",
    "games or coding challenges": "Games or coding challenges",
    "coding bootcamp": "Coding bootcamp",
    "other, please specify": "Other",
}

AITRY_MAP: dict[str, str] = {
    "We use a few approved tools or models": "A few approved tools / models",
    "We mostly use one approved tool or model": "One main approved tool / model",
    "Different teams choose their own tools or models": "Teams choose their own tools",
    "We are trying multiple tools or models before deciding what to use longer-term": "Piloting multiple tools",
    "We are building internal tools or models": "Building internal tools / models",
    "We are not using AI tools or models in a meaningful way": "No meaningful AI use",
}

AITRY_ORDER = [
    "A few approved tools / models",
    "One main approved tool / model",
    "Piloting multiple tools",
    "Teams choose their own tools",
    "Building internal tools / models",
    "No meaningful AI use",
]

STANDARDIZED_AITRY_SET = {
    "A few approved tools / models",
    "One main approved tool / model",
}

# Evidence-backed 4-pillar curriculum roadmap synthesized from Axes 1–5
CURRICULUM_ROADMAP = pd.DataFrame(
    [
        {
            "Pillar": "1. Core Fundamentals + Guardrails",
            "Target Cycle": "Years 1–2 (Pre-Engineering / Bachelor)",
            "Survey Evidence Anchor": (
                "Lower AI attachment in C (60%) & Assembly (53%); students fear skill loss (28.2%) "
                "and paste AI code as-is 1.6× more often than pros (13.8% vs 8.8%)."
            ),
            "Recommended Curriculum Action": (
                "Keep AI-free algorithmic & systems checkpoints in C/Assembly; publish an explicit "
                "School AI Charter covering ethics, skill preservation, and French Green/Frugal AI concerns (18.7%)."
            ),
            "Assessment Mode": "Closed-book fundamentals + oral code comprehension checks",
        },
        {
            "Pillar": "2. Verification-First Engineering",
            "Target Cycle": "Years 2–4 (Core CS / Software Engineering)",
            "Survey Evidence Anchor": (
                "93.3% do NOT trust AI unconditionally; #1–#2 time sinks are plausible-but-wrong code (69.3%) "
                "and hard-to-review code (54.2%; 58.1% FR); security is #1 expected growth task (43.3%)."
            ),
            "Recommended Curriculum Action": (
                "Embed mandatory unit/integration testing, security static analysis, PR review labs, "
                "and bug-hunting exercises on intentionally flawed AI-generated codebases."
            ),
            "Assessment Mode": "Graded PR reviews, test coverage, and security audit reports",
        },
        {
            "Pillar": "3. Track-Specific Agentic Labs",
            "Target Cycle": "Years 4–5 (Master's / Engineering Majors)",
            "Survey Evidence Anchor": (
                "Master's/Eng. grads hit 87.2% adoption; Python (93%), Rust (93%), TS (91%) are AI-native; "
                "Claude Code (68%) & Copilot (61%) lead; Mistral reaches 32.7% in France; 48–51% of employers standardize approved toolsets."
            ),
            "Recommended Curriculum Action": (
                "Make multi-vendor CLI/IDE coding agents mandatory in Software, Data/AI, and Cloud tracks "
                "(including sovereign/open-weight models like Mistral); tailor constraints for Embedded & Graphics."
            ),
            "Assessment Mode": "Peer-reviewed capstone projects with governed tool logs & architecture defenses",
        },
        {
            "Pillar": "4. Faculty Upskilling & Peer Studios",
            "Target Cycle": "School-Wide Enabler (Continuous)",
            "Survey Evidence Anchor": (
                "Employed AI learning surged to 83.6% vs 58.4% for students (+25.1 pp); School accounts for only "
                "5.5% of AI learning overall (29.7% among students); peers (51.6% FR) drive skill choices; Academic researchers lag (57.6% FR)."
            ),
            "Recommended Curriculum Action": (
                "Fund semesterly faculty AI-tooling workshops with industry partners and shift labs toward "
                "peer-learning studios and enterprise-governed sandboxes."
            ),
            "Assessment Mode": "Annual syllabus audit + student/employer readiness feedback",
        },
    ]
)


def filter_axis5_respondents(
    df: pd.DataFrame,
    role_families: list[str] | None = None,
) -> pd.DataFrame:
    """Apply Axis 5 local filter (curriculum track) without mutating input DataFrame."""
    if df.empty:
        return df.copy()
    if not role_families:
        return df.copy()
    out = ax1.enrich_axis1_frame(df)
    return out[out["role_family"].isin(role_families)].copy()


def build_axis5_scope_label(
    base_scope_label: str,
    role_families: list[str] | None = None,
) -> str:
    """Append Axis 5 local filters to the global scope description."""
    if not role_families:
        return base_scope_label
    txt = "tracks: " + ", ".join(role_families[:2]) + (f" (+{len(role_families) - 2})" if len(role_families) > 2 else "")
    return f"{base_scope_label} · {txt}"


def _explode_multiselect_counts(series: pd.Series, normalize_lower: bool = False) -> tuple[pd.Series, int]:
    """Split semicolon-separated answers and return (value_counts, n_valid_respondents)."""
    valid = series.dropna().astype("string").str.strip()
    valid = valid[valid != ""]
    n_valid = int(len(valid))
    if n_valid == 0:
        return pd.Series(dtype="int64"), 0
    exploded = valid.str.split(";").explode().str.strip()
    exploded = exploded[exploded != ""]
    if normalize_lower:
        exploded = exploded.str.lower()
    return exploded.value_counts(), n_valid


def learning_trend_by_status(
    df_all: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compare 2025 (`LearnCodeAI`) vs 2026 (`LearnAI`) AI learning rate overall and by main status."""
    segments = ["All selected respondents", *logic.MAIN_STATUS_GROUPS]
    expected_cols = [
        "segment",
        "SurveyYear",
        "n_respondents",
        "learn_rate",
        "margin_of_error",
        "low_sample",
    ]
    if df_all.empty or "learned_ai" not in df_all.columns:
        return pd.DataFrame(columns=expected_cols)

    valid = df_all[df_all["learned_ai"].notna()].copy()
    rows: list[dict] = []
    for seg in segments:
        seg_df = valid if seg == "All selected respondents" else valid[valid["employment_group"] == seg]
        for year in (2025, 2026):
            sub = seg_df[seg_df["SurveyYear"] == year]
            n = int(len(sub))
            rate = float(sub["learned_ai"].mean()) if n > 0 else np.nan
            me = logic._proportion_margin_of_error(None if np.isnan(rate) else rate, n)
            rows.append(
                {
                    "segment": seg,
                    "SurveyYear": year,
                    "n_respondents": n,
                    "learn_rate": rate,
                    "margin_of_error": np.nan if me is None else me,
                    "low_sample": n < min_group_n,
                }
            )
    out = pd.DataFrame(rows, columns=expected_cols)
    out["segment"] = pd.Categorical(out["segment"], categories=segments, ordered=True)
    return out


def learning_channels_comparison(
    df_2026: pd.DataFrame,
    exclude_other: bool = True,
) -> tuple[pd.DataFrame, int, int]:
    """Compare 2026 AI learning channels (`LearnAIHow`) vs coding learning channels (`LearnCodeHow`)."""
    expected_cols = [
        "channel",
        "is_school",
        "ai_count",
        "ai_share",
        "code_count",
        "code_share",
        "ai_minus_code_pp",
    ]
    if df_2026.empty:
        return pd.DataFrame(columns=expected_cols), 0, 0

    ai_counts, n_ai = _explode_multiselect_counts(df_2026["LearnAIHow"], normalize_lower=True)
    code_counts, n_code = _explode_multiselect_counts(df_2026["LearnCodeHow"], normalize_lower=True)
    if n_ai == 0 and n_code == 0:
        return pd.DataFrame(columns=expected_cols), 0, 0

    # Aggregate into canonical display labels
    all_raw = list(dict.fromkeys(list(ai_counts.index) + list(code_counts.index)))
    canon_ai: dict[str, int] = {}
    canon_code: dict[str, int] = {}
    for raw_key in all_raw:
        label = CHANNEL_CANONICAL_MAP.get(str(raw_key), str(raw_key).title())
        if exclude_other and label == "Other":
            continue
        canon_ai[label] = canon_ai.get(label, 0) + int(ai_counts.get(raw_key, 0))
        canon_code[label] = canon_code.get(label, 0) + int(code_counts.get(raw_key, 0))

    rows: list[dict] = []
    for label in canon_ai.keys():
        ac = canon_ai[label]
        cc = canon_code[label]
        a_sh = ac / n_ai if n_ai > 0 else np.nan
        c_sh = cc / n_code if n_code > 0 else np.nan
        diff = (a_sh - c_sh) * 100.0 if (not np.isnan(a_sh) and not np.isnan(c_sh)) else np.nan
        rows.append(
            {
                "channel": label,
                "is_school": label == "School / University",
                "ai_count": ac,
                "ai_share": a_sh,
                "code_count": cc,
                "code_share": c_sh,
                "ai_minus_code_pp": diff,
            }
        )
    out = pd.DataFrame(rows, columns=expected_cols)
    if not out.empty:
        out = out.sort_values(by=["ai_share", "code_share"], ascending=[False, False]).reset_index(drop=True)
    return out, n_ai, n_code


def community_skills_ranking(
    df_2026: pd.DataFrame,
    top_n: int = 11,
) -> tuple[pd.DataFrame, int]:
    """Rank 2026 `CommunitySkills` drivers influencing what skills developers learn next."""
    expected_cols = ["source", "is_formal_course", "count", "share", "me_95"]
    if df_2026.empty or "CommunitySkills" not in df_2026.columns:
        return pd.DataFrame(columns=expected_cols), 0

    counts, n_valid = _explode_multiselect_counts(df_2026["CommunitySkills"], normalize_lower=False)
    if n_valid == 0:
        return pd.DataFrame(columns=expected_cols), 0

    counts = counts[~counts.index.isin({"Other, please specify", "Other"})].head(top_n)
    rows: list[dict] = []
    for src, cnt in counts.items():
        sh = int(cnt) / n_valid
        me = logic._proportion_margin_of_error(sh, n_valid)
        rows.append(
            {
                "source": str(src),
                "is_formal_course": str(src) == "Courses or certifications",
                "count": int(cnt),
                "share": sh,
                "me_95": np.nan if me is None else me,
            }
        )
    return pd.DataFrame(rows, columns=expected_cols), n_valid


def employer_ai_try_distribution(df_2026: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Compute 2026 `AITry` organizational AI tooling strategy (excluding 'Not sure')."""
    expected_cols = ["approach", "is_standardized", "count", "share", "me_95"]
    if df_2026.empty or "AITry" not in df_2026.columns:
        return pd.DataFrame(columns=expected_cols), 0, 0

    raw = df_2026["AITry"].dropna()
    n_not_sure = int((raw == "Not sure").sum())
    mapped = raw.map(AITRY_MAP).dropna()
    n_valid = int(len(mapped))
    if n_valid == 0:
        return pd.DataFrame(columns=expected_cols), 0, n_not_sure

    counts = mapped.value_counts()
    rows: list[dict] = []
    for app in AITRY_ORDER:
        cnt = int(counts.get(app, 0))
        sh = cnt / n_valid
        me = logic._proportion_margin_of_error(sh, n_valid)
        rows.append(
            {
                "approach": app,
                "is_standardized": app in STANDARDIZED_AITRY_SET,
                "count": cnt,
                "share": sh,
                "me_95": np.nan if me is None else me,
            }
        )
    return pd.DataFrame(rows, columns=expected_cols), n_valid, n_not_sure


def compute_axis5_kpis(
    df_all_f: pd.DataFrame,
    df_2026_f: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> dict:
    """Compute headline KPIs for Axis 5 (AI learning growth, pro-student gap, school share, employer tooling)."""
    trend = learning_trend_by_status(df_all_f, min_group_n=min_group_n)
    ch_df, n_ai_how, n_code_how = learning_channels_comparison(df_2026_f)
    skills_df, n_skills = community_skills_ranking(df_2026_f)
    aitry_df, n_aitry, _ = employer_ai_try_distribution(df_2026_f)

    def _get_seg(seg: str, yr: int) -> tuple[int, float | None]:
        sub = trend[(trend["segment"] == seg) & (trend["SurveyYear"] == yr)]
        if sub.empty:
            return 0, None
        n = int(sub["n_respondents"].iloc[0])
        r = None if pd.isna(sub["learn_rate"].iloc[0]) else float(sub["learn_rate"].iloc[0])
        return n, r

    n_all_25, r_all_25 = _get_seg("All selected respondents", 2025)
    n_all_26, r_all_26 = _get_seg("All selected respondents", 2026)
    learn_delta_pp = (r_all_26 - r_all_25) * 100.0 if (r_all_25 is not None and r_all_26 is not None) else None

    n_pro_26, r_pro_26 = _get_seg("Employed", 2026)
    n_stud_26, r_stud_26 = _get_seg("Student", 2026)
    pro_minus_stud_pp = (
        (r_pro_26 - r_stud_26) * 100.0
        if (r_pro_26 is not None and r_stud_26 is not None and n_pro_26 >= min_group_n and n_stud_26 >= min_group_n)
        else None
    )

    school_ai = None
    school_code = None
    school_gap_pp = None
    if not ch_df.empty:
        sch = ch_df[ch_df["is_school"]]
        if not sch.empty:
            school_ai = None if pd.isna(sch["ai_share"].iloc[0]) else float(sch["ai_share"].iloc[0])
            school_code = None if pd.isna(sch["code_share"].iloc[0]) else float(sch["code_share"].iloc[0])
            if school_ai is not None and school_code is not None:
                school_gap_pp = (school_ai - school_code) * 100.0

    top_skill_src = str(skills_df.iloc[0]["source"]) if not skills_df.empty else None
    top_skill_sh = float(skills_df.iloc[0]["share"]) if not skills_df.empty else None

    std_share = None
    if not aitry_df.empty and n_aitry > 0:
        std_share = float(aitry_df[aitry_df["is_standardized"]]["share"].sum())

    return {
        "n_learn_2025": n_all_25,
        "n_learn_2026": n_all_26,
        "learn_rate_2025": r_all_25,
        "learn_rate_2026": r_all_26,
        "learn_delta_pp": learn_delta_pp,
        "pro_learn_2026": r_pro_26,
        "n_pro_learn_2026": n_pro_26,
        "student_learn_2026": r_stud_26,
        "n_student_learn_2026": n_stud_26,
        "pro_minus_student_learn_pp": pro_minus_stud_pp,
        "school_ai_share": school_ai,
        "school_code_share": school_code,
        "school_gap_pp": school_gap_pp,
        "n_ai_how": n_ai_how,
        "n_code_how": n_code_how,
        "top_skill_driver": top_skill_src,
        "top_skill_share": top_skill_sh,
        "n_skills_valid": n_skills,
        "employer_standardized_share": std_share,
        "n_aitry_valid": n_aitry,
    }


def build_learning_trend_claim_title(
    kpis: dict,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful claim title for Figure 1 (2025 vs 2026 AI learning by status)."""
    r25 = kpis.get("learn_rate_2025")
    r26 = kpis.get("learn_rate_2026")
    gap = kpis.get("pro_minus_student_learn_pp")
    n25 = kpis.get("n_learn_2025", 0)
    n26 = kpis.get("n_learn_2026", 0)

    if r26 is not None and n26 >= min_group_n:
        if gap is not None and gap >= 8.0:
            return (
                f"Active AI learning climbs to {r26:.0%} in 2026 — "
                f"with employed engineers ({kpis['pro_learn_2026']:.0%}) {gap:.0f} pp ahead of students ({kpis['student_learn_2026']:.0%})"
            )
        if r25 is not None and n25 >= min_group_n:
            diff = (r26 - r25) * 100.0
            return f"Active AI learning rises from {r25:.1%} (2025) to {r26:.1%} (2026) ({diff:+.1f} pp)"
        return f"In 2026, {r26:.1%} of respondents spent time learning AI tooling (n = {n26:,})"
    return "Share of respondents actively learning AI tools (2025 vs 2026)"


def build_channels_claim_title(
    ch_df: pd.DataFrame,
    n_ai: int,
    n_code: int,
    show_code_baseline: bool,
) -> str:
    """Build a truthful claim title for Figure 2 (AI learning channels vs School gap)."""
    if ch_df.empty or n_ai == 0:
        return "Channels used to learn AI tooling in 2026 (LearnAIHow)"
    top_ch = ch_df.iloc[0]
    sch = ch_df[ch_df["is_school"]]
    if not sch.empty and pd.notna(sch["ai_share"].iloc[0]):
        s_ai = float(sch["ai_share"].iloc[0]) * 100.0
        if show_code_baseline and n_code > 0 and pd.notna(sch["code_share"].iloc[0]):
            s_code = float(sch["code_share"].iloc[0]) * 100.0
            if s_code - s_ai >= 4.0:
                return (
                    f"School accounts for only {s_ai:.1f}% of AI learning (vs {s_code:.1f}% for coding) — "
                    f"self-learning dominates via {top_ch['channel'].lower()}"
                )
        return (
            f"Self-learning dominates AI upskilling ({top_ch['channel']}: {top_ch['ai_share']:.0%}), "
            f"while School accounts for {s_ai:.1f}%"
        )
    return f"{top_ch['channel']} leads 2026 AI learning channels at {top_ch['ai_share']:.0%}"


def build_signals_claim_title(
    lens: str,
    skills_df: pd.DataFrame,
    n_skills: int,
    aitry_df: pd.DataFrame,
    n_aitry: int,
) -> str:
    """Build a truthful claim title for Figure 3 (CommunitySkills or AITry)."""
    if lens == LENS_SKILLS:
        if not skills_df.empty and n_skills > 0:
            r1 = skills_df.iloc[0]
            courses = skills_df[skills_df["is_formal_course"]]
            if not courses.empty:
                c_sh = float(courses["share"].iloc[0]) * 100.0
                return (
                    f"{r1['source']} ({r1['share']:.0%}) drives next-skill choices far more than "
                    f"formal courses ({c_sh:.1f}%)"
                )
            return f"{r1['source']} is the #1 driver of next-skill choices in 2026 ({r1['share']:.0%})"
        return "What influences which technical and AI skills developers learn next (2026)"

    if not aitry_df.empty and n_aitry > 0:
        std_pct = float(aitry_df[aitry_df["is_standardized"]]["share"].sum()) * 100.0
        no_use = aitry_df[aitry_df["approach"] == "No meaningful AI use"]
        no_pct = float(no_use["share"].iloc[0]) * 100.0 if not no_use.empty else 0.0
        return (
            f"{std_pct:.0f}% of employers standardize on one or a few approved AI tools "
            f"(only {no_pct:.0f}% report no meaningful AI use)"
        )
    return "How organizations approach AI tools and models in 2026 (AITry)"