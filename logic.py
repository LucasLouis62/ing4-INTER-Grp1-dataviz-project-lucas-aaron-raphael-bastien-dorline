"""Common analysis logic for the Stack Overflow 2025–2026 Analytics App.

Strict rule: pure Python / NumPy / Pandas only — NEVER import Streamlit here.
All paths are portable relative to this module's directory.
All user-facing labels, categories, and generated titles are 100% in English.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATA_2026_PUBLIC = DATA_DIR / "2026" / "survey_results_public.csv"
DATA_2026_SCHEMA = DATA_DIR / "2026" / "survey_results_schema.csv"
DATA_2025_PUBLIC = DATA_DIR / "2025" / "results.csv"
DATA_2025_SCHEMA = DATA_DIR / "2025" / "schema.csv"

# ---------------------------------------------------------------------------
# Guardrail thresholds (statistically justified via 95% binomial margin of error)
# Worst-case 95% ME for a proportion p is 1.96 * sqrt(0.25 / n) ≈ 0.98 / sqrt(n):
# - MIN_RESPONDENTS = 50 -> global ME <= ±13.9 pp (prevents misleading dashboards
#   while preserving key French slices such as French students in 2026, n = 71).
# - MIN_GROUP_RESPONDENTS = 30 -> flags individual bars/cells with ME > ±17.9 pp
#   using hatching and an explicit caution notice.
# ---------------------------------------------------------------------------
MIN_RESPONDENTS = 50
MIN_GROUP_RESPONDENTS = 30

# Geographic scopes exposed in the global sidebar
GEO_SCOPES = [
    "Worldwide",
    "France only",
    "Europe (excl. France)",
    "Custom country selection",
]

EUROPEAN_COUNTRIES = {
    "Albania", "Andorra", "Austria", "Belarus", "Belgium", "Bosnia and Herzegovina",
    "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia",
    "Finland", "France", "Germany", "Greece", "Hungary", "Iceland", "Ireland",
    "Italy", "Kosovo", "Latvia", "Liechtenstein", "Lithuania", "Luxembourg",
    "Malta", "Moldova", "Monaco", "Montenegro", "Netherlands", "North Macedonia",
    "Norway", "Poland", "Portugal", "Republic of North Macedonia", "Romania",
    "San Marino", "Serbia", "Slovakia", "Slovenia", "Spain", "Sweden",
    "Switzerland", "Ukraine", "United Kingdom of Great Britain and Northern Ireland",
}

NORTH_AMERICA_COUNTRIES = {"United States of America", "Canada", "Mexico"}

# Identical Employment values in both 2025 and 2026 surveys -> exact 1:1 mapping
EMPLOYMENT_MAP = {
    "Employed": "Employed",
    "Independent contractor, freelancer, or self-employed": "Freelance / Self-employed",
    "Student": "Student",
    "Not employed": "Not employed",
    "Retired": "Retired",
    "I prefer not to say": "Prefer not to say",
}

EMPLOYMENT_ORDER = [
    "Employed",
    "Freelance / Self-employed",
    "Student",
    "Not employed",
    "Retired",
    "Prefer not to say",
]

MAIN_STATUS_GROUPS = [
    "Employed",
    "Freelance / Self-employed",
    "Student",
]

AGE_MAP = {
    "Under 18 years old": "Under 18",
    "18-24 years old": "18–24",
    "25-34 years old": "25–34",
    "35-44 years old": "35–44",
    "45-54 years old": "45–54",
    "55-64 years old": "55–64",
    "65 years or older": "65+",
    "Prefer not to say": "Prefer not to say",
}

AGE_ORDER = [
    "Under 18",
    "18–24",
    "25–34",
    "35–44",
    "45–54",
    "55–64",
    "65+",
    "Prefer not to say",
]

EDUCATION_ORDER = [
    "Primary / Elementary",
    "Secondary school",
    "Some college (no degree)",
    "Associate degree",
    "Bachelor's degree",
    "Master's / Engineering degree",
    "Doctorate / Prof. degree",
    "Other",
]

FREQUENCY_ORDER = [
    "Daily",
    "Weekly",
    "Monthly / Infrequent",
]

SENTIMENT_ORDER = [
    "Very favorable",
    "Favorable",
    "Neutral / Indifferent",
    "Unfavorable",
    "Very unfavorable",
]

COMPLEX_MAP = {
    "Very well at handling complex tasks": "Very well",
    "Good, but not great at handling complex tasks": "Good, not great",
    "Neither good or bad at handling complex tasks": "Neutral",
    "Bad at handling complex tasks": "Bad",
    "Very poor at handling complex tasks": "Very poor",
    "I don't use AI tools for complex tasks / I don't know": "Don't use / Don't know",
}

# Explicit documentation of 2025 <-> 2026 harmonization rules (displayed in UI & ARCHITECTURE.md)
HARMONIZATION_TABLE = pd.DataFrame(
    [
        {
            "Dimension": "AI adoption (uses_ai)",
            "2025 Column": "AISelect (single-choice with frequency)",
            "2026 Column": "AISelect (multi-select AI tool categories)",
            "Harmonization Rule & Caveats": (
                "2025: True if answer starts with 'Yes'. 2026: True if at least one AI tool category is selected "
                "(i.e., not strictly 'I don’t use AI tools'). Caveat: 2026 wording asks about 'your role at work' "
                "(which may slightly understate student non-work use); 96 respondents (0.55%) who selected both a tool "
                "and 'I don’t use AI tools' reported active usage frequency (95/96) and are classified as users."
            ),
        },
        {
            "Dimension": "AI usage frequency (ai_frequency)",
            "2025 Column": "AISelect (daily / weekly / monthly)",
            "2026 Column": "AIFreq_1 to AIFreq_4 (by tool family)",
            "Harmonization Rule & Caveats": (
                "2026: highest declared frequency across the 4 AI tool families (Daily > Weekly > Monthly / Infrequent), "
                "aligned with the 3 frequency bands reported by 2025 AI users."
            ),
        },
        {
            "Dimension": "Employment status (employment_group)",
            "2025 Column": "Employment",
            "2026 Column": "Employment",
            "Harmonization Rule & Caveats": (
                "Exact 1:1 mapping: all 6 response options are strictly identical between 2025 and 2026."
            ),
        },
        {
            "Dimension": "Age bracket (age_group)",
            "2025 Column": "Age",
            "2026 Column": "Age",
            "Harmonization Rule & Caveats": (
                "Identical brackets across 2025 and 2026; 'Under 18 years old' (n = 969) appears in 2026 only."
            ),
        },
        {
            "Dimension": "Education level (education_group)",
            "2025 Column": "EdLevel",
            "2026 Column": "Education",
            "Harmonization Rule & Caveats": (
                "Normalized typographic apostrophes (' vs ’) and grouped 'Other' variants into 8 ordered levels."
            ),
        },
        {
            "Dimension": "Developer role (role_raw)",
            "2025 Column": "DevType",
            "2026 Column": "Role",
            "Harmonization Rule & Caveats": (
                "Core roles are largely stable (Full-stack, Back-end, Front-end, AI/ML engineer, Student); "
                "detailed role reconciliation is handled in Axis 1."
            ),
        },
        {
            "Dimension": "AI learning in past year (learned_ai)",
            "2025 Column": "LearnCodeAI",
            "2026 Column": "LearnAI",
            "Harmonization Rule & Caveats": (
                "Binary flag (starts with 'Yes'): whether the respondent spent time learning AI tooling in the past year "
                "(explicitly covers both self-study and workplace learning in 2026: 'on your own or at work')."
            ),
        },
        {
            "Dimension": "AI sentiment (ai_sentiment)",
            "2025 Column": "AISent (Favorable / Indifferent / Unfavorable)",
            "2026 Column": "AISentiment (Somewhat favorable / Neutral / Somewhat unfavorable)",
            "Harmonization Rule & Caveats": (
                "Mapped to a shared 5-point ordinal scale (Very favorable to Very unfavorable); "
                "Unsure / Not sure kept separate."
            ),
        },
        {
            "Dimension": "Complex task handling (ai_complex)",
            "2025 Column": "AIComplex",
            "2026 Column": "AIComplex",
            "Harmonization Rule & Caveats": (
                "Response options are strictly identical between 2025 and 2026."
            ),
        },
    ]
)

# Curated columns to load from each CSV (fast load + covers Main Dashboard & all 5 Axes)
COLS_2025 = [
    "ResponseId",
    "MainBranch",
    "Age",
    "EdLevel",
    "Employment",
    "EmploymentAddl",
    "YearsCode",
    "WorkExp",
    "DevType",
    "Country",
    "LearnCode",
    "LearnCodeAI",
    "AILearnHow",
    "AISelect",
    "AISent",
    "AIAcc",
    "AIComplex",
    "AIFrustration",
    "AIAgents",
    "LanguageHaveWorkedWith",
    "AIModelsHaveWorkedWith",
]

COLS_2026 = [
    "ResponseId",
    "CodeMain",
    "Age",
    "Education",
    "Employment",
    "EmploymentAddl",
    "YearsCode",
    "WorkExp",
    "Role",
    "Country",
    "LearnCode",
    "LearnCodeHow",
    "LearnAI",
    "LearnAIHow",
    "CommunitySkills",
    "AISelect",
    "AIFreq_1",
    "AIFreq_2",
    "AIFreq_3",
    "AIFreq_4",
    "AIDaily",
    "AISentiment",
    "AITrust",
    "AIComplex",
    "AIWorkCurrentlyUse",
    "AIWorkExpectMore",
    "AIWorkNext",
    "Disruption",
    "AIAvoid",
    "AIUse",
    "AITry",
    "KnowledgeSourceAI",
    "AIImpact_1",
    "AIImpact_2",
    "AIImpact_3",
    "AIImpact_4",
    "AIImpact_5",
    "AIImpact_6",
    "AIImpact_7",
    "AISat_1",
    "AISat_2",
    "AISat_3",
    "AISat_4",
    "AISat_5",
    "AISat_6",
    "AISat_7",
    "AICodeAgentHaveWorkedWith",
    "LLMHaveWorkedWith",
    "LanguagesHaveWorkedWith",
    "LanguagesUsedAI",
]


def _normalize_education(series: pd.Series) -> pd.Categorical:
    """Harmonize EdLevel (2025) and Education (2026) into 8 ordered English categories."""
    cleaned = series.astype("string").str.replace("\u2019", "'", regex=False).str.strip()
    mapping = {
        "Primary/elementary school": "Primary / Elementary",
        "Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)": "Secondary school",
        "Some college/university study without earning a degree": "Some college (no degree)",
        "Associate degree (A.A., A.S., etc.)": "Associate degree",
        "Bachelor's degree (B.A., B.S., B.Eng., etc.)": "Bachelor's degree",
        "Master's degree (M.A., M.S., M.Eng., MBA, etc.)": "Master's / Engineering degree",
        "Professional degree (JD, MD, Ph.D, Ed.D, etc.)": "Doctorate / Prof. degree",
        "Other (please specify):": "Other",
        "Other, please specify": "Other",
        "Something else": "Other",
    }
    mapped = cleaned.map(mapping)
    return pd.Categorical(mapped, categories=EDUCATION_ORDER, ordered=True)


def _parse_years_code(series: pd.Series) -> pd.Series:
    """Convert YearsCode strings (including 2025 'Less than 1 year' / 'More than 50 years') to float."""
    s = series.astype("string").str.strip()
    s = s.replace({"Less than 1 year": "0.5", "More than 50 years": "51"})
    return pd.to_numeric(s, errors="coerce")


def _classify_region(country_series: pd.Series) -> pd.Series:
    """Assign each country to France, Europe (excl. France), North America, or Other regions."""
    def _map_country(val: object) -> str:
        if pd.isna(val) or str(val).strip() == "":
            return "Not specified"
        c = str(val).strip()
        if c == "France":
            return "France"
        if c in EUROPEAN_COUNTRIES:
            return "Europe (excl. France)"
        if c in NORTH_AMERICA_COUNTRIES:
            return "North America"
        return "Other regions"

    return country_series.map(_map_country)


def _normalize_sentiment(series: pd.Series) -> pd.Categorical:
    """Harmonize 2025 AISent and 2026 AISentiment onto a common 5-level ordinal scale."""
    mapping = {
        "Very favorable": "Very favorable",
        "Favorable": "Favorable",
        "Somewhat favorable": "Favorable",
        "Indifferent": "Neutral / Indifferent",
        "Neutral": "Neutral / Indifferent",
        "Unfavorable": "Unfavorable",
        "Somewhat unfavorable": "Unfavorable",
        "Very unfavorable": "Very unfavorable",
    }
    return pd.Categorical(series.map(mapping), categories=SENTIMENT_ORDER, ordered=True)


def _derive_2026_frequency(df26: pd.DataFrame, uses_ai: pd.Series) -> pd.Categorical:
    """Compute highest declared AI usage frequency across AIFreq_1..4 for 2026 AI users."""
    freq_cols = ["AIFreq_1", "AIFreq_2", "AIFreq_3", "AIFreq_4"]
    has_daily = df26[freq_cols].eq("Daily").any(axis=1)
    has_weekly = df26[freq_cols].eq("Weekly").any(axis=1)
    has_monthly = df26[freq_cols].eq("Monthly or Infrequent").any(axis=1)

    freq = np.select(
        [
            uses_ai.eq(True) & has_daily,
            uses_ai.eq(True) & has_weekly,
            uses_ai.eq(True) & has_monthly,
        ],
        FREQUENCY_ORDER,
        default=None,
    )
    return pd.Categorical(freq, categories=FREQUENCY_ORDER, ordered=True)


def _prepare_2025(path: Path) -> pd.DataFrame:
    """Load and harmonize the 2025 Stack Overflow Developer Survey."""
    available = set(pd.read_csv(path, nrows=0).columns)
    usecols = [c for c in COLS_2025 if c in available]
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)

    ai_sel = raw["AISelect"].astype("string")
    ai_answered = ai_sel.notna()
    uses_ai = pd.Series(pd.NA, index=raw.index, dtype="boolean")
    uses_ai.loc[ai_answered] = ai_sel.loc[ai_answered].str.startswith("Yes")

    freq_map_25 = {
        "Yes, I use AI tools daily": "Daily",
        "Yes, I use AI tools weekly": "Weekly",
        "Yes, I use AI tools monthly or infrequently": "Monthly / Infrequent",
    }
    ai_freq = pd.Categorical(ai_sel.map(freq_map_25), categories=FREQUENCY_ORDER, ordered=True)

    learn_raw = raw["LearnCodeAI"].astype("string") if "LearnCodeAI" in raw.columns else pd.Series(pd.NA, index=raw.index)
    learned_ai = pd.Series(pd.NA, index=raw.index, dtype="boolean")
    learn_valid = learn_raw.notna()
    learned_ai.loc[learn_valid] = learn_raw.loc[learn_valid].str.startswith("Yes")

    out = pd.DataFrame(
        {
            "SurveyYear": np.int16(2025),
            "ResponseId": raw["ResponseId"],
            "Country": raw["Country"].astype("string"),
            "Region": _classify_region(raw["Country"]),
            "employment_group": pd.Categorical(
                raw["Employment"].map(EMPLOYMENT_MAP).fillna("Prefer not to say"),
                categories=EMPLOYMENT_ORDER,
                ordered=True,
            ),
            "age_group": pd.Categorical(
                raw["Age"].map(AGE_MAP).fillna("Prefer not to say"),
                categories=AGE_ORDER,
                ordered=True,
            ),
            "education_group": _normalize_education(raw["EdLevel"]),
            "role_raw": raw["DevType"].astype("string"),
            "years_code": _parse_years_code(raw["YearsCode"]),
            "work_exp": pd.to_numeric(raw["WorkExp"], errors="coerce"),
            "ai_answered": ai_answered.astype(bool),
            "uses_ai": uses_ai,
            "ai_frequency": ai_freq,
            "ai_sentiment": _normalize_sentiment(raw["AISent"]),
            "ai_complex": raw["AIComplex"].map(COMPLEX_MAP),
            "learned_ai": learned_ai,
        }
    )
    return out


def _prepare_2026(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 2026 survey and return (harmonized_2026, enriched_2026)."""
    available = set(pd.read_csv(path, nrows=0).columns)
    usecols = [c for c in COLS_2026 if c in available]
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)

    ai_sel = raw["AISelect"].astype("string").str.strip()
    ai_answered = ai_sel.notna()
    # Strictly non-user iff the ONLY selected option is "I don’t use AI tools"
    only_no_ai = ai_sel.str.replace("\u2019", "'", regex=False).eq("I don't use AI tools")
    uses_ai = pd.Series(pd.NA, index=raw.index, dtype="boolean")
    uses_ai.loc[ai_answered] = ~only_no_ai.loc[ai_answered]

    ai_freq = _derive_2026_frequency(raw, uses_ai)

    learn_raw = raw["LearnAI"].astype("string") if "LearnAI" in raw.columns else pd.Series(pd.NA, index=raw.index)
    learned_ai = pd.Series(pd.NA, index=raw.index, dtype="boolean")
    learn_valid = learn_raw.notna()
    learned_ai.loc[learn_valid] = learn_raw.loc[learn_valid].str.startswith("Yes")

    harmonized = pd.DataFrame(
        {
            "SurveyYear": np.int16(2026),
            "ResponseId": raw["ResponseId"],
            "Country": raw["Country"].astype("string"),
            "Region": _classify_region(raw["Country"]),
            "employment_group": pd.Categorical(
                raw["Employment"].map(EMPLOYMENT_MAP).fillna("Prefer not to say"),
                categories=EMPLOYMENT_ORDER,
                ordered=True,
            ),
            "age_group": pd.Categorical(
                raw["Age"].map(AGE_MAP).fillna("Prefer not to say"),
                categories=AGE_ORDER,
                ordered=True,
            ),
            "education_group": _normalize_education(raw["Education"]),
            "role_raw": raw["Role"].astype("string"),
            "years_code": _parse_years_code(raw["YearsCode"]),
            "work_exp": pd.to_numeric(raw["WorkExp"], errors="coerce"),
            "ai_answered": ai_answered.astype(bool),
            "uses_ai": uses_ai,
            "ai_frequency": ai_freq,
            "ai_sentiment": _normalize_sentiment(raw["AISentiment"]),
            "ai_complex": raw["AIComplex"].map(COMPLEX_MAP),
            "learned_ai": learned_ai,
        }
    )

    # Enriched 2026 table keeps harmonized keys plus 2026-specific columns for Axes 2–5
    extra_cols = [
        c for c in usecols
        if c not in {"ResponseId", "Country", "Employment", "Age", "Education", "Role", "YearsCode", "WorkExp"}
    ]
    enriched = pd.concat([harmonized, raw[extra_cols].rename(columns={"AISelect": "AISelect_raw"})], axis=1)
    return harmonized, enriched


def load_surveys(
    path_2026: Path = DATA_2026_PUBLIC,
    path_2025: Path = DATA_2025_PUBLIC,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load harmonized 2025+2026 data and enriched 2026 data.

    Raises FileNotFoundError with actionable instructions if raw CSVs are missing.
    """
    missing = [p for p in (path_2026, path_2025) if not p.exists()]
    if missing:
        names = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing dataset files: {names}. "
            "Run `uv run python get_data.py` to download the 2025 and 2026 Stack Overflow surveys."
        )

    h25 = _prepare_2025(path_2025)
    h26, enriched_26 = _prepare_2026(path_2026)

    harmonized = pd.concat([h25, h26], ignore_index=True)
    # Restore ordered categoricals after concat
    harmonized["employment_group"] = pd.Categorical(
        harmonized["employment_group"], categories=EMPLOYMENT_ORDER, ordered=True
    )
    harmonized["age_group"] = pd.Categorical(
        harmonized["age_group"], categories=AGE_ORDER, ordered=True
    )
    harmonized["education_group"] = pd.Categorical(
        harmonized["education_group"], categories=EDUCATION_ORDER, ordered=True
    )
    harmonized["ai_frequency"] = pd.Categorical(
        harmonized["ai_frequency"], categories=FREQUENCY_ORDER, ordered=True
    )
    harmonized["ai_sentiment"] = pd.Categorical(
        harmonized["ai_sentiment"], categories=SENTIMENT_ORDER, ordered=True
    )
    return harmonized, enriched_26


def filter_respondents(
    df: pd.DataFrame,
    geo_scope: str = "Worldwide",
    countries: list[str] | None = None,
    employment_groups: list[str] | None = None,
    age_groups: list[str] | None = None,
) -> pd.DataFrame:
    """Filter survey respondents without mutating the source DataFrame."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    if geo_scope == "France only":
        mask &= df["Country"].eq("France").fillna(False)
    elif geo_scope == "Europe (excl. France)":
        mask &= df["Region"].eq("Europe (excl. France)")
    elif geo_scope == "Custom country selection":
        if countries:
            mask &= df["Country"].isin(countries)
    elif geo_scope != "Worldwide":
        raise ValueError(f"Unknown geo_scope: {geo_scope!r}")

    if employment_groups:
        mask &= df["employment_group"].isin(employment_groups)

    if age_groups:
        mask &= df["age_group"].isin(age_groups)

    return df.loc[mask].copy()


def _proportion_margin_of_error(rate: float | None, n: int) -> float | None:
    """Approximate 95% confidence margin of error (in proportion units) for a binomial rate."""
    if rate is None or n < 2:
        return None
    return float(1.96 * np.sqrt(max(rate * (1.0 - rate), 0.0) / n))


def compute_dashboard_kpis(df: pd.DataFrame) -> dict:
    """Compute headline KPIs for the Main Dashboard (2025 vs 2026)."""
    empty_result = {
        "n_total_2025": 0,
        "n_total_2026": 0,
        "n_ai_valid_2025": 0,
        "n_ai_valid_2026": 0,
        "adoption_2025": None,
        "adoption_2026": None,
        "adoption_delta_pp": None,
        "n_users_2025": 0,
        "n_users_2026": 0,
        "daily_share_2025": None,
        "daily_share_2026": None,
        "daily_delta_pp": None,
        "pro_adoption_2026": None,
        "n_pro_2026": 0,
        "student_adoption_2026": None,
        "n_student_2026": 0,
        "pro_minus_student_pp_2026": None,
        "learn_ai_rate_2026": None,
        "n_learn_ai_2026": 0,
        "me_adoption_2026": None,
    }
    if df.empty:
        return empty_result

    df25 = df[df["SurveyYear"] == 2025]
    df26 = df[df["SurveyYear"] == 2026]

    v25 = df25[df25["ai_answered"]]
    v26 = df26[df26["ai_answered"]]

    n_valid_25 = int(len(v25))
    n_valid_26 = int(len(v26))

    ad_25 = float(v25["uses_ai"].mean()) if n_valid_25 > 0 else None
    ad_26 = float(v26["uses_ai"].mean()) if n_valid_26 > 0 else None
    ad_delta = (ad_26 - ad_25) * 100.0 if (ad_25 is not None and ad_26 is not None) else None

    users_25 = v25[v25["uses_ai"].eq(True) & v25["ai_frequency"].notna()]
    users_26 = v26[v26["uses_ai"].eq(True) & v26["ai_frequency"].notna()]
    n_u25 = int(len(users_25))
    n_u26 = int(len(users_26))
    daily_25 = float(users_25["ai_frequency"].eq("Daily").mean()) if n_u25 > 0 else None
    daily_26 = float(users_26["ai_frequency"].eq("Daily").mean()) if n_u26 > 0 else None
    daily_delta = (
        (daily_26 - daily_25) * 100.0
        if (daily_25 is not None and daily_26 is not None)
        else None
    )

    pros_26 = v26[v26["employment_group"] == "Employed"]
    stud_26 = v26[v26["employment_group"] == "Student"]
    n_pro_26 = int(len(pros_26))
    n_stud_26 = int(len(stud_26))
    pro_ad_26 = float(pros_26["uses_ai"].mean()) if n_pro_26 > 0 else None
    stud_ad_26 = float(stud_26["uses_ai"].mean()) if n_stud_26 > 0 else None
    gap_pp = (
        (pro_ad_26 - stud_ad_26) * 100.0
        if (pro_ad_26 is not None and stud_ad_26 is not None)
        else None
    )

    learn_26 = df26[df26["learned_ai"].notna()]
    n_learn_26 = int(len(learn_26))
    learn_rate_26 = float(learn_26["learned_ai"].mean()) if n_learn_26 > 0 else None

    return {
        "n_total_2025": int(len(df25)),
        "n_total_2026": int(len(df26)),
        "n_ai_valid_2025": n_valid_25,
        "n_ai_valid_2026": n_valid_26,
        "adoption_2025": ad_25,
        "adoption_2026": ad_26,
        "adoption_delta_pp": ad_delta,
        "n_users_2025": n_u25,
        "n_users_2026": n_u26,
        "daily_share_2025": daily_25,
        "daily_share_2026": daily_26,
        "daily_delta_pp": daily_delta,
        "pro_adoption_2026": pro_ad_26,
        "n_pro_2026": n_pro_26,
        "student_adoption_2026": stud_ad_26,
        "n_student_2026": n_stud_26,
        "pro_minus_student_pp_2026": gap_pp,
        "learn_ai_rate_2026": learn_rate_26,
        "n_learn_ai_2026": n_learn_26,
        "me_adoption_2026": _proportion_margin_of_error(ad_26, n_valid_26),
    }


def adoption_by_status(
    df: pd.DataFrame,
    min_group_n: int = MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compare 2025 vs 2026 AI adoption rates overall and across main activity statuses.

    Returns one row per (segment, SurveyYear) with count, adoption rate, 95% ME, and low_sample flag.
    """
    segments = ["All selected respondents", *MAIN_STATUS_GROUPS]
    valid = df[df["ai_answered"]].copy()

    rows: list[dict] = []
    for seg in segments:
        seg_df = valid if seg == "All selected respondents" else valid[valid["employment_group"] == seg]
        for year in (2025, 2026):
            sub = seg_df[seg_df["SurveyYear"] == year]
            n = int(len(sub))
            rate = float(sub["uses_ai"].mean()) if n > 0 else np.nan
            me = _proportion_margin_of_error(None if np.isnan(rate) else rate, n)
            rows.append(
                {
                    "segment": seg,
                    "SurveyYear": year,
                    "n_respondents": n,
                    "adoption_rate": rate,
                    "margin_of_error": np.nan if me is None else me,
                    "low_sample": n < min_group_n,
                }
            )

    out = pd.DataFrame(rows)
    out["segment"] = pd.Categorical(out["segment"], categories=segments, ordered=True)
    return out


def frequency_distribution(
    df: pd.DataFrame,
    min_group_n: int = MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compute usage-frequency shares among AI users for 2025 and 2026."""
    users = df[df["ai_answered"] & df["uses_ai"].eq(True) & df["ai_frequency"].notna()].copy()

    rows: list[dict] = []
    for year in (2025, 2026):
        sub = users[users["SurveyYear"] == year]
        total = int(len(sub))
        for freq in FREQUENCY_ORDER:
            cnt = int((sub["ai_frequency"] == freq).sum()) if total > 0 else 0
            share = cnt / total if total > 0 else np.nan
            rows.append(
                {
                    "SurveyYear": year,
                    "ai_frequency": freq,
                    "n_users_in_band": cnt,
                    "n_users_year": total,
                    "share": share,
                    "low_sample": total < min_group_n,
                }
            )

    out = pd.DataFrame(rows)
    out["ai_frequency"] = pd.Categorical(out["ai_frequency"], categories=FREQUENCY_ORDER, ordered=True)
    return out


def build_scope_label(
    geo_scope: str,
    countries: list[str] | None = None,
    employment_groups: list[str] | None = None,
    age_groups: list[str] | None = None,
) -> str:
    """Build a concise human-readable description of the active population scope."""
    if geo_scope == "Custom country selection" and countries:
        geo_txt = ", ".join(countries[:3]) + (f" (+{len(countries) - 3})" if len(countries) > 3 else "")
    else:
        geo_txt = geo_scope

    parts = [geo_txt]
    if employment_groups:
        parts.append("statuses: " + ", ".join(employment_groups))
    else:
        parts.append("all statuses")

    if age_groups:
        parts.append("ages: " + ", ".join(age_groups))

    return " · ".join(parts)


def build_dashboard_claim_title(
    kpis: dict,
    geo_scope: str,
    min_group_n: int = MIN_GROUP_RESPONDENTS,
) -> str:
    """Generate a data-driven claim title strictly coherent with the active filters."""
    prefix = (
        "In France"
        if geo_scope == "France only"
        else ("Across Europe (excl. France)" if geo_scope == "Europe (excl. France)" else "Across this selection")
    )
    ad25 = kpis.get("adoption_2025")
    ad26 = kpis.get("adoption_2026")
    n25 = kpis.get("n_ai_valid_2025", 0)
    n26 = kpis.get("n_ai_valid_2026", 0)
    pro26 = kpis.get("pro_adoption_2026")
    stud26 = kpis.get("student_adoption_2026")
    n_pro26 = kpis.get("n_pro_2026", 0)
    n_stud26 = kpis.get("n_student_2026", 0)

    if (
        ad25 is not None
        and ad26 is not None
        and n25 >= min_group_n
        and n26 >= min_group_n
    ):
        delta = (ad26 - ad25) * 100.0
        if (
            pro26 is not None
            and stud26 is not None
            and n_pro26 >= min_group_n
            and n_stud26 >= min_group_n
            and (pro26 - stud26) * 100.0 >= 5.0
        ):
            trend = (
                f"reaches {ad26:.1%} in 2026 ({delta:+.1f} pp vs 2025)"
                if abs(delta) >= 1.0
                else f"holds at {ad26:.1%} in 2026"
            )
            return (
                f"{prefix}, AI adoption {trend} — "
                f"and employed professionals ({pro26:.0%}) now outpace students ({stud26:.0%})"
            )
        if delta >= 1.5:
            return f"{prefix}, AI adoption climbs from {ad25:.1%} (2025) to {ad26:.1%} (2026)"
        if delta <= -1.5:
            return f"{prefix}, reported AI adoption declines from {ad25:.1%} (2025) to {ad26:.1%} (2026)"
        return f"{prefix}, AI adoption stays steady between 2025 ({ad25:.1%}) and 2026 ({ad26:.1%})"

    if ad26 is not None and n26 >= min_group_n:
        return f"{prefix}, {ad26:.1%} of respondents use AI tools in 2026 (n = {n26:,})"

    return f"{prefix}: AI tool adoption (2025–2026)"


def build_frequency_claim_title(
    kpis: dict,
    min_group_n: int = MIN_GROUP_RESPONDENTS,
) -> str:
    """Generate a data-driven claim title for the AI usage frequency chart."""
    d25 = kpis.get("daily_share_2025")
    d26 = kpis.get("daily_share_2026")
    n25 = kpis.get("n_users_2025", 0)
    n26 = kpis.get("n_users_2026", 0)

    if d25 is not None and d26 is not None and n25 >= min_group_n and n26 >= min_group_n:
        diff = (d26 - d25) * 100.0
        if diff >= 3.0:
            return (
                f"Among AI users, daily usage jumps from {d25:.0%} (2025) "
                f"to {d26:.0%} (2026)"
            )
        if diff <= -3.0:
            return (
                f"Among AI users, daily usage drops from {d25:.0%} (2025) "
                f"to {d26:.0%} (2026)"
            )
        return (
            f"Among AI users, daily usage remains dominant "
            f"({d26:.0%} in 2026 vs {d25:.0%} in 2025)"
        )

    if d26 is not None and n26 >= min_group_n:
        return f"In 2026, {d26:.0%} of AI users rely on AI tools daily (n = {n26:,})"

    return "AI usage frequency distribution among AI users (2025 vs 2026)"
