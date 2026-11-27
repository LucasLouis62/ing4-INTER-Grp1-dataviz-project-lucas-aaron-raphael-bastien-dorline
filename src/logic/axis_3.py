"""Axis 3 analysis logic — 2026 Workflow Tasks, Perceived Usefulness, Coding Agents, LLMs & Languages.

Strict separation rule: pure Python / NumPy / Pandas only — NEVER import Streamlit here.
All calculations consume the enriched 2026 DataFrame from `logic.load_surveys()`
without mutating input DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import logic
from src.logic import axis_1 as ax1

INTENSITY_ALL = "All 2026 respondents"
INTENSITY_DAILY = "Daily AI users only"
INTENSITY_NON_DAILY = "Weekly / Monthly AI users"
INTENSITY_OPTIONS = [INTENSITY_ALL, INTENSITY_DAILY, INTENSITY_NON_DAILY]

ECO_AGENTS = "Coding Agents"
ECO_LLMS = "LLM Vendors"
ECO_LANGUAGES = "Languages (AI Attachment Rate)"
ECOSYSTEM_VIEWS = [ECO_AGENTS, ECO_LLMS, ECO_LANGUAGES]

# Exact verified sub-question labels from data/2026/survey_results_schema.csv
AI_IMPACT_ITEMS: dict[str, str] = {
    "AIImpact_1": "Design",
    "AIImpact_2": "Implementation",
    "AIImpact_3": "Review",
    "AIImpact_4": "Debugging & refactoring",
    "AIImpact_5": "Documentation",
    "AIImpact_6": "Architecture exploration",
    "AIImpact_7": "Communication",
}

AI_IMPACT_VALUE_MAP: dict[str, str] = {
    "Very useful": "Very useful",
    "Useful": "Useful",
    "No strong opinion": "No strong opinion",
    "More impractical than useful, not useful": "Impractical / Not useful",
}

AI_IMPACT_SCALE_ORDER = [
    "Very useful",
    "Useful",
    "No strong opinion",
    "Impractical / Not useful",
]

# Concise readable labels for the 2026 AIWork matrix options (preserving original meaning)
WORKFLOW_SHORT_LABELS: dict[str, str] = {
    "Generating code in a familiar area": "Generating code (familiar area)",
    "Debugging, troubleshooting, or refactoring code": "Debugging & refactoring",
    "Answering straightforward technical questions": "Straightforward tech Q&A",
    "Writing or improving tests": "Writing / improving tests",
    "Generating code in an unfamiliar area": "Generating code (unfamiliar area)",
    "Writing documentation, comments, or knowledge base content": "Writing docs & comments",
    "Answering complex or ambiguous technical questions": "Complex / ambiguous tech Q&A",
    "Understanding or onboarding to a new codebase": "Onboarding to a new codebase",
    "Searching, summarizing, or interpreting internal knowledge": "Searching internal knowledge",
    "Architecture or technical design exploration": "Architecture & design exploration",
    "Analyzing data, logs, metrics, or query results": "Analyzing data, logs & queries",
    "Reviewing code, pull requests, or design decisions": "Code & PR review",
    "Finding or fixing security issues": "Finding / fixing security issues",
    "Product, UX, or visual design": "Product, UX & visual design",
    "Creating or configuring development/test environments": "Dev / test environment setup",
    "Writing tickets, requirements, plans, or project updates": "Tickets, specs & project plans",
}


def filter_axis3_respondents(
    df_2026_filtered: pd.DataFrame,
    role_families: list[str] | None = None,
    intensity_filter: str = INTENSITY_ALL,
) -> pd.DataFrame:
    """Apply Axis 3 local filters (curriculum track & usage intensity) without mutating input."""
    if df_2026_filtered.empty:
        return df_2026_filtered.copy()

    out = ax1.enrich_axis1_frame(df_2026_filtered)
    mask = pd.Series(True, index=out.index)

    if role_families:
        mask &= out["role_family"].isin(role_families)

    if intensity_filter == INTENSITY_DAILY:
        mask &= out["uses_ai"].eq(True) & out["ai_frequency"].eq("Daily")
    elif intensity_filter == INTENSITY_NON_DAILY:
        mask &= out["uses_ai"].eq(True) & out["ai_frequency"].isin(["Weekly", "Monthly / Infrequent"])
    elif intensity_filter != INTENSITY_ALL:
        raise ValueError(f"Unknown intensity_filter: {intensity_filter!r}")

    return out.loc[mask].copy()


def build_axis3_scope_label(
    base_scope_label: str,
    role_families: list[str] | None = None,
    intensity_filter: str = INTENSITY_ALL,
) -> str:
    """Append Axis 3 local filters to the global scope description."""
    parts = [base_scope_label]
    if role_families:
        parts.append(
            "tracks: "
            + ", ".join(role_families[:2])
            + (f" (+{len(role_families) - 2})" if len(role_families) > 2 else "")
        )
    if intensity_filter != INTENSITY_ALL:
        parts.append(intensity_filter.lower())
    return " · ".join(parts)


def _explode_multiselect_counts(series: pd.Series) -> tuple[pd.Series, int]:
    """Split semicolon-separated multi-select answers and return (value_counts, n_valid_respondents)."""
    valid = series.dropna().astype("string").str.strip()
    valid = valid[valid != ""]
    n_valid = int(len(valid))
    if n_valid == 0:
        return pd.Series(dtype="int64"), 0
    exploded = valid.str.split(";").explode().str.strip()
    exploded = exploded[exploded != ""]
    return exploded.value_counts(), n_valid


def workflow_tasks_table(
    df: pd.DataFrame,
    top_n: int = 16,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int, int]:
    """Compare 2026 `AIWorkCurrentlyUse` vs `AIWorkExpectMore` across software lifecycle tasks."""
    expected_cols = [
        "task_raw",
        "task",
        "current_count",
        "current_rate",
        "expect_more_count",
        "expect_more_rate",
        "me_current",
        "low_sample",
    ]
    cur_counts, n_cur = _explode_multiselect_counts(df["AIWorkCurrentlyUse"]) if not df.empty else (pd.Series(dtype="int64"), 0)
    exp_counts, n_exp = _explode_multiselect_counts(df["AIWorkExpectMore"]) if not df.empty else (pd.Series(dtype="int64"), 0)

    if n_cur == 0 and n_exp == 0:
        return pd.DataFrame(columns=expected_cols), 0, 0

    all_tasks = list(dict.fromkeys(list(cur_counts.index) + list(exp_counts.index)))
    rows: list[dict] = []
    for raw_t in all_tasks:
        c_cnt = int(cur_counts.get(raw_t, 0))
        e_cnt = int(exp_counts.get(raw_t, 0))
        c_rate = c_cnt / n_cur if n_cur > 0 else np.nan
        e_rate = e_cnt / n_exp if n_exp > 0 else np.nan
        me = logic._proportion_margin_of_error(None if np.isnan(c_rate) else c_rate, n_cur)
        rows.append(
            {
                "task_raw": raw_t,
                "task": WORKFLOW_SHORT_LABELS.get(raw_t, raw_t),
                "current_count": c_cnt,
                "current_rate": c_rate,
                "expect_more_count": e_cnt,
                "expect_more_rate": e_rate,
                "me_current": np.nan if me is None else me,
                "low_sample": n_cur < min_group_n,
            }
        )

    out = pd.DataFrame(rows, columns=expected_cols)
    out = out.sort_values(by=["current_rate", "expect_more_rate"], ascending=[False, False]).head(top_n).reset_index(drop=True)
    return out, n_cur, n_exp


def impact_usefulness_table(
    df: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> pd.DataFrame:
    """Compute 2026 perceived usefulness distributions across `AIImpact_1..7` (excl. 'Not applicable')."""
    expected_cols = [
        "column",
        "activity",
        "n_applicable",
        "n_not_applicable",
        *AI_IMPACT_SCALE_ORDER,
        "useful_share",
        "impractical_share",
        "low_sample",
    ]
    if df.empty:
        return pd.DataFrame(columns=expected_cols)

    rows: list[dict] = []
    for col, label in AI_IMPACT_ITEMS.items():
        if col not in df.columns:
            continue
        non_null = df[col].dropna()
        n_na = int((non_null == "Not applicable").sum())
        mapped = non_null.map(AI_IMPACT_VALUE_MAP).dropna()
        n_app = int(len(mapped))
        if n_app == 0:
            continue
        counts = mapped.value_counts()
        row: dict = {
            "column": col,
            "activity": label,
            "n_applicable": n_app,
            "n_not_applicable": n_na,
            "low_sample": n_app < min_group_n,
        }
        for level in AI_IMPACT_SCALE_ORDER:
            row[level] = int(counts.get(level, 0)) / n_app
        row["useful_share"] = row["Very useful"] + row["Useful"]
        row["impractical_share"] = row["Impractical / Not useful"]
        rows.append(row)

    out = pd.DataFrame(rows, columns=expected_cols)
    if not out.empty:
        out = out.sort_values(by=["useful_share", "Very useful"], ascending=[False, False]).reset_index(drop=True)
    return out


def multiselect_ranking(
    df: pd.DataFrame,
    col: str,
    top_n: int = 12,
    exclude_other: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Rank items from a 2026 semicolon-separated multi-select column (Agents or LLM vendors)."""
    expected_cols = ["item", "count", "share", "me_95"]
    if df.empty or col not in df.columns:
        return pd.DataFrame(columns=expected_cols), 0

    counts, n_valid = _explode_multiselect_counts(df[col])
    if n_valid == 0:
        return pd.DataFrame(columns=expected_cols), 0

    if exclude_other:
        counts = counts[~counts.index.isin({"Other, please specify", "Other"})]

    top = counts.head(top_n)
    rows: list[dict] = []
    for item, cnt in top.items():
        share = int(cnt) / n_valid
        me = logic._proportion_margin_of_error(share, n_valid)
        rows.append(
            {
                "item": str(item),
                "count": int(cnt),
                "share": share,
                "me_95": np.nan if me is None else me,
            }
        )
    return pd.DataFrame(rows, columns=expected_cols), n_valid


def language_ai_attachment_table(
    df: pd.DataFrame,
    top_n: int = 14,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> tuple[pd.DataFrame, int]:
    """Compute AI attachment rate (% of a language's developers using AI with it) in 2026."""
    expected_cols = [
        "language",
        "n_worked",
        "n_used_ai",
        "ai_attachment_rate",
        "overall_ai_share",
        "me_attachment",
        "low_sample",
    ]
    if df.empty:
        return pd.DataFrame(columns=expected_cols), 0

    both = df[df["LanguagesHaveWorkedWith"].notna() & df["LanguagesUsedAI"].notna()]
    n_both = int(len(both))
    if n_both == 0:
        return pd.DataFrame(columns=expected_cols), 0

    worked_counts, _ = _explode_multiselect_counts(both["LanguagesHaveWorkedWith"])
    used_ai_counts, _ = _explode_multiselect_counts(both["LanguagesUsedAI"])
    worked_counts = worked_counts[~worked_counts.index.isin({"Other, please specify", "Other"})]

    reliable = worked_counts[worked_counts >= min_group_n]
    chosen = reliable.head(top_n).index.tolist() if len(reliable) >= 4 else worked_counts.head(top_n).index.tolist()

    rows: list[dict] = []
    for lang in chosen:
        nw = int(worked_counts.get(lang, 0))
        na = min(int(used_ai_counts.get(lang, 0)), nw)
        att = na / nw if nw > 0 else np.nan
        me = logic._proportion_margin_of_error(None if np.isnan(att) else att, nw)
        rows.append(
            {
                "language": str(lang),
                "n_worked": nw,
                "n_used_ai": na,
                "ai_attachment_rate": att,
                "overall_ai_share": na / n_both,
                "me_attachment": np.nan if me is None else me,
                "low_sample": nw < min_group_n,
            }
        )

    out = pd.DataFrame(rows, columns=expected_cols)
    if not out.empty:
        out = out.sort_values(by=["ai_attachment_rate", "n_worked"], ascending=[False, False]).reset_index(drop=True)
    return out, n_both


def compute_axis3_kpis(
    df: pd.DataFrame,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> dict:
    """Compute headline 2026 KPIs for Axis 3 (workflow sample, top tasks, top impact, top agent)."""
    wf_df, n_cur, n_exp = workflow_tasks_table(df, top_n=16, min_group_n=min_group_n)
    imp_df = impact_usefulness_table(df, min_group_n=min_group_n)
    agents_df, n_agents = multiselect_ranking(df, "AICodeAgentHaveWorkedWith", top_n=10)
    llms_df, n_llms = multiselect_ranking(df, "LLMHaveWorkedWith", top_n=10)

    top_cur_task = str(wf_df.iloc[0]["task"]) if not wf_df.empty else None
    top_cur_rate = float(wf_df.iloc[0]["current_rate"]) if not wf_df.empty else None

    if not wf_df.empty and wf_df["expect_more_rate"].notna().any():
        exp_row = wf_df.loc[wf_df["expect_more_rate"].idxmax()]
        top_exp_task = str(exp_row["task"])
        top_exp_rate = float(exp_row["expect_more_rate"])
    else:
        top_exp_task, top_exp_rate = None, None

    rel_imp = imp_df[~imp_df["low_sample"]] if not imp_df.empty else pd.DataFrame()
    top_imp_name = str(rel_imp.iloc[0]["activity"]) if not rel_imp.empty else None
    top_imp_rate = float(rel_imp.iloc[0]["useful_share"]) if not rel_imp.empty else None
    top_imp_n = int(rel_imp.iloc[0]["n_applicable"]) if not rel_imp.empty else 0

    top_agent_name = str(agents_df.iloc[0]["item"]) if not agents_df.empty else None
    top_agent_rate = float(agents_df.iloc[0]["share"]) if not agents_df.empty else None

    # Average number of distinct coding agents tried by respondents answering AICodeAgentHaveWorkedWith
    avg_agents: float | None = None
    if not df.empty and "AICodeAgentHaveWorkedWith" in df.columns:
        valid_ag = df["AICodeAgentHaveWorkedWith"].dropna().astype("string").str.strip()
        valid_ag = valid_ag[valid_ag != ""]
        if len(valid_ag) > 0:
            avg_agents = float(valid_ag.str.count(";").add(1).mean())

    top_llm_name = str(llms_df.iloc[0]["item"]) if not llms_df.empty else None
    top_llm_rate = float(llms_df.iloc[0]["share"]) if not llms_df.empty else None

    return {
        "n_workflow_valid": n_cur,
        "n_expect_more_valid": n_exp,
        "n_agents_valid": n_agents,
        "n_llms_valid": n_llms,
        "top_cur_task": top_cur_task,
        "top_cur_rate": top_cur_rate,
        "top_exp_task": top_exp_task,
        "top_exp_rate": top_exp_rate,
        "top_imp_name": top_imp_name,
        "top_imp_rate": top_imp_rate,
        "top_imp_n": top_imp_n,
        "top_agent_name": top_agent_name,
        "top_agent_rate": top_agent_rate,
        "avg_agents_used": avg_agents,
        "top_llm_name": top_llm_name,
        "top_llm_rate": top_llm_rate,
    }


def build_workflow_claim_title(wf_df: pd.DataFrame, n_cur: int) -> str:
    """Build a truthful claim title for Figure 1 (Current vs Expected-More workflow tasks)."""
    if wf_df.empty or n_cur == 0:
        return "AI integration across software workflow tasks (2026)"
    top_cur = wf_df.iloc[0]
    exp_valid = wf_df[wf_df["expect_more_rate"].notna()]
    if not exp_valid.empty:
        top_exp = exp_valid.loc[exp_valid["expect_more_rate"].idxmax()]
        if str(top_exp["task"]) != str(top_cur["task"]):
            return (
                f"{top_cur['task']} leads current AI use ({top_cur['current_rate']:.0%}), "
                f"while {top_exp['task'].lower()} tops expected growth ({top_exp['expect_more_rate']:.0%})"
            )
    return f"{top_cur['task']} leads current AI workflow integration at {top_cur['current_rate']:.0%} (2026)"


def build_impact_claim_title(imp_df: pd.DataFrame, min_group_n: int = logic.MIN_GROUP_RESPONDENTS) -> str:
    """Build a truthful claim title for Figure 2 (AIImpact usefulness ratings)."""
    rel = imp_df[imp_df["n_applicable"] >= min_group_n] if not imp_df.empty else pd.DataFrame()
    if len(rel) >= 2:
        top_r = rel.iloc[0]
        bot_r = rel.iloc[-1]
        return (
            f"AI proves most useful for {top_r['activity'].lower()} ({top_r['useful_share']:.0%}) "
            f"and least useful for {bot_r['activity'].lower()} ({bot_r['useful_share']:.0%})"
        )
    if len(rel) == 1:
        r = rel.iloc[0]
        return f"{r['activity']} achieves {r['useful_share']:.0%} perceived AI usefulness in 2026"
    return "Perceived usefulness of AI tools across engineering activities (2026)"


def build_ecosystem_claim_title(
    eco_df: pd.DataFrame,
    view_name: str,
    n_valid: int,
    min_group_n: int = logic.MIN_GROUP_RESPONDENTS,
) -> str:
    """Build a truthful claim title for Figure 3 (Coding Agents / LLM Vendors / Languages)."""
    if eco_df.empty or n_valid == 0:
        return f"2026 AI ecosystem: {view_name}"

    if view_name == ECO_AGENTS:
        if len(eco_df) >= 2:
            r1, r2 = eco_df.iloc[0], eco_df.iloc[1]
            return f"{r1['item']} ({r1['share']:.0%}) and {r2['item']} ({r2['share']:.0%}) lead 2026 coding agent adoption"
        r1 = eco_df.iloc[0]
        return f"{r1['item']} leads 2026 coding agent usage at {r1['share']:.0%}"

    if view_name == ECO_LLMS:
        if len(eco_df) >= 2:
            r1, r2 = eco_df.iloc[0], eco_df.iloc[1]
            return f"{r1['item']} ({r1['share']:.0%}) and {r2['item']} ({r2['share']:.0%}) dominate 2026 LLM vendor usage"
        r1 = eco_df.iloc[0]
        return f"{r1['item']} leads 2026 LLM vendor adoption at {r1['share']:.0%}"

    # Languages (AI attachment rate)
    rel = eco_df[eco_df["n_worked"] >= min_group_n]
    if len(rel) >= 2:
        top_l, bot_l = rel.iloc[0], rel.iloc[-1]
        return (
            f"AI attachment peaks in {top_l['language']} ({top_l['ai_attachment_rate']:.0%}) "
            f"vs {bot_l['ai_attachment_rate']:.0%} in {bot_l['language']}"
        )
    return "Share of language users leveraging AI tools for that language (2026)"
