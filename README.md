# Stack Overflow 2026 Analytics App — AI & Academic Curriculum

Interactive Streamlit decision-support application built on the **Stack Overflow Developer Survey 2025 & 2026** (ODbL license) for a **French market sponsor: the Academic Director of a Computer Science / Engineering School**.

**Core question:** *Is AI tool adoption among developers growing between 2025 and 2026, among which profiles, and where should AI be integrated into the curriculum?*

---

## Run from a Fresh Clone

Prerequisites: Python >= 3.11 (`.python-version` = `3.12`) and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Create the virtual environment and install pinned dependencies
uv sync

# 2. Download the 2025 and 2026 Stack Overflow datasets into data/ (via Git LFS media.githubusercontent.com)
uv run python get_data.py

# 3. Launch the Streamlit application
uv run streamlit run app.py
```

The application opens at `http://localhost:8501`.

> **Raw data are never committed:** `data/` is git-ignored (`.gitignore`). Running `get_data.py` reproduces the full local dataset from the official `StackExchange/Survey` Git LFS archive (`2026/survey_results_public.csv`, `2026/survey_results_schema.csv`, `2025/results.csv`, `2025/schema.csv`).

---

## Application Views (Main Dashboard + 5 Analytical Axes)

| Tab | Title | Key Questions & Data Covered |
| --- | --- | --- |
| **Tab 0** | **Main Dashboard** | Headline 2025 vs 2026 KPIs, adoption by status (Employed vs Freelance vs Student), daily usage intensification (`AISelect`, `AIFreq_1..4`), and explicit 2025 ↔ 2026 harmonization table. |
| **Tab 1** | **Axis 1: Profiles & Roles** | Seniority inversion across age brackets and `YearsCode`, Master's/Engineering benchmark (`EdLevel`/`Education`), and harmonized 2025 → 2026 role & curriculum-track rankings (`DevType`/`Role`). |
| **Tab 2** | **Axis 2: France vs Europe** | Territorial benchmark of France (`76.1%`, `n = 648`) vs European hubs & North America, 2026 daily workday intensity (`AIDaily`), and workplace AI policies (`AIUse`). |
| **Tab 3** | **Axis 3: Workflow & AI Agents** | Software lifecycle current use vs expected growth (`AIWorkCurrentlyUse`, `AIWorkExpectMore`), perceived usefulness (`AIImpact_1..7`), coding agents (`AICodeAgentHaveWorkedWith`), LLM vendors (`LLMHaveWorkedWith`), and language AI attachment (`LanguagesUsedAI` / `LanguagesHaveWorkedWith`). |
| **Tab 4** | **Axis 4: Trust & Risks** | Conditional verification trust (`AITrust`), 2025 → 2026 complex-task capability (`AIComplex`) & sentiment (`AISent`/`AISentiment`), costly AI mistakes (`Disruption`), Employed vs Student verification habits (`AIWorkNext`), source attribution (`KnowledgeSourceAI`), and avoidance reasons (`AIAvoid`). |
| **Tab 5** | **Axis 5: Learning & Curriculum** | 2025 vs 2026 AI learning gap (`LearnCodeAI`/`LearnAI`), School/University gap (`LearnAIHow` vs `LearnCodeHow`), skill-choice drivers (`CommunitySkills`), employer AI tooling strategy (`AITry`), and synthesized 4-pillar Curriculum Integration Roadmap. |

---

## Repository Structure

| Path | Role |
| --- | --- |
| `app.py` | Streamlit interface shell: page config, sidebar global filters, `@st.cache_data` loader, Tab 0, and routing to Tabs 1–5 |
| `logic.py` | Shared core logic (pure Python/pandas, **zero Streamlit imports**): 2025 & 2026 loading, harmonization, filtering, KPIs, and guardrails |
| `get_data.py` | Reproducible downloader for the 2025 & 2026 Stack Overflow archives via `media.githubusercontent.com` |
| `src/charts.py` | Shared Matplotlib styling helpers (grey `#BDBDBD` / accent `#C2410C` / ink `#1A2331`, claim titles, decluttering, source footers) |
| `src/logic/axis_1.py` .. `axis_5.py` | Pure analysis modules for Axes 1–5 (**zero Streamlit imports**) |
| `src/views/axis_1.py` .. `axis_5.py` | Streamlit view modules for Axes 1–5 (UI controls, guardrails, and Matplotlib rendering only) |
| `exploration/exploration_2025_2026.ipynb` | Executed exploratory notebook inspecting 2025 & 2026 schemas, harmonization edge cases, and initial plots |
| `requirements.txt` | Pinned dependencies for one-click cloud deployment (Streamlit Community Cloud) |
| `ARCHITECTURE.md` | Technical architecture: features, files & functions, data flow, cache & session state, and 2025 ↔ 2026 harmonization |
| `DECISIONS.md` | Methodological choices (population, `MIN_RESPONDENTS = 50` / `MIN_GROUP_RESPONDENTS = 30` thresholds, filters, visual design) |
| `data/` | Local raw datasets (never committed) |

---

## Methodological Precautions

- **Voluntary online survey:** Data come from the *Stack Overflow Developer Survey 2025 & 2026* (ODbL). Respondents self-select; all results describe survey respondents and are never generalized as representative of all developers worldwide or in France.
- **Explicit populations & small-sample guardrails:** Every KPI and chart displays the active scope, year(s), and exact respondent count (`n`). Selections below `MIN_RESPONDENTS = 50` display a warning and suppress chart rendering; individual bars/groups below `MIN_GROUP_RESPONDENTS = 30` are hatched and flagged (`⚠`).
- **2025 ↔ 2026 harmonization:** Question wording and option changes (notably `AISelect`, `AIFreq_1..4`, `EdLevel`/`Education`, `DevType`/`Role`, `AISent`/`AISentiment`) are explicitly mapped and documented in `logic.py`, `ARCHITECTURE.md`, and inside the app.

---

## Application preview 

### Screenshot 1 : Main dashboard 

![main_dashboard](./app_preview/main_dashboard.png)

### Screenshot 2 : Axis-3

![axis_3](./app_preview/axis-3.png)

---

## Link for deployed app 

https://ing4-inter-grp1-dataviz-project-lucas-aaron-raphael-bastien-do.streamlit.app/