# ARCHITECTURE.md — Stack Overflow 2025–2026 Analytics App

## 1. Features & Application Overview

This Streamlit decision-support application informs an **Academic Director of a French Computer Science / Engineering School** on *where and how to integrate generative and agentic AI into the curriculum*, based on the **Stack Overflow Developer Survey 2025 (`n = 49,191`) & 2026 (`n = 30,903`)**.

### Implemented Views & Interactive Features
- **Global Sidebar Controls:** Geographic scope (`Worldwide`, `France only`, `Europe (excl. France)`, `Custom country selection`), `Employment status`, `Age bracket`, single-click **Reset filters** button, and explicit voluntary-survey self-selection notice.
- **Tab 0 — Main Dashboard:** Central sponsor message, 4 headline KPIs, 2025 vs 2026 adoption by status, daily usage intensification, executive summary, underlying data table, and full 2025 ↔ 2026 harmonization documentation.
- **Tab 1 — Axis 1 (Profiles & Roles):** Metric toggle (adoption vs daily usage), age/experience (`YearsCode`)/status breakdown, harmonized 2025 → 2026 developer role & curriculum-track dumbbell, and education level breakdown highlighting Master's / Engineering (`Bac+5`).
- **Tab 2 — Axis 2 (France vs Europe):** Territorial benchmark preserving European & North American peers even when sidebar geography is narrowed, 2026 daily workday intensity (`AIDaily`), and workplace AI governance (`AIUse`).
- **Tab 3 — Axis 3 (Workflow & AI Agents):** 2026 software lifecycle current use vs expected growth (`AIWorkCurrentlyUse` / `AIWorkExpectMore`), perceived usefulness (`AIImpact_1..7`), coding agents (`AICodeAgentHaveWorkedWith`), LLM vendors (`LLMHaveWorkedWith`), and programming language AI attachment rates (`LanguagesUsedAI` / `LanguagesHaveWorkedWith`).
- **Tab 4 — Axis 4 (Trust & Risks):** Conditional trust (`AITrust`), 2025 → 2026 complex task capability (`AIComplex`) & sentiment (`AISent` ↔ `AISentiment`), costly AI mistakes (`Disruption`), Employed vs Student verification habits (`AIWorkNext`), source attribution (`KnowledgeSourceAI`), and avoidance reasons (`AIAvoid`).
- **Tab 5 — Axis 5 (Learning & Curriculum):** 2025 vs 2026 active AI learning (`LearnCodeAI` ↔ `LearnAI`), case-normalized learning channels & School gap (`LearnAIHow` vs `LearnCodeHow`), next-skill drivers (`CommunitySkills`), employer tooling strategy (`AITry`), and a synthesized 4-pillar Curriculum Integration Roadmap.

---

## 2. Repository Layout, Files & Functions

Strict boundary between **pure analytical logic** (zero Streamlit imports) and **presentation UI** (zero heavy pandas processing):

```text
.
├── app.py                              # Streamlit shell: page config, sidebar, cache, Tab 0 + routing to Tabs 1–5
├── logic.py                            # Shared core logic (0 Streamlit): loading, 2025↔2026 harmonization, filters, KPIs
├── get_data.py                         # Reproducible Git LFS downloader (media.githubusercontent.com)
├── requirements.txt / pyproject.toml   # Pinned Python dependencies (uv + Streamlit Cloud compatible)
├── exploration/
│   └── exploration_2025_2026.ipynb     # Executed exploratory notebook (data checks, harmonization tests, initial plots)
├── src/
│   ├── charts.py                       # Shared Matplotlib visual grammar (#BDBDBD / #C2410C / #1A2331)
│   ├── logic/
│   │   ├── axis_1.py                   # Profiles, YearsCode bands, DevType↔Role harmonization & curriculum tracks
│   │   ├── axis_2.py                   # Territorial benchmark, AIDaily intensity & AIUse governance
│   │   ├── axis_3.py                   # 2026 workflow tasks, AIImpact_1..7, coding agents, LLMs & language attachment
│   │   ├── axis_4.py                   # Conditional trust, AIComplex/sentiment, Disruption, AIWorkNext & AIAvoid
│   │   └── axis_5.py                   # LearnAI trend, LearnAIHow vs LearnCodeHow school gap, CommunitySkills, AITry
│   └── views/
│       └── axis_1.py .. axis_5.py      # Streamlit views (local controls, guardrails, Matplotlib charts, data tables)
├── data/                               # Never committed (.gitignore): downloaded into data/2025/ and data/2026/
├── ARCHITECTURE.md                     # Technical architecture, data flow, caching, session state & harmonization
├── DECISIONS.md                        # Statistical thresholds & design justifications
└── README.md                           # Fresh-clone runbook & deployment guide
```

### Key Functions by Module

| File | Core Functions & Responsibilities |
| --- | --- |
| `get_data.py` | `_is_valid_csv()` (detects empty/Git LFS pointer stubs), `download_file()` (atomic `.part` streaming download), `ensure_data()` (fetches missing 2025 & 2026 CSVs and schemas). |
| `logic.py` | `load_surveys()` (curated `usecols` read returning `(df_all, df_2026)`), `_prepare_2025()`, `_prepare_2026()`, `_derive_2026_frequency()`, `_normalize_education()`, `_parse_years_code()`, `_classify_region()`, `_normalize_sentiment()`, `filter_respondents()`, `compute_dashboard_kpis()`, `adoption_by_status()`, `frequency_distribution()`, `build_scope_label()`, `build_dashboard_claim_title()`, `build_frequency_claim_title()`. |
| `src/charts.py` | `declutter()`, `set_claim_title()`, `add_source_footer()`, plus shared palette constants (`GREY`, `GREY_DARK`, `ACCENT`, `ACCENT_SOFT`, `INK`, `MUTED`). |
| `app.py` | `get_survey_data()` (`@st.cache_data` wrapper with auto-download fallback), sidebar global filters & reset button, `plot_adoption_by_status()`, `plot_frequency_shift()`, and tab routing to `render_axis_1` .. `render_axis_5`. |
| `src/logic/axis_1.py` & `src/views/axis_1.py` | `enrich_axis1_frame()`, `filter_axis1_respondents()`, `metric_by_dimension()`, `role_ranking_comparison()`, `compute_axis1_kpis()`, claim title builders; `render_axis_1()`, `_plot_profile_comparison()`, `_plot_role_dumbbell()`, `_plot_education_comparison()`. |
| `src/logic/axis_2.py` & `src/views/axis_2.py` | `filter_benchmark_demographics()`, `region_trend_summary()`, `country_benchmark_table()`, `daily_intensity_comparison()`, `org_policy_comparison()`, `compute_axis2_kpis()`; `render_axis_2()`, `_plot_country_benchmark()`, `_plot_stacked_100()`. |
| `src/logic/axis_3.py` & `src/views/axis_3.py` | `filter_axis3_respondents()`, `workflow_tasks_table()`, `impact_usefulness_table()`, `multiselect_ranking()`, `language_ai_attachment_table()`, `compute_axis3_kpis()`; `render_axis_3()`, `_plot_workflow_tasks()`, `_plot_impact_stacked()`, `_plot_ecosystem_bars()`. |
| `src/logic/axis_4.py` & `src/views/axis_4.py` | `filter_axis4_respondents()`, `trust_distribution()`, `complex_comparison_25_26()`, `sentiment_comparison_25_26()`, `disruption_ranking()`, `verification_habits_table()`, `avoidance_distribution()`, `source_attribution_summary()`, `compute_axis4_kpis()`; `render_axis_4()`, `_plot_trust_bars()`, `_plot_yearly_distribution()`, `_plot_disruption_bars()`, `_plot_verification_habits()`, `_plot_avoidance_bars()`. |
| `src/logic/axis_5.py` & `src/views/axis_5.py` | `filter_axis5_respondents()`, `learning_trend_by_status()`, `learning_channels_comparison()`, `community_skills_ranking()`, `employer_ai_try_distribution()`, `compute_axis5_kpis()`, `CURRICULUM_ROADMAP`; `render_axis_5()`, `_plot_learning_trend()`, `_plot_learning_channels()`, `_plot_signals_bars()`. |

---

## 3. Data Flow Pipeline (mermaid.live)

```mermaid
flowchart TD
    LFS["StackExchange/Survey Git LFS Archive\n(media.githubusercontent.com)"] --> GD["get_data.py::ensure_data()\n(atomic download + LFS check)"]
    GD --> CSV["Local CSVs in data/2025 & data/2026\n(git-ignored)"]
    CSV --> LOAD["logic.py::load_surveys()\n(curated usecols + 2025↔2026 harmonization)"]
    LOAD --> CACHE["app.py::get_survey_data()\n(@st.cache_data -> df_all, df_2026)"]
    CACHE --> GFILT["Sidebar Global Filters\n(logic.filter_respondents -> .copy())"]
    GFILT --> TAB0["Tab 0: Main Dashboard\n(KPIs + 2 Matplotlib charts)"]
    GFILT --> TABS["Tabs 1–5: src/views/axis_1..5.py\n(Local filters + MIN_RESPONDENTS guardrail)"]
    TABS --> ALOGIC["src/logic/axis_1..5.py\n(pure pandas/NumPy aggregations + claim titles)"]
    ALOGIC --> PLOTS["src/charts.py + Matplotlib\n(decluttered figures + plt.close())"]
```

---

## 4. Caching, Session State & Guardrails

### Caching Strategy (`@st.cache_data`)
- Only `get_survey_data()` in `app.py` is decorated with `@st.cache_data`.
- `load_surveys()` reads only curated columns (`21` columns from 2025, `50` from 2026 instead of all `172`/`212`), keeping cold load around **~1.2 s** and peak process RSS around **~410 MB** (well within Streamlit Community Cloud's 1 GB limit).
- If local CSVs are missing (e.g., on a fresh cloud deployment), `get_survey_data()` invokes `get_data.ensure_data()` automatically before loading.
- **Immutability guarantee:** `filter_respondents()` and every `filter_axis*_respondents()` function return `.copy()` slices — the cached `df_all` and `df_2026` DataFrames are never mutated.
- **Figure memory cleanup:** every `st.pyplot(fig, width="stretch")` call is immediately followed by `plt.close(fig)`.

### Session State (`st.session_state`)
- `st.session_state.filters_version` (`int`, starts at `0`): appended to every global sidebar widget key (`geo_scope_{v}`, `countries_{v}`, `employment_{v}`, `age_{v}`) and every local Axis 1–5 widget key (`ax1_*_{v}` .. `ax5_*_{v}`). Clicking **Reset filters** increments `filters_version += 1` and calls `st.rerun()`, cleanly resetting all filters across all 6 tabs in one atomic rerun.
- `st.session_state.reruns` (`int`): tracks reruns in the sidebar caption to verify cache effectiveness.

### Statistical Guardrails & Bias Notice
1. **`MIN_RESPONDENTS = 50`:** caps worst-case 95% binomial margin of error at $\pm 13.9\text{ pp}$ ($1.96\sqrt{0.25/50}$) while preserving key French slices (e.g., French students in 2026: $n = 71$). Below 50 valid 2026 respondents, a tab displays `st.warning(...)` and returns early without rendering misleading figures.
2. **`MIN_GROUP_RESPONDENTS = 30`:** individual bars/dots below 30 respondents ($\text{ME}_{95\%} > \pm 17.9\text{ pp}$) are hatched/hollow, annotated with `⚠`, and flagged with a caution note.
3. **Self-selection bias:** explicitly disclosed in the sidebar, page subtitle, executive summaries, and every chart footer.

---

## 5. Explicit 2025 ↔ 2026 Harmonization Mapping

| Harmonized Field | 2025 Column | 2026 Column | Harmonization Rule & Caveats |
| --- | --- | --- | --- |
| `uses_ai` | `AISelect` (single-choice with frequency) | `AISelect` (multi-select AI tool categories) | **2025:** `True` if starting with `"Yes"`. **2026:** `True` if at least one AI tool category is checked (not strictly `"I don’t use AI tools"`, after normalizing curly apostrophes). **Edge case:** 96 respondents (0.55%) checked both a tool and `"I don’t use AI tools"`; 95/96 reported active frequency on `AIFreq_1..4` and are classified as users (`83.4%` vs `83.3%`). **Wording caveat:** 2026 `AISelect` mentions *"in your role at work"*, independently cross-checked via `LearnAI` (*"on your own or at work"*) in Axis 5. |
| `ai_frequency` | `AISelect` (`daily` / `weekly` / `monthly or infrequently`) | `AIFreq_1` to `AIFreq_4` | In 2026, takes the **highest declared frequency** across the 4 AI tool families (`Daily > Weekly > Monthly / Infrequent`) among AI users via `np.select`. |
| `employment_group` | `Employment` | `Employment` | Exact 1:1 mapping across all 6 identical options (`Employed`, `Freelance / Self-employed`, `Student`, `Not employed`, `Retired`, `Prefer not to say`). |
| `age_group` | `Age` | `Age` | Identical brackets (`18–24` through `65+`); `Under 18` (`n = 969`) is present in 2026 only. |
| `education_group` | `EdLevel` | `Education` | Normalizes curly vs straight apostrophes (`’` → `'`) and maps into 8 ordered `pd.Categorical` levels. |
| `role_raw` / `role_label` | `DevType` | `Role` | Harmonized in `src/logic/axis_1.py` (`ROLE_CLEAN_MAP` + `ROLE_FAMILY_MAP`): reconciles renamed labels (`Founder`, `UX/UI`, `Other`) and groups roles into 7 curriculum tracks; 2026-only roles omit 2025 baseline dots. |
| `years_code` | `YearsCode` (text incl. `"Less than 1 year"`) | `YearsCode` (numeric) | Converts `"Less than 1 year"` → `0.5` and `"More than 50 years"` → `51` before numeric parsing; binned into 5 ordered bands in Axis 1. |
| `learned_ai` | `LearnCodeAI` | `LearnAI` | Binary flag (`True` if starting with `"Yes"`). |
| `ai_sentiment` | `AISent` (`Favorable` / `Indifferent` / `Unfavorable`) | `AISentiment` (`Somewhat favorable` / `Neutral` / `Somewhat unfavorable`) | Mapped onto a shared 5-point ordered scale (`Very favorable` to `Very unfavorable`). |
| `ai_complex` | `AIComplex` | `AIComplex` | Identical options across 2025 and 2026 (`"Don't use / Don't know"` excluded from ordinal shares). |

---

## 6. Delivery Summary (All 6 Steps Implemented)

| Step | Tab | Owner / Branch | Scope | Status |
| --- | --- | --- | --- | --- |
| **Step 1** | **Tab 0 — Main Dashboard** | `main-lucas` | Common foundation (`get_data.py`, `logic.py`, `src/charts.py`, `app.py`), 2025 vs 2026 KPIs, adoption by status, daily usage shift, harmonization docs. | Implemented |
| **Step 2** | **Tab 1 — Axis 1: Profiles & Roles** | `axis-1-bastien` | Adoption & daily usage by age, `YearsCode`, degree, status, and harmonized roles/tracks (`src/logic/axis_1.py`, `src/views/axis_1.py`). | Implemented |
| **Step 3** | **Tab 2 — Axis 2: France vs Europe** | `axis-2-benjamin` | France vs European peers & North America, 2026 `AIDaily` intensity, and `AIUse` policies (`src/logic/axis_2.py`, `src/views/axis_2.py`). | Implemented |
| **Step 4** | **Tab 3 — Axis 3: Workflow & AI Agents** | `axis-3-raphael` | 2026 workflow tasks, `AIImpact_1..7` usefulness, coding agents, LLMs, and language AI attachment (`src/logic/axis_3.py`, `src/views/axis_3.py`). | Implemented |
| **Step 5** | **Tab 4 — Axis 4: Trust & Risks** | `axis-4-aaron` | `AITrust`, `AIComplex`/`AISentiment`, `Disruption`, `AIWorkNext` (Employed vs Students), `KnowledgeSourceAI`, and `AIAvoid` (`src/logic/axis_4.py`, `src/views/axis_4.py`). | Implemented |
| **Step 6** | **Tab 5 — Axis 5: Learning & Curriculum** | `axis-5-dorline` | `LearnCodeAI`↔`LearnAI` trend, `LearnAIHow` vs `LearnCodeHow` School gap, `CommunitySkills`, `AITry`, and 4-pillar Curriculum Roadmap (`src/logic/axis_5.py`, `src/views/axis_5.py`). | Implemented |
