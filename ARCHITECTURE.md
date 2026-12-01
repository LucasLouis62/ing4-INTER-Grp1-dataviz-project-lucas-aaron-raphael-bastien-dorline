# ARCHITECTURE.md — Stack Overflow 2026 Analytics App

## 1. Overview & Strict Logic / UI Separation

The application enforces a strict boundary between **analytical computation** and **presentation**:

```text
.
├── app.py                   # Streamlit shell: page config, sidebar, cache, Tab 0 + routing to Tabs 1–5
├── logic.py                 # Shared core logic (pure Python/pandas, 0 Streamlit): loading, 2025↔2026 harmonization, filters, KPIs
├── get_data.py              # Reproducible downloader (Git LFS via media.githubusercontent.com)
├── src/
│   ├── charts.py            # Shared Matplotlib helpers (#BDBDBD / #C2410C / #1A2331, declutter, claim titles, source footers)
│   ├── logic/               # Pure axis logic (axis_1.py .. axis_5.py) — NO Streamlit imports
│   └── views/               # Streamlit axis views (axis_1.py .. axis_5.py) — NO heavy pandas logic
├── data/                    # Never committed (.gitignore): 2025/ and 2026/
├── ARCHITECTURE.md
├── DECISIONS.md
└── README.md
```

### Non-Negotiable Architecture Rules
1. **Zero Streamlit in logic modules:** `logic.py` and `src/logic/*.py` never import `streamlit` and are directly testable from the CLI (`uv run python -c "..."`).
2. **Caching & state management:** only `get_survey_data()` in `app.py` is decorated with `@st.cache_data`. Filters use `st.session_state` with versioned keys (`filters_version`) for clean resets without mutating cached DataFrames.
3. **Explicit population everywhere:** every KPI and chart displays the active scope, survey year(s), and exact respondent count (`n = ...`).
4. **Small-sample guardrails:**
   - `MIN_RESPONDENTS = 50`: below 50 valid respondents in 2026, a `st.warning` blocks chart rendering (worst-case 95% binomial margin of error $\approx \pm 13.9\text{ pp}$). This threshold preserves key French slices (e.g., French students in 2026: $n = 71$) while preventing misleading noise.
   - `MIN_GROUP_RESPONDENTS = 30`: individual bars/cells below 30 respondents ($\text{ME}_{95\%} > \pm 17.9\text{ pp}$) are visually hatched, annotated with `⚠`, and flagged with an info notice.
5. **Self-selection bias:** explicitly highlighted in the sidebar, header, executive summary, and chart source footers.

---

## 2. Data Sources & 2025 ↔ 2026 Harmonization

Official CSV files are fetched by `get_data.py` from `https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/`:
- **2026:** `2026/survey_results_public.csv` (`30,903` respondents, `212` columns; `17,464` valid `AISelect` answers; `794` respondents in France including `648` valid `AISelect`).
- **2025:** `2025/results.csv` (`49,191` respondents, `172` columns; `33,720` valid `AISelect` answers; `1,409` respondents in France including `1,357` valid `AISelect`).

### Explicit 2025 ↔ 2026 Mapping (Implemented in `logic.py`)

| Harmonized Field | 2025 Column | 2026 Column | Harmonization Rule & Caveats |
| --- | --- | --- | --- |
| `uses_ai` | `AISelect` (single-choice with frequency) | `AISelect` (multi-select AI tool categories) | **2025:** `True` if starting with `"Yes"`. **2026:** `True` if at least one AI tool category is checked (not strictly `"I don’t use AI tools"`). **Documented edge cases:** 96 respondents (0.55%) checked both an AI tool and `"I don’t use AI tools"`; 95/96 reported active frequency on `AIFreq_1..4` and are classified as users (`83.4%` vs `83.3%` if excluded). Also note that 2026 `AISelect` references *"in your role at work"*, which may slightly lower student reporting — independently cross-checked via `LearnAI` (*"on your own or at work"*). |
| `ai_frequency` | `AISelect` (`daily` / `weekly` / `monthly or infrequently`) | `AIFreq_1` to `AIFreq_4` | In 2026, takes the **highest declared frequency** across the 4 AI tool families (`Daily` > `Weekly` > `Monthly / Infrequent`) among AI users. |
| `employment_group` | `Employment` | `Employment` | Exact 1:1 mapping across all 6 identical options (`Employed`, `Freelance / Self-employed`, `Student`, `Not employed`, `Retired`, `Prefer not to say`). |
| `age_group` | `Age` | `Age` | Identical brackets (`18–24` through `65+`); `Under 18` (`n = 969`) is present in 2026 only. |
| `education_group` | `EdLevel` | `Education` | Normalizes curly vs straight apostrophes (`’` → `'`) and maps to 8 ordered levels. |
| `role_raw` | `DevType` | `Role` | Harmonized in `src/logic/axis_1.py` (`ROLE_CLEAN_MAP` + `ROLE_FAMILY_MAP`): reconciles renamed labels (`Founder`, `UX/UI`, `Other`) and groups roles into 7 curriculum tracks; 2026-only roles omit 2025 baseline markers. |
| `learned_ai` | `LearnCodeAI` | `LearnAI` | Binary indicator (`True` if starting with `"Yes"`). |
| `ai_sentiment` | `AISent` | `AISentiment` | Mapped onto a shared 5-point ordinal scale (`Very favorable` to `Very unfavorable`). |
| `ai_complex` | `AIComplex` | `AIComplex` | Identical options across 2025 and 2026. |

---

## 3. Incremental 6-Step Delivery Plan (Foundation + 5 Axes)

| Step | Tab | Git Branch | Scope & Sponsor Question | Status |
| --- | --- | --- | --- | --- |
| **Step 1** | **Tab 0 — Main Dashboard** | `main-lucas` | Common foundation (`get_data.py`, `logic.py`, `src/charts.py`, `app.py`, docs), 2025 vs 2026 KPIs, adoption by status, daily usage shift, and academic executive summary. | Implemented |
| **Step 2** | **Tab 1 — Axis 1: Profiles & Roles** | `axis-1-bastien` | AI adoption & daily usage by age, coding experience (`YearsCode`), degree, employment status, and harmonized developer roles (`Role`/`DevType` + curriculum tracks) in `src/logic/axis_1.py` & `src/views/axis_1.py`. | Implemented |
| **Step 3** | **Tab 2 — Axis 2: France vs Europe** | `axis-2-benjamin` | Territorial benchmark of France (`76.1%`, `n = 648`) vs European peers and North America (2025→2026 adoption & daily usage, 2026 `AIDaily` intensity, and `AIUse` organizational policies) in `src/logic/axis_2.py` & `src/views/axis_2.py`. | Implemented |
| **Step 4** | **Tab 3 — Axis 3: Workflow & AI Agents** | `axis-3-raphael` | 2026 workflow tasks (AIWorkCurrentlyUse, AIWorkExpectMore), perceived usefulness (AIImpact_1..7), coding agents (AICodeAgentHaveWorkedWith), LLM vendors (LLMHaveWorkedWith), and language AI attachment (LanguagesUsedAI / LanguagesHaveWorkedWith) in src/logic/axis_3.py & src/views/axis_3.py. | Implemented |
| **Step 5** | **Tab 4 — Axis 4: Trust & Risks** | `axis-4-aaron` | Sentiment (AISentiment/AISent), conditional trust (AITrust), complex task handling (AIComplex 2025 vs 2026), costly mistakes (Disruption), verification habits (AIWorkNext, Employed vs Students), source attribution (KnowledgeSourceAI), and avoidance reasons (AIAvoid) in src/logic/axis_4.py & src/views/axis_4.py. | Implemented |
| **Step 6** | **Tab 5 — Axis 5: Learning & Curriculum** | `axis-5-dorline` | Active AI learning (LearnCodeAI ↔ LearnAI 2025 vs 2026), learning channels & School gap (LearnAIHow vs LearnCodeHow), next-skill drivers (CommunitySkills), employer tooling strategy (AITry), and 4-pillar Curriculum Integration Roadmap in src/logic/axis_5.py & src/views/axis_5.py. | Implemented |
