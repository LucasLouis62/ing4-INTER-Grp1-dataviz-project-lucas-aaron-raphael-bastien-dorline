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

## Repository Structure

| Path | Role |
| --- | --- |
| `app.py` | Streamlit interface: sidebar, global filters, Main Dashboard (Tab 0), and 5 Axis tabs |
| `logic.py` | Shared core logic (pure Python/pandas, **no Streamlit imports**): 2025 & 2026 loading, harmonization, filtering, KPIs, and guardrails |
| `get_data.py` | Reproducible downloader for the 2025 & 2026 Stack Overflow archives via `media.githubusercontent.com` |
| `src/charts.py` | Shared Matplotlib styling helpers (grey `#BDBDBD` / accent `#C2410C` / ink `#1A2331`, claim titles, decluttering, source footers) |
| `src/logic/` | Pure analysis modules for Axes 1–5 (Steps 2–6, zero Streamlit imports) |
| `src/views/` | Streamlit view modules for Axes 1–5 (Steps 2–6) |
| `ARCHITECTURE.md` | Architecture specification, 2025 ↔ 2026 harmonization mapping, and 5-axis roadmap |
| `DECISIONS.md` | Methodological choices (population, `MIN_RESPONDENTS` thresholds, filters, visual design) |
| `data/` | Local raw datasets (never committed) |

---

## Methodological Precaution

Data come from a **voluntary online survey** (*Stack Overflow Developer Survey 2025 & 2026*, ODbL). Respondents self-select; all results describe survey respondents and are never generalized as representative of all developers worldwide or in France.


test aaron