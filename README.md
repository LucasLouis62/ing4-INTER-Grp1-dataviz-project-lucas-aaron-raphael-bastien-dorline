# Olist delivery and satisfaction app

The interactive version of your Olist brief, built step by step in the Streamlit chapter.

## Run it

From this folder, in a terminal:

```bash
uv sync                          # creates .venv and installs the pinned dependencies
uv run python get_data.py        # downloads the Olist orders into data/ (once)
uv run streamlit run app.py      # starts the app on http://localhost:8501
```

## Files

| File | Role |
| --- | --- |
| `app.py` | The Streamlit page: layout, widgets, charts |
| `logic.py` | The analysis: loading, filtering, indicators (no Streamlit inside) |
| `get_data.py` | Downloads the data from the DataScientist.fr datasets repository |
| `DECISIONS.md` | Your design choices and why you made them |
| `data/` | The data, never committed |
