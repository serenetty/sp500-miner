# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

University data-mining mini-project (3DNI, 2026): a Streamlit app exploring 5 years of S&P 500 prices, then applying clustering (K-Medoids, hierarchical/CAH, K-Means) and association rules (Apriori, FP-Growth) to answer two questions: can sectors be recovered from prices alone, and which sectors move together on sharp days. **All user-facing text, docstrings and comments are in French** — keep it that way.

## Commands

```bash
streamlit run app.py                         # app on http://localhost:8501
pytest                                       # all tests (pytest.ini sets pythonpath=. and testpaths=tests)
pytest tests/test_sp500miner.py::test_drawdown   # single test
python experiments/run_experiments.py        # regenerates reports/results.md + reports/figures/*.png (~10 s)
python data/download_data.py [--years N]     # optional: re-download data from Wikipedia + Yahoo (~2 min, network)
```

A `.venv/` exists at the repo root. No linter/formatter is configured.

## Architecture

- **`sp500miner/`** — pure analysis logic, independent of Streamlit (except `ui.py`). `data.py` (load/clean/log-returns/market-neutral residuals, French sector names via `SECTOR_FR`), `metrics.py` (annualized return/vol, beta, drawdown, features), `clustering.py` (correlation distance `√(2(1−ρ))`, from-scratch K-Medoids with k-medoids++ init, scipy hierarchical, sklearn K-Means, evaluation vs GICS with ARI/NMI/purity/silhouette, PCA, classical MDS), `rules.py` (sector returns → one-hot "basket" per day with items like `Énergie ↓` at ±k·σ, mlxtend Apriori/FP-Growth).
- **`sp500miner/ui.py`** — shared UI layer: color constants, a registered Altair theme (`"sp500"`), injected CSS, helpers (`hero`, `note`, `caption`, `chart`, `pct`), and `get_data()`, an `st.cache_data` function that loads and preprocesses everything once and returns a dict (`constituents`, `prices`, `volume`, `clean`, `returns`, `neutral`, `features`) used by every page.
- **`app.py`** — only navigation (`st.navigation` over `views/*.py`); each view is a script that calls `get_data()` and renders one page. Render charts via `ui.chart()` (passes `theme=None` so the custom Altair theme applies instead of Streamlit's). Page-specific heavy computations are wrapped in local `@st.cache_data` functions.
- **`experiments/run_experiments.py`** — standalone script reusing `sp500miner` to produce the numbers and matplotlib figures in `reports/`. It duplicates a few colors from `ui.py` and uses `K = 11` (number of GICS sectors). README "Résultats principaux" quotes these results; if analysis logic changes, rerun it and keep README in sync.

## Data conventions

- Data is committed (`data/constituents.csv`, `prices.csv.gz`, `volume.csv.gz`); the app works offline. Price columns are tickers plus `^GSPC` (the index, constant `INDEX`) — remember to drop `INDEX` before stock-level analysis (`market_neutral` already excludes it).
- `clean_prices` drops series with >5 % missing (12 of 503 stocks) and forward-fills gaps of ≤5 days only; multi-stock analyses use the cleaned panel. Extreme single-day moves are real events and are intentionally kept.
- GICS sectors are never fed to the algorithms — they are only used for external evaluation.
