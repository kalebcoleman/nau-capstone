# NAU Capstone: Cross-Sport Shot Quality Analysis

This repository contains the final NAU capstone workflow for comparing shot difficulty and scoring expectation across the NBA and NHL.

The project has two deliverable surfaces:

- a `2014-2024` matched cross-sport analysis used for the final poster and written story
- a `2025-26` NBA Streamlit dashboard used as an interactive companion demo

![NBA SDI vs Actual FG% (2014-2024)](analysis/nba/figures/nba_sdi_vs_actual_2014_2024.png)

## What The Project Does

The repo combines shot-level modeling, player summaries, and poster-ready figures to answer a shared sports analytics question:

How much of shooting efficiency is explained by shot difficulty, and where do players outperform or underperform expectation?

Core ideas used throughout the repo:

- `xFG` / `xG`: expected scoring probability for an individual shot
- `SDI`: Shot Difficulty Index summarizing how hard a player's shot diet is on average
- `Residual efficiency`: actual scoring rate minus expected scoring rate
- `GAM distance effect`: the marginal effect of shot distance after controlling for other context

## Final Deliverables

- [Research poster (PDF)](https://kalebcoleman.github.io/static/nau-capstone-poster.pdf): the final "Cross-Sport Shot Analysis" poster, by Kanaan Law, Kaleb Coleman, and Drianna Walker
- [Poster guide](docs/final-poster-guide.md): maps each poster section to the files, figures, and tables that support it
- [Docs index](docs/README.md): quick index of proposal, comparison-story, and poster documentation
- [Matched comparison story](docs/proposal/Matched_Comparison_Story.Rmd): reproducible write-up for the final cross-sport narrative
- [Cross-sport dashboard](app/streamlit_app.py): interactive poster companion app

## Repository Layout

```text
nau-capstone/
├── analysis/
│   ├── nba/
│   │   ├── data/                        # NBA model outputs + poster tables
│   │   ├── figures/                     # NBA figures used in docs/dashboard
│   │   ├── models/                      # Saved NBA model artifacts
│   │   ├── cross_sport_comparison.py    # Matched NBA/NHL comparison pipeline
│   │   └── README.md
│   └── nhl/
│       ├── app/                         # NHL dashboard helpers
│       ├── data/                        # NHL model outputs + app data
│       ├── figures/                     # NHL figures used in docs/dashboard
│       ├── modeling.py                  # Shared NHL modeling helpers
│       ├── gam_analysis.py              # NHL expected-goal GAM workflow
│       ├── prepare_app_data.py          # NHL app-data prep
│       ├── SDI_METHODS.md               # NHL SDI method notes
│       └── README.md
├── app/                                 # Repo-front Streamlit dashboard
├── docs/
│   ├── README.md
│   ├── final-poster-guide.md
│   └── proposal/
├── scripts/
│   └── fetch_data.py                    # Downloads untracked data/models from the release
└── requirements.txt
```

## Key Data Files

Shot archives (not tracked in git; download them with `python scripts/fetch_data.py`):

| Dataset | File | Notes |
| --- | --- | --- |
| NBA shot archive | [`analysis/nba/data/nba_shots_2014_2024.csv.gz`](https://github.com/kalebcoleman/nau-capstone/releases/download/data-2026-11/nba_shots_2014_2024.csv.gz) | Historical archive used for the matched cross-sport comparison |
| NHL shot archive | [`analysis/nhl/data/app_data/nhl_shots_2014_2024.csv.gz`](https://github.com/kalebcoleman/nau-capstone/releases/download/data-2026-11/nhl_shots_2014_2024.csv.gz) | Historical NHL archive used by the NHL models and the Streamlit pages |

Primary poster/demo outputs:

| Output | File |
| --- | --- |
| Poster model snapshot table | [`analysis/nba/data/poster_model_snapshot.md`](analysis/nba/data/poster_model_snapshot.md) |
| NBA SDI figure | [`analysis/nba/figures/nba_sdi_vs_actual_2014_2024.png`](analysis/nba/figures/nba_sdi_vs_actual_2014_2024.png) |
| NHL SDI figure | [`analysis/nhl/figures/nhl_sdi_vs_actual_2014_2024.png`](analysis/nhl/figures/nhl_sdi_vs_actual_2014_2024.png) |
| NBA GAM distance figure | [`analysis/nba/figures/nba_gam_distance_2014_2024.png`](analysis/nba/figures/nba_gam_distance_2014_2024.png) |
| NHL GAM distance figure | [`analysis/nhl/figures/nhl_gam_distance_2014_2024.png`](analysis/nhl/figures/nhl_gam_distance_2014_2024.png) |

## Quick Start

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Download the large data and model files, which are not tracked in git. They
come from the
[`data-2026-11` release](https://github.com/kalebcoleman/nau-capstone/releases/tag/data-2026-11)
and are saved to their original paths. Files already present are skipped.

```bash
python scripts/fetch_data.py
```

Run the cross-sport dashboard:

```bash
streamlit run app/streamlit_app.py
```

Refresh the NHL app data (needs the raw MoneyPuck export at
`analysis/nhl/data/shots_2007-2024.csv`, which is not included in the repo or
the release):

```bash
cd analysis/nhl
python prepare_app_data.py
```

Refresh the matched cross-sport comparison outputs:

```bash
python analysis/nba/cross_sport_comparison.py
```

Refresh the poster snapshot table:

```bash
python analysis/nba/export_poster_snapshot.py
```

## Data Sources

- NBA Stats API / local `spatialSportsR` export for NBA shot data
- MoneyPuck for NHL shot data
- Basketball Reference salary data for NBA value context

## Notes For Final Presentation

- The final poster story should reference the matched `2014-2024` outputs, not the standalone `2025-26` NBA-only files.
- The dashboard is a companion surface, not the main source of record for the cross-sport comparison.
- NHL `xGoal` is preserved as a reference column in the data, but the repo-owned comparison outputs use the NHL GAM workflow in `analysis/nhl`.

## License

The code and documentation I wrote are released under the [MIT License](LICENSE). Two things are not covered by it:

- Files contributed by my teammates remain theirs: `analysis/nhl/capstonemodels.Rmd`, `analysis/nhl/drianna_walker_capstonemodels.Rmd`, `docs/proposal/capstoneNHLProposalModels.Rmd` and the figures named `drianna_walker_*` (Drianna Walker), and the proposal write-up PDF in `docs/proposal/` (Kanaan Law).
- The shot and salary data come from the NBA Stats API, MoneyPuck, and Basketball Reference, and stay under those sources' terms.
