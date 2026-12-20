# Do interest rates help forecast Swiss housing vacancy?

This project rebuilds Swiss vacancy rates for 26 cantons and six flat sizes (2011–2026) and asks
whether interest rates (SARON, the 10-year Confederation yield, the 5-year mortgage rate) improve
forecasts of next year's change in the vacancy rate beyond housing-market data alone. They do not:
ridge regression, a random forest, gradient boosting, a small neural network and a Gaussian process
all forecast as well or better without them, and the rates of 2023–2025 lie outside anything the
models saw in training.

- **Paper:** [`paper.pdf`](paper.pdf)
- **Recording (about 15 minutes):** _link to be added_

Semester project for Advanced Data Analytics, HEC Lausanne, autumn 2026. Author: Marco El Asmar.

## Install

Python 3.12 (the version in the course's Nuvolos workspace). From the repository folder:

```bash
pip install -r requirements.txt
```

On your own computer, do this inside a fresh virtual environment
(`python3.12 -m venv .venv && source .venv/bin/activate` first).

## Run

```bash
bash run_all.sh
```

This runs the notebooks below in order, each from a fresh kernel, and rewrites every figure,
table and number used in the paper. It takes about **four minutes** (measured on a laptop with an
Apple M2 and 8 GB of memory); nothing beyond the Nuvolos workspace is needed. The notebooks can
also be opened in JupyterLab and run top to bottom, one after the other.

| Step | File | What it does | Writes |
|---|---|---|---|
| 1 | `code/01_get_data.py` | Downloads the six raw files. **Not needed:** the files used in the paper are already in `data/raw/`. | `data/raw/` |
| 2 | `code/02_clean.ipynb` | Rebuilds vacancy rates by canton and flat size, checks them against the published rates, cleans rents and interest rates, builds the panel. | `data/processed/` |
| 3 | `code/03_explore.ipynb` | Describes the data (`fig1`–`fig3`, `tab1`). | `figures/`, `results/tables/` |
| 4 | `code/04_models.ipynb` | Tunes the four models by year-based cross-validation, with and without the rates (`tab2`). | `results/predictions.csv`, `results/best_params.json` |
| 5 | `code/05_evaluate.ipynb` | Compares the forecasts (`tab3`–`tab5`, `fig4`–`fig6`). | `figures/`, `results/tables/` |
| 6 | `code/06_robustness.ipynb` | Five robustness checks (`tab6`). | `results/tables/` |
| 7 | `code/07_gp.ipynb` | Gaussian process extension (`tab7`, `fig7`). | `figures/`, `results/` |

`code/helpers.py` holds the code shared by the notebooks (feature lists, year folds, error
measures, model definitions, year-level tests). Every number quoted in the paper is printed by a
notebook, and the main ones are collected in `results/numbers.json`. All random elements use a
fixed seed, so re-running gives the same results.

## Data

All data are public and free; no account or key is needed. The raw files were downloaded on
21 October 2026 by `code/01_get_data.py` and are included unchanged in `data/raw/` (8 MB).

| File | Source | Content |
|---|---|---|
| `fso_vacancy.csv` | Swiss Federal Statistical Office (FSO), data flow `DF_LWZ_1` on [stats.swiss](https://disseminate.stats.swiss) | Vacant dwellings on 1 June by canton, number of rooms and type, 1995–2026 |
| `fso_dwelling_stock.csv` | FSO, data flow `DF_GWS_REG5` | Dwelling stock by canton and number of rooms, 2010–2025 |
| `fso_rents_canton_rooms.xlsx` | FSO, table je-d-09.03.03.01 | Average rent by canton and number of rooms, 2010–2024 |
| `snb_zimoma.csv`, `snb_rendoblim.csv`, `snb_zikrepro.csv` | Swiss National Bank, [data.snb.ch](https://data.snb.ch) | SARON, Confederation bond yields, new mortgage rates (monthly) |

**Licences.** FSO data may be reused with the source cited. The SNB allows its data to be used
for non-commercial purposes. This project is non-commercial and cites both sources in the paper.

## Rebuilding the paper

The paper is written in LaTeX with SIAM's article class. Its source is `paper/paper.tex`, which
pulls in the figures from `figures/` and the tables from `results/tables/`. The SIAM class files
are not in this repository, because their licence does not allow them to be distributed on their
own. To rebuild the PDF:

1. Open the [Template for SIAM Journals](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd)
   on Overleaf and download its source (Menu → Download → Source).
2. Copy `siamart171218.cls` and `siamplain.bst` from it into `paper/`.
3. With a TeX installation (the Nuvolos workspace has TeX Live):

   ```bash
   cd paper
   pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
   cp paper.pdf ../paper.pdf
   ```

## Repository layout

```
paper.pdf            the research paper
README.md            this file
requirements.txt     Python packages
run_all.sh           runs every notebook in order
code/                download script, notebooks 02-07, helpers.py
data/raw/            the data as downloaded
data/processed/      the cleaned panel and rate series
figures/             figures in the paper (PDF and PNG)
results/             forecasts, chosen hyperparameters, numbers.json, tables/ (LaTeX)
paper/               LaTeX source and bibliography
presentation/        slides for the recording
```

## Tools used

The code and the text were written with the help of generative AI tools (Claude Code and
Claude, both by Anthropic). What each was used for is declared in the appendix of the paper and
in the header of each code file.
