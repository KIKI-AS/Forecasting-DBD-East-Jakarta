# Forecasting DBD (dengue) cases in East Jakarta

Data and code for the manuscript

> **Probabilistic Forecasting of Weekly Dengue Cases in East Jakarta Using Count Models, Recurrent Networks, and Forecast Ensembles**
> Rizki Nofriyadi and A'yunin Sofro, Department of Actuarial Science, Universitas Negeri Surabaya, Indonesia.

The study compares twelve probabilistic forecasters of weekly dengue cases (horizons of 1–4 weeks) in a leakage-safe rolling-origin backtest. It follows the framework of Sesay, Ngunyi and Imboga (2026), *PLOS Global Public Health* 6(3): e0005404.

The models are:
- Count and renewal models: NB-GLM, INGARCH-NB, and Renewal-NB with an estimated kernel, each with and without climate inputs.
- Recurrent networks with a negative binomial head: GRU-NB, LSTM-NB, and BiLSTM-NB.
- Forecast ensembles: equal-weight, EM-weighted, and INGARCH+GRU.
- Reference models: Climatology-NB and Persistence-NB.

## Repository contents

| Path | Content |
|---|---|
| `data/DBD_EastJakarta_2017-2025.csv` | Final daily dataset, 1 Jan 2017 – 31 Dec 2025 (3,287 days, no missing dates) |
| `data/DBD_EastJakarta_weekly_2017-2025.csv` | Weekly aggregate used in the main analysis (469 complete Monday–Sunday weeks, labelled by the Sunday that ends them) |
| `code/dbd_forecasting_pipeline.py` | Single script that runs every analysis in the manuscript, stages 0–12 |
| `code/dbd_forecasting_pipeline.ipynb` | The same script as a Jupyter/Colab notebook |
| `results/stage1/`, `results/stage2/`, `results/stage3/` | Result tables (CSV) of the three analysis stages from the full runs reported in the paper, including results mentioned in the text but not shown in its tables. File names and some labels are in Indonesian (e.g. `Klimatologi` = Climatology, `Iklim` = climate, `ENS-Rata` = ENS-Equal, `ENS-INGARCH+GRU` = ENS-IG, `wabah` = outbreak) |
| `requirements.txt` | Python packages |

### Variables (daily file)

| Column | Description | Source |
|---|---|---|
| `Date` | Calendar date, `dd/mm/yy` | – |
| `dbd_cases` | Dengue cases by date of symptom onset, East Jakarta | Jakarta Provincial Health Office surveillance dashboard, <https://surveilans-dinkes.jakarta.go.id> |
| `temp_c` | Air temperature at 2 m (°C) | NASA POWER, <https://power.larc.nasa.gov> |
| `humidity_pct` | Relative humidity at 2 m (%) | NASA POWER |
| `precip_mm` | Precipitation (mm/day) | NASA POWER |

The NASA POWER grid point is latitude −6.225, longitude 106.9. Both sources were accessed on 29 November 2026.

In the weekly file, cases and rainfall are summed per week, and temperature and humidity are averaged.

## How to run

**Google Colab:** open `code/dbd_forecasting_pipeline.ipynb`, upload `DBD_EastJakarta_2017-2025.csv` when prompted, and run all cells.

**Locally (Python ≥ 3.10):**

```bash
pip install -r requirements.txt
python code/dbd_forecasting_pipeline.py              # full run (reproduces the manuscript)
DBD_QUICK=1 python code/dbd_forecasting_pipeline.py  # smoke test only
```

The full run takes about 11–12 CPU hours, most of it spent training the recurrent networks. Checkpoints let an interrupted run resume. All results, tables (CSV and Excel), and figures are written to `hasil_dbd_final/`, which is also zipped at the end.

The smoke test uses fewer paths, seeds, and epochs. Its results are **not** the ones reported in the paper.

Seeds are fixed for the networks, the Monte Carlo paths, and the randomized PIT. Small numerical differences can still occur across hardware and library versions.

## Analysis stages

| Stage | Content |
|---|---|
| 0–1 | Installation and configuration |
| 2–3 | Data checks, weekly and monthly aggregation, descriptive statistics |
| 4 | Scoring rules: log score, CRPS, twCRPS, coverage, randomized PIT, Brier score |
| 5–6 | Models and the leakage-safe expanding-window backtest |
| 7 | Ensembles, main evaluation, Diebold–Mariano tests with Holm correction, model confidence set, HAC coverage tests |
| 8–10b | Sensitivity analyses, the monthly replication arm, and the fixed renewal kernels |
| 11 | Confirmatory analyses: pre-specified ensemble contrasts, outbreak weeks, Brier tests, bias, fan charts, bootstrap ranking |
| 12 | Export |

Code comments are written in Indonesian; variable names and outputs are in English or Indonesian.

## Citation

If you use the data or code, please cite the article (citation to be added on publication) and the original data providers.

## Archiving on Zenodo (DOI)

This repository contains `.zenodo.json` and `CITATION.cff`, so Zenodo can archive it automatically:

1. Sign in at <https://zenodo.org> with GitHub.
2. Open *GitHub* in the Zenodo account menu and switch this repository **on**.
3. On GitHub, create a release (for example `v1.0.0`).
4. Zenodo then issues a DOI (`10.5281/zenodo.…`). Add it to this README and to the manuscript.
