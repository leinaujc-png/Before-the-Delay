# Before the Delay: Airline Flight Delay Prediction

ISA 414/514 | Miami University | Dr. Rayna Xu

## Business problem
Predict whether a completed domestic flight departing Chicago O'Hare (ORD) will arrive at least 15 minutes late, using scheduled flight attributes and historical forecasts with a nominal 24-hour lead. Compare a historical-rate baseline, logistic regression and random forest, with and without weather features.

## Data sources
- [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ) — monthly flight data, January 2024–December 2025.
- [BTS monthly ZIP files](https://www.transtats.bts.gov/PREZIP/).
- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) — hourly ORD weather forecast variables with `_previous_day1`.

## Getting started (Windows / VS Code)
Install Python 3.11 or 3.12 and the Microsoft Python and Jupyter VS Code extensions. Open the repository folder in VS Code and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In VS Code, select `.venv` using **Python: Select Interpreter**, then select the same notebook kernel. Open `ORD_Data_Collection.ipynb` and run all cells in order from the repository root. This downloads substantial monthly ZIP files and requires Internet access. Check API responses and `weather_coverage.csv` before interpreting model output. The original notebook is preserved; live downloads have not been verified here.

After successful collection:

```powershell
.\.venv\Scripts\python.exe analyze.py
.\.venv\Scripts\python.exe model.py
```

For macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python` instead of the Windows executable path.

## Project structure
- `ORD_Data_Collection.ipynb`: automated download, filtering, forecast join, and CSV export.
- `analyze.py`: descriptive statistics and delay-rate charts by month, departure hour, airline, destination, and forecast weather.
- `model.py`: baseline and four model variants; validation selects model and F1 threshold, 2025 evaluates the locked selection; fixed-0.5 comparisons also reported.
- `data_dictionary.md`: fields, roles, units and leakage exclusions.
- `data/examples/`: **synthetic examples only**, not real flights or historical weather.
- `ORD_project/`: generated raw downloads and real data; excluded from Git.
- `results/`: generated charts, tables, and metrics; excluded from Git by default.

## Methodology
Filter to ORD departures, exclude cancellations, diversions and missing arrival outcomes, and create `Delayed = 1` for `ArrDelay >= 15`. Join weather to the scheduled departure hour in UTC after converting from Chicago local time. Do not use actual flight times, departure delay, or delay-cause fields as model inputs. Train January–September 2024, validate October–December 2024, test January–December 2025. Fit preprocessing on training rows only. Compare ROC-AUC, average precision (PR summary), precision, recall, F1, Brier score and confusion matrices. Weather-enhanced models use only the five core weather attributes from the proposal. Missing values are imputed using training data; entirely missing core weather columns cause a clear failure.

## Limitations and reproducibility
BTS reports retrospective scheduled times, not verified snapshots available 24 hours earlier. Forecast archive coverage varies by model and variable; hourly lead and exact flight-level decision deadline may not coincide. Confirm actual availability before making deployment claims. Ambiguous daylight-saving times have no weather match in the notebook. Models cover completed flights, not cancellation risk. No real flight metrics or results are included until the collection pipeline is run successfully. Do not submit synthetic data as findings.

## Collaboration
Use branches and pull requests for code changes. Commit source code and small documentation; do not upload raw ZIPs or large datasets. Share generated data separately if needed. Suggested workstreams: data collection/quality, exploratory analysis, and modeling/reporting.
