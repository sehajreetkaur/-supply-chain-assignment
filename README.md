# Supply Chain Assignment: Hafen & Home Demand Planning

Group Project 2, Supply Chain Analytics. Weekly sales and prices for 5 product groups × 2 regions
(10 series, 2020-07-06 to 2022-04-04). The task is to work out whether price cuts pay off and to forecast the next 13 weeks
(2022-04-11 to 2022-07-04). The full brief is in [data/project_brief.txt](data/project_brief.txt).

## Layout

```
data/      input CSVs (long format plus wide sales and price files) and the brief
hhdp/      analysis package
  data.py      load, merge and clean the data; data-quality checks
  promo.py     reference prices, promo detection, uplift vs. break-even, elasticities
  models.py    naive, SES, trend (Holt), seasonal (year-over-year), price model (ARIMAX)
  backtest.py  rolling-origin backtest (MAPE, bias, MAE) and method selection
  pipeline.py  one call that runs the full analysis
scripts/   run_pipeline.py: batch run that writes everything to output/
output/    generated CSVs (forecast_13w.csv is the submission file)
```

## Run

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_pipeline.py --no-figures
```

`--no-figures` is needed for now: the figures module (`scripts/figures.py`) hasn't been written yet.
