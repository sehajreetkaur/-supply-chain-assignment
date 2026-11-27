# Supply Chain Assignment: Hafen & Home Demand Planning

Group Project 2, Supply Chain Analytics. Weekly sales and prices for 5 product groups × 2 regions
(10 series, 2020-07-06 to 2022-04-04). The task is to work out whether price cuts pay off and to forecast the next 13 weeks
(2022-04-11 to 2022-07-04). The full brief is in [data/project_brief.txt](data/project_brief.txt).

## Deliverables

| Deliverable | File | How to open |
|---|---|---|
| Demand planning suite | `suite.zip` → `suite/index.html` | Unzip, double-click `index.html` (Chrome / Edge / Safari, internet needed on first start, ~20–30 s) |
| 10-slide management report | `report/HafenHome_demand_planning.pptx` (+ `.pdf`) | PowerPoint / Keynote |
| 13-week forecast | `output/forecast_13w.csv` | Same layout as `sales_units_wide.csv`: Week + one column per series |

## Layout

```
app.py     Streamlit demand planning suite (5 tabs, one planner question each)
data/      input CSVs (long format plus wide sales and price files) and the brief
hhdp/      analysis package (used by the app and the batch scripts)
  data.py      load, merge and clean the data; data-quality and lifecycle checks
  promo.py     reference prices, promo detection, holiday-adjusted baseline, uplift vs. break-even, elasticities
  models.py    naive, SES, trend (Holt), seasonal (year-over-year), price model (ARIMAX), combination
  backtest.py  rolling-origin backtest (MAPE, bias, MAE) and method selection
  pipeline.py  one call that runs the full analysis; 13- and 52-week forecasts
scripts/
  run_pipeline.py  batch run: writes all CSVs and report figures to output/
  figures.py       report figures (output/figures/)
  build_suite.py   packages app.py + hhdp + data into suite/index.html and suite.zip
  build_deck.py    builds report/HafenHome_demand_planning.pptx from output/
output/    generated CSVs and figures (forecast_13w.csv is the submission file)
suite/     browser build of the suite (generated)
report/    the PowerPoint report (generated)
```

## Run

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_pipeline.py      # analysis, forecast CSVs, figures
.venv/bin/streamlit run app.py                # the suite, locally
.venv/bin/python scripts/build_suite.py       # browser build -> suite/index.html, suite.zip
.venv/bin/python scripts/build_deck.py        # report -> report/HafenHome_demand_planning.pptx
```

## The suite

Sidebar: data source (sample, one long file or the two wide files), product group, region, and
assumptions (gross margin for the profit test, discount threshold for a price-cut week).

| Tab | Planner question | What it shows |
|---|---|---|
| ① Data check | Can I trust the data? | Series overview (share, volatility, gaps, filled prices, status), every issue found, handling rules |
| ② Sales history | What sells, when and where? | Units vs price with price cuts and holiday windows marked, other region overlay, shares, regular-price seasonal index |
| ③ Price cuts | Did the discount pay for itself? | Actual vs regular-price estimate, per-week uplift vs break-even (revenue and profit), same week in the other region, discount curve |
| ④ Forecast accuracy | Which method would have been right? | MAPE / bias / MAE for 6 methods, past forecasts vs actuals from any origin, all-series MAPE matrix |
| ⑤ Forecast | What do we take to the buying meeting? | Recommended method, price assumption, 52-week view with the 13-week buying window, volume view, CSV downloads |

No message refers to a specific product: warnings (phase-out, low accuracy, no price response)
come from generic rules on the loaded data.

## Method notes

* **Regular-price baseline** for a price-cut week: median of nearby regular-price, non-holiday weeks,
  multiplied by the group's Black-Friday / pre-Christmas lift (from a log-log demand model) when the
  week falls in those windows, so the holiday effect is not credited to the discount.
* **Break-even uplift**: revenue `ref/p − 1`; profit `(ref − c)/(p − c) − 1` with `c = (1 − margin)·ref`
  (margin 50 % by default, adjustable).
* **Backtest**: forecasts 13 weeks ahead from every 4th week (11 origins), only with data available at
  the origin; the same weeks for every method. Method per product group = lowest MAPE averaged over both
  regions. A scale-down factor (MAPE rewards low forecasts) was tested and rejected: it helped on early
  origins but hurt on later ones.
* **Forecast price**: current regular price for every week (no promotions planned).
* **Group 5** is flagged as a possible phase-out (last 4 weeks at ~35 % of the prior level, price back
  at the pre-December level). Its forecast follows the low pre-December pattern.
