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

Sidebar: data source (sample, one long file, the two wide files, or one Excel workbook with a sales sheet and a price sheet; CSV / .xls / .xlsx, validated on import), product group, region, and
assumptions (gross margin for the profit test, discount threshold for a price-cut week).

| Tab | Planner question | What it shows |
|---|---|---|
| ① Data check | Can I trust the data? | Series overview (share, volatility, gaps, filled prices, status), every issue found, handling rules |
| ② Sales history | What sells, when and where? | Units vs price with price cuts and holiday windows marked, other region overlay, shares, regular-price seasonal index |
| ③ Price cuts | Did the discount pay for itself? | Actual vs regular-price estimate, per-week uplift vs break-even, other region, verdict under 4 baselines, profit at 30–60 % margin, maximum break-even discount |
| ④ Forecast accuracy | Which method would have been right? | MAPE / bias / MAE and fallbacks for 15 methods, pooled vs per-series choice, past forecasts vs actuals, out-of-sample check |
| ⑤ Forecast | What will we sell in the next 13 weeks? | Official method, price assumption, 52-week view, low / high scenarios, your own scenario (planned promotion, adjustment), CSV downloads |

No message refers to a specific product: warnings (phase-out, low accuracy, no price response)
come from generic rules on the loaded data.

## Method notes

* **Data**: missing prices with sales are filled with the last known *earlier* price (forward fill –
  never a later week, so the backtest cannot look ahead). Missing sales stay missing (NaN): they are
  left out of model fitting and MAPE; a recorded 0 stays a zero-sales week. Imports are validated
  (dates, numbers, negatives, duplicates, weekly spacing) before analysis; CSV, .xls and .xlsx work.
* **Regular-price baseline** for a price-cut week: median of nearby regular-price, non-holiday weeks,
  multiplied by the group's Black-Friday / pre-Christmas lift when the week falls in those windows.
  Three alternative baselines (no holiday adjustment, holiday-matched weeks, price regression) check
  whether the verdict holds (`output/promo_baseline_comparison.csv`).
* **Break-even uplift**: revenue `ref/p − 1`; profit `(ref − c)/(p − c) − 1` with `c = (1 − margin)·ref`.
  Margin sensitivity at 30/40/50/60 % in `output/margin_sensitivity.csv`; maximum break-even discount
  per margin (from elasticity and from observed promotions) in `output/discount_advice.csv`.
* **Forecast methods (15)**: the brief's five (naive, SES, damped Holt trend, seasonal year-over-year,
  ARIMAX) plus combo; promotion-cleaned variants (promotion weeks replaced by nearby regular-week
  medians before the seasonal pattern is built): seasonal_clean, ses_clean, combo_clean, combo3;
  price_neg (ARIMAX that drops a positive price coefficient); level methods: recent 13-week median /
  mean, regime median, MAPE-weighted median. Holt-Winters with a 52-week season is not used: it needs
  two full years and the data has ~92 weeks. ARIMAX order is fixed at (1,0,0) to avoid overfitting.
* **Fallbacks are labelled**: when a method lacks data (e.g. seasonal needs 65 weeks) it runs as a
  simpler one, and the backtest, the accuracy tab and `forecast_13w_long.csv` say so.
* **Backtest**: 13 weeks ahead from every 4th week (11 origins), only with data available at the
  origin; the same weeks for every method. Official method per product group = lowest MAPE averaged
  over both regions; the best method per single series is reported for information.
* **Out-of-sample check** (`output/validation_holdout.csv`): methods chosen with earlier data only,
  scored on the last 13 known weeks and on the same 13 calendar weeks one year earlier. It does not
  change the official forecast.
* **Forecast price**: current regular price for every week (no promotions planned). The forecast is a
  sales forecast; order quantities also need stock, open orders and lead times (not in the data).
* **Scenarios** (`output/demand_scenarios_13w.csv`): for series with a level shift and a lifecycle
  flag (group 5): low = level before the shift, central = official forecast, high = recent level.

## Outputs

| File | Content |
|---|---|
| `forecast_13w.csv` | submission: 13 weeks × 10 series |
| `forecast_13w_long.csv`, `forecast_52w_long.csv` | with method, assumed price, fallback note |
| `demand_scenarios_13w.csv` | low / central / high for series with a level shift |
| `backtest_forecasts.csv`, `backtest_metrics.csv`, `method_selection.csv` | backtest detail, MAPE / bias / fallbacks, pooled and per-series choice |
| `validation_holdout.csv`, `validation_methods.csv` | out-of-sample check |
| `promo_events.csv`, `promo_summary.csv`, `promo_baseline_comparison.csv`, `margin_sensitivity.csv`, `discount_advice.csv`, `elasticities.csv` | price-cut analysis |
| `series_summary.csv`, `data_quality_issues.csv` | data check |
