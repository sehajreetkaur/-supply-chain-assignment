"""Batch run: data checks, promo analysis, backtest, method choice, forecasts, validation, figures.

    python scripts/run_pipeline.py                       # uses data/sales_price_long.csv
    python scripts/run_pipeline.py sales.csv prices.csv  # or a pair of wide files
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hhdp import HORIZON, backtest as B, data as D, pipeline as PL, promo as P  # noqa: E402
from hhdp.models import METHODS  # noqa: E402

OUT = ROOT / "output"


def main(args: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    files = args or [str(ROOT / "data" / "sales_price_long.csv")]
    ds = D.prepare(D.load(*files, names=[Path(f).name for f in files]))
    print(f"{len(ds.series)} series, {ds.hist['Week'].nunique()} weeks "
          f"({ds.hist['Week'].min():%Y-%m-%d} .. {ds.hist['Week'].max():%Y-%m-%d}); "
          f"forecast {ds.future_weeks[0]:%Y-%m-%d} .. {ds.future_weeks[HORIZON - 1]:%Y-%m-%d}")

    # 1 data quality
    D.series_summary(ds).to_csv(OUT / "series_summary.csv", index=False)
    D.issues_frame(ds).to_csv(OUT / "data_quality_issues.csv", index=False)

    # 2-3 promo analysis + backtest
    R = PL.analyse(ds)
    R.events.to_csv(OUT / "promo_events.csv", index=False)
    P.promo_summary(R.events).to_csv(OUT / "promo_summary.csv", index=False)
    R.elasticity.to_csv(OUT / "elasticities.csv", index=False)
    R.baselines.to_csv(OUT / "promo_baseline_comparison.csv", index=False)
    R.margins.to_csv(OUT / "margin_sensitivity.csv", index=False)
    R.discount.to_csv(OUT / "discount_advice.csv", index=False)
    R.backtest.to_csv(OUT / "backtest_forecasts.csv", index=False)
    R.metrics.to_csv(OUT / "backtest_metrics.csv", index=False)

    tbl = R.metrics.pivot(index="Series", columns="method", values="MAPE")[list(METHODS)]
    print("\nBacktest MAPE (%)\n", (tbl * 100).round(1).to_string())
    print("\nmean", (tbl * 100).mean().round(1).to_dict())

    # 4 final forecast with the selected (pooled) method per series, retrained on all data
    choice = dict(zip(R.selection["Series"], R.selection["best_method"]))
    fc = PL.final_forecast(ds, choice)
    R.selection.to_csv(OUT / "method_selection.csv", index=False)
    print("\nSelected methods (pooled per group; per-series best for information)\n",
          R.selection[["Series", "method_name", "MAPE", "series_best_name", "series_best_MAPE"]]
          .round(3).to_string(index=False))
    print(f"\nAverage MAPE of the selected methods: {R.selection['MAPE'].mean():.1%}")

    long = fc.rename(columns={"forecast": "Forecast_units", "assumed_price": "Assumed_price_eur",
                              "method": "Method", "fallback": "Fallback"})
    long["Forecast_units"] = long["Forecast_units"].round().astype(int)
    long["Method"] = long["Method"].map(METHODS)
    long["Week"] = long["Week"].dt.strftime("%Y-%m-%d")
    long.to_csv(OUT / "forecast_13w_long.csv", index=False)
    # same layout as the input sales_units_wide.csv: Week + North 1..5, South 1..5
    wide = long.pivot(index="Week", columns="Series", values="Forecast_units")
    wide = wide[sorted(wide.columns)]
    wide.to_csv(OUT / "forecast_13w.csv")
    print(f"\nwrote {OUT / 'forecast_13w.csv'}\n", wide.to_string())

    # low / central / high scenarios for series with a level shift (official = central)
    sc = PL.demand_scenarios(ds, fc)
    if len(sc):
        sc.assign(Week=sc["Week"].dt.strftime("%Y-%m-%d")).round(1).to_csv(
            OUT / "demand_scenarios_13w.csv", index=False)
        print("\nScenario totals (13 weeks)\n",
              sc.groupby("Series")[["low", "central", "high"]].sum().round(0).to_string())

    # 52-week outlook for the planner (same methods, regular-price assumption)
    fc52 = PL.final_forecast(ds, choice, weeks=PL.future_calendar(ds, 52))
    o52 = fc52.assign(Forecast_units=fc52["forecast"].round().astype(int),
                      Week=fc52["Week"].dt.strftime("%Y-%m-%d"), Method=fc52["method"].map(METHODS))
    o52[["Series", "Region", "Product", "Week", "Forecast_units", "assumed_price", "Method", "fallback"]].rename(
        columns={"assumed_price": "Assumed_price_eur", "fallback": "Fallback"}).to_csv(
        OUT / "forecast_52w_long.csv", index=False)

    # out-of-sample check: choose with earlier data only, score on two 13-week windows
    if "--no-validation" not in sys.argv:
        vs, vm = B.holdout_check(ds, official=choice)
        vs.to_csv(OUT / "validation_holdout.csv", index=False)
        vm.to_csv(OUT / "validation_methods.csv", index=False)
        print("\nOut-of-sample check (average MAPE)\n",
              vs.groupby("window")[["chosen_MAPE", "official_MAPE", "hindsight_best_MAPE", "naive_MAPE"]]
              .mean().round(3).to_string())

    if "--no-figures" not in sys.argv:
        from figures import make_figures
        make_figures(ds, R, fc, OUT / "figures", sc)
        print(f"figures -> {OUT / 'figures'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main([a for a in sys.argv[1:] if not a.startswith("--")])
