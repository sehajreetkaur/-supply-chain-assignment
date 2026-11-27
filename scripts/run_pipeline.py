"""Batch run: data checks, promo analysis, backtest, method choice, 13-week forecast CSV, figures.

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

from hhdp import HORIZON, data as D, pipeline as PL, promo as P  # noqa: E402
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
    R.backtest.to_csv(OUT / "backtest_forecasts.csv", index=False)
    R.metrics.to_csv(OUT / "backtest_metrics.csv", index=False)

    tbl = R.metrics.pivot(index="Series", columns="method", values="MAPE")[list(METHODS)]
    print("\nBacktest MAPE (%)\n", (tbl * 100).round(1).to_string())
    print("\nmean", (tbl * 100).mean().round(1).to_dict())

    # 4 final forecast with the selected method per series
    choice = dict(zip(R.selection["Series"], R.selection["best_method"]))
    bias = dict(zip(R.selection["Series"], R.selection["Bias"]))
    fc = PL.final_forecast(ds, choice, bias=bias)
    sel = R.selection.assign(method_name=R.selection["best_method"].map(METHODS))
    sel.to_csv(OUT / "method_selection.csv", index=False)
    print("\nSelected methods\n", sel[["Series", "method_name", "MAPE", "Bias"]].round(3).to_string(index=False))

    long = fc.rename(columns={"forecast": "Forecast_units", "assumed_price": "Assumed_price_eur",
                              "volume_forecast": "Volume_forecast_units", "method": "Method"})
    long["Forecast_units"] = long["Forecast_units"].round().astype(int)
    long["Volume_forecast_units"] = long["Volume_forecast_units"].round().astype(int)
    long["Method"] = long["Method"].map(METHODS)
    long["Week"] = long["Week"].dt.strftime("%Y-%m-%d")
    long.to_csv(OUT / "forecast_13w_long.csv", index=False)
    # same layout as the input sales_units_wide.csv: Week + North 1..5, South 1..5
    wide = long.pivot(index="Week", columns="Series", values="Forecast_units")
    wide = wide[sorted(wide.columns)]
    wide.to_csv(OUT / "forecast_13w.csv")
    print(f"\nwrote {OUT / 'forecast_13w.csv'}\n", wide.to_string())

    # 52-week outlook for the planner (same methods, regular-price assumption)
    fc52 = PL.final_forecast(ds, choice, weeks=PL.future_calendar(ds, 52), bias=bias)
    o52 = fc52.assign(Forecast_units=fc52["forecast"].round().astype(int),
                      Week=fc52["Week"].dt.strftime("%Y-%m-%d"), Method=fc52["method"].map(METHODS))
    o52[["Series", "Region", "Product", "Week", "Forecast_units", "assumed_price", "Method"]].rename(
        columns={"assumed_price": "Assumed_price_eur"}).to_csv(OUT / "forecast_52w_long.csv", index=False)

    if "--no-figures" not in sys.argv:
        from figures import make_figures
        make_figures(ds, R, fc, OUT / "figures")
        print(f"figures -> {OUT / 'figures'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main([a for a in sys.argv[1:] if not a.startswith("--")])
