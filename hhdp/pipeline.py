"""One call that produces everything the app and the export script need."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import HORIZON, backtest as B, promo as P
from .data import Dataset
from .models import METHODS


@dataclass
class Results:
    backtest: pd.DataFrame        # long: Series, origin, Week, step, actual, method, forecast
    metrics: pd.DataFrame         # Series x method: MAPE, Bias, MAE
    selection: pd.DataFrame       # best method per series
    weeks: pd.DataFrame           # weekly table with reference price / promo / baselines
    events: pd.DataFrame          # promo weeks with revenue + profit test
    elasticity: pd.DataFrame      # per product group


def analyse(ds: Dataset, price_mode: str = "reference", margin: float = 0.5) -> Results:
    bt = B.backtest_all(ds, price_mode=price_mode)
    met = B.metrics(bt, by=("Series", "method"))
    sel = B.select(met)
    wk = P.annotate(ds)
    ev = P.promo_events(wk, margin=margin)
    el = P.elasticities(wk)
    return Results(bt, met, sel, wk, ev, el)


def future_calendar(ds: Dataset, n: int = HORIZON) -> pd.DatetimeIndex:
    """The next `n` weeks after the last observed week (file rows first, then extended)."""
    fut = pd.DatetimeIndex(ds.future_weeks)
    if len(fut) >= n:
        return fut[:n]
    start = fut[-1] if len(fut) else ds.hist["Week"].max()
    extra = pd.date_range(start + pd.Timedelta(weeks=1), periods=n - len(fut), freq="7D")
    return fut.append(extra)


def final_forecast(ds: Dataset, choice: dict[str, str], weeks=None, price_mode: str = "reference",
                   price_override: dict[str, np.ndarray] | None = None,
                   bias: dict[str, float] | None = None) -> pd.DataFrame:
    """Forecast every series with its chosen method.

    bias: backtest bias per series; adds `volume_forecast` = forecast / (1 + bias), the
    bias-corrected figure for order quantities (MAPE-optimal forecasts sit below the mean).
    """
    weeks = pd.DatetimeIndex(weeks if weeks is not None else future_calendar(ds, HORIZON))
    out = []
    for s in ds.series:
        g = ds.get(s)
        fp = (price_override or {}).get(s)
        f = B.forecast_series(g, choice[s], weeks, price_mode, fp)
        f.insert(0, "Series", s)
        f.insert(1, "Region", g["Region"].iloc[0])
        f.insert(2, "Product", g["Product"].iloc[0])
        b = (bias or {}).get(s, 0.0)
        f["volume_forecast"] = f["forecast"] / max(1 + b, 0.2)
        out.append(f)
    return pd.concat(out, ignore_index=True)


def method_label(m: str) -> str:
    return METHODS.get(m, m)
