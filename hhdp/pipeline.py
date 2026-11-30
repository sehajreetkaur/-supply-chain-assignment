"""One call that produces everything the app and the export script need."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import HORIZON, backtest as B, promo as P
from .data import Dataset, lifecycle
from .models import METHODS, regime_start


@dataclass
class Results:
    backtest: pd.DataFrame        # long: Series, origin, Week, step, actual, method, forecast, fallback
    metrics: pd.DataFrame         # Series x method: MAPE, Bias, MAE, fallback share / note
    selection: pd.DataFrame       # official pooled choice per series + per-series best (info)
    weeks: pd.DataFrame           # weekly table with reference price / promo / baselines
    events: pd.DataFrame          # promo weeks with revenue + profit test
    elasticity: pd.DataFrame      # per product group
    baselines: pd.DataFrame       # promotion verdict under each baseline method
    margins: pd.DataFrame         # profit test at 30 / 40 / 50 / 60 % margin
    discount: pd.DataFrame        # maximum break-even discount per margin


def analyse(ds: Dataset, price_mode: str = "reference", margin: float = 0.5) -> Results:
    bt = B.backtest_all(ds, price_mode=price_mode)
    met = B.metrics(bt, by=("Series", "method"))
    sel = B.selection_table(met)
    wk = P.annotate(ds)
    ev = P.promo_events(wk, margin=margin)
    el = P.elasticities(wk)
    return Results(bt, met, sel, wk, ev, el, P.baseline_comparison(wk, margin),
                   P.margin_sensitivity(wk), P.discount_advice(wk, el))


def future_calendar(ds: Dataset, n: int = HORIZON) -> pd.DatetimeIndex:
    """The next `n` weeks after the last observed week (file rows first, then extended)."""
    fut = pd.DatetimeIndex(ds.future_weeks)
    if len(fut) >= n:
        return fut[:n]
    start = fut[-1] if len(fut) else ds.hist["Week"].max()
    extra = pd.date_range(start + pd.Timedelta(weeks=1), periods=n - len(fut), freq="7D")
    return fut.append(extra)


def final_forecast(ds: Dataset, choice: dict[str, str], weeks=None, price_mode: str = "reference",
                   price_override: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Forecast every series with its chosen method, retrained on all known weeks.

    This is a sales (demand) forecast. Order quantities additionally need stock on hand, open
    orders and supplier lead times, which are not part of the data.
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
        out.append(f)
    return pd.concat(out, ignore_index=True)


def demand_scenarios(ds: Dataset, fc: pd.DataFrame, before: int = 26) -> pd.DataFrame:
    """Low / central / high scenarios for series with a clear level shift and a lifecycle flag
    (possible phase-out, relaunch or withdrawal). Generic rule, no product names:

    low      the lower of: median level before the shift, median level since the shift
    central  the official forecast
    high     the higher of the two levels (e.g. the recent level continues)
    """
    life = lifecycle(ds).set_index("Series")["Status"]
    rows = []
    for s in ds.series:
        status = life.get(s, "")
        if not any(k in status for k in ("phase-out", "relaunch", "withdrawal")):
            continue
        g = ds.get(s)
        y = g.loc[g["active"] == 1, "Sales_units"].values.astype(float)
        idx = g.index[g["active"] == 1]
        t = regime_start(y)
        if t is None:
            continue
        pre = float(np.nanmedian(y[max(0, t - before):t]))
        post = float(np.nanmedian(y[t:]))
        lo, hi = sorted([(pre, f"level before {idx[t]:%d %b %Y}"), (post, f"level since {idx[t]:%d %b %Y}")])
        f = fc[fc["Series"] == s]
        for _, r in f.iterrows():
            rows.append(dict(Series=s, Week=r["Week"], low=lo[0], central=r["forecast"], high=hi[0],
                             low_basis=lo[1], high_basis=hi[1], central_method=METHODS.get(r["method"]),
                             status=status))
    return pd.DataFrame(rows)


def method_label(m: str) -> str:
    return METHODS.get(m, m)
