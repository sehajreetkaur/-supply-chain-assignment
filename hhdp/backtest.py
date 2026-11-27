"""Rolling-origin backtest, accuracy metrics, method selection and final forecasts.

Every method is tested on exactly the same origins and weeks:
origins at train lengths  n-h, n-h-4, n-h-8, ...  down to `min_train` (39 weeks), so that the
earliest test window covers the same season (April-July) as the real forecast horizon.
Each origin forecasts h = 13 weeks ahead, the same horizon as the buying meeting.
(Seasonal needs 65 weeks of history; on earlier origins it falls back to SES.)

Metrics (per series x method, over all origins and horizon weeks)
  MAPE   mean |F - A| / A                  (the evaluation metric; weeks with A = 0 skipped)
  Bias   sum(F - A) / sum(A)               (> 0 forecasts too high, < 0 too low)
  MAE    mean |F - A|

Price assumption for the price model when the future is unknown (ex-ante):
  reference  regular price (reference price at the forecast origin)       <- default
  recent     average realised price of the last 13 weeks (includes promo mix)
  actual     the price that really happened (ex-post; only possible in the backtest)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import HORIZON
from .data import Dataset, event_flags
from .models import METHODS, run
from .promo import reference_price

PRICE_MODES = ("reference", "recent", "actual")


def _active(g: pd.DataFrame) -> pd.DataFrame:
    return g[g["active"] == 1]


def future_prices(g_train: pd.DataFrame, h: int, mode: str = "reference",
                  actual: np.ndarray | None = None) -> np.ndarray:
    p = g_train["Price"].values
    if mode == "actual" and actual is not None:
        return np.asarray(actual, dtype=float)
    if mode == "recent":
        return np.repeat(p[-13:].mean(), h)
    # reference price evaluated with information up to the origin only
    ref = reference_price(pd.Series(p)).values
    return np.repeat(ref[-1], h)


def make_ctx(g_train: pd.DataFrame, fut_weeks, fut_price) -> dict:
    return dict(
        price=g_train["Price"].values,
        future_price=np.asarray(fut_price, dtype=float),
        flags=g_train[["bf", "xmas"]].reset_index(drop=True),
        future_flags=event_flags(pd.Series(pd.to_datetime(fut_weeks))).reset_index(drop=True),
    )


def origins(n: int, h: int = HORIZON, step: int = 4, min_train: int = 39) -> list[int]:
    out, T = [], n - h
    while T >= min_train:
        out.append(T); T -= step
    return sorted(out)


def backtest_series(g: pd.DataFrame, methods=None, h: int = HORIZON, price_mode: str = "reference",
                    step: int = 4, min_train: int = 39) -> pd.DataFrame:
    """Return long table: origin, week, horizon step, actual, method, forecast."""
    g = _active(g)
    methods = methods or list(METHODS)
    n = len(g)
    rows = []
    for T in origins(n, h, step, min(min_train, max(20, n - h - 1))):
        tr, te = g.iloc[:T], g.iloc[T:T + h]
        k = len(te)
        for m in methods:
            fp = future_prices(tr, k, price_mode, te["Price"].values)
            f = run(m, tr["Sales_units"].values, k, make_ctx(tr, te.index, fp))
            for i in range(k):
                rows.append((tr.index[-1], te.index[i], i + 1, te["Sales_units"].iloc[i], m, f[i]))
    return pd.DataFrame(rows, columns=["origin", "Week", "step", "actual", "method", "forecast"])


def metrics(bt: pd.DataFrame, by=("method",)) -> pd.DataFrame:
    d = bt.copy()
    d["err"] = d["forecast"] - d["actual"]
    d["ape"] = np.where(d["actual"] > 0, d["err"].abs() / d["actual"].where(d["actual"] > 0), np.nan)
    g = d.groupby(list(by))
    return pd.DataFrame({
        "MAPE": g["ape"].mean(),
        "Bias": g["err"].sum() / g["actual"].sum(),
        "MAE": g["err"].apply(lambda e: e.abs().mean()),
        "n": g.size(),
    }).reset_index()


def backtest_all(ds: Dataset, methods=None, h: int = HORIZON, price_mode: str = "reference",
                 **kw) -> pd.DataFrame:
    parts = []
    for s in ds.series:
        b = backtest_series(ds.get(s), methods, h, price_mode, **kw)
        b.insert(0, "Series", s)
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def select(met: pd.DataFrame, pool_regions: bool = True) -> pd.DataFrame:
    """Pick the lowest-MAPE method per series.

    pool_regions: choose per *product group* on the average MAPE of all its regions. The regions
    share prices and promotions and move together, so one method per group is less exposed to
    backtest noise than ten separate picks (and keeps regional forecasts consistent).
    """
    met = met.copy()
    met["Product"] = met["Series"].str.rsplit(" ", n=1).str[-1]
    key = "Product" if pool_regions else "Series"
    pooled = met.groupby([key, "method"])["MAPE"].mean().rename("MAPE_pooled").reset_index()
    winner = pooled.loc[pooled.groupby(key)["MAPE_pooled"].idxmin(), [key, "method", "MAPE_pooled"]]
    best = met.merge(winner, on=[key, "method"])
    best = best.rename(columns={"method": "best_method"}).sort_values("Series")
    return best.drop(columns="Product").reset_index(drop=True)


def forecast_series(g: pd.DataFrame, method: str, weeks, price_mode: str = "reference",
                    future_price=None) -> pd.DataFrame:
    """Final forecast from all available history."""
    g = _active(g)
    weeks = pd.DatetimeIndex(weeks)
    h = len(weeks)
    fp = np.asarray(future_price, dtype=float) if future_price is not None else future_prices(g, h, price_mode)
    ctx = make_ctx(g, weeks, fp)
    f = run(method, g["Sales_units"].values, h, ctx)
    return pd.DataFrame({"Week": weeks, "forecast": f, "assumed_price": fp, "method": method})
