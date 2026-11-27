"""The five forecasting methods required by the brief.

Every method has the same signature::

    f(y, h, ctx) -> np.ndarray of length h

y    weekly sales history (np.ndarray, float, oldest first)
h    horizon in weeks
ctx  dict with optional extras: price (history), future_price (h values),
     ref_price (history), flags (DataFrame history), future_flags (DataFrame h rows)

Methods
-------
naive     last observed week
ses       simple exponential smoothing on log units (alpha optimised)
trend     Holt's linear trend with damping, on log units (trend fades over the horizon)
seasonal  year-over-year: last year's same weeks (3-week smoothed) x growth factor
price     ARIMAX(1,0,0) on log units: constant + log-price elasticity + Black-Friday /
          pre-Christmas effects, AR(1) errors for the level drift
combo     geometric mean of the seasonal and price forecasts (forecast combination: the two
          methods make different errors, so the average is more stable than either alone)

SES and trend are fitted on log(1 + units): promotion spikes then move the level far less,
and the back-transformed forecast estimates the *typical* (median) week, which is what MAPE
rewards. The backtest bias column shows how far that sits below average volume.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import SEASON

warnings.filterwarnings("ignore")

METHODS = {
    "naive": "Naive (last week)",
    "ses": "Simple exponential smoothing",
    "trend": "Damped trend (Holt)",
    "seasonal": "Seasonal (year-over-year)",
    "price": "Price model (ARIMAX)",
    "combo": "Combination (seasonal x price)",
}


def _clip(f) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    f[~np.isfinite(f)] = 0.0
    return np.maximum(f, 0.0)


def naive(y, h, ctx=None):
    return _clip(np.repeat(y[-1], h))


def ses(y, h, ctx=None):
    if len(y) < 4:
        return naive(y, h)
    fit = SimpleExpSmoothing(np.log1p(y), initialization_method="estimated").fit(optimized=True)
    ctx is not None and ctx.setdefault("params", {}).update(alpha=float(fit.params["smoothing_level"]))
    return _clip(np.expm1(fit.forecast(h)))


def trend(y, h, ctx=None):
    if len(y) < 8:
        return ses(y, h)
    fit = Holt(np.log1p(y), damped_trend=True, initialization_method="estimated").fit(optimized=True)
    return _clip(np.expm1(fit.forecast(h)))


def seasonal(y, h, ctx=None, smooth: int = 5, level_window: int = 13):
    """Seasonal naive with year-over-year growth.

    F[T+k] = S[T+k-52] * median(y[T-L+1..T]) / median(y[T-52-L+1..T-52])
    S = centred moving median of `smooth` weeks of last year: keeps the seasonal shape but
    not last year's individual promotion spikes (those depended on last year's prices).
    Medians keep promotion-heavy quarters from inflating the growth factor.
    Falls back to SES when less than 52 + level_window weeks of history exist.
    """
    n = len(y)
    if n < SEASON + level_window:
        return ses(y, h)
    s = pd.Series(y).rolling(smooth, center=True, min_periods=1).median().values
    now = np.median(y[-level_window:])
    then = np.median(y[n - SEASON - level_window:n - SEASON])
    growth = now / then if then > 0 else 1.0
    growth = float(np.clip(growth, 0.5, 2.0))
    idx = np.arange(n, n + h) - SEASON
    base = np.where(idx < n, s[np.minimum(idx, n - 1)], s[-1])
    return _clip(base * growth)


def price(y, h, ctx=None, order=(1, 0, 0)):
    """ARIMAX on log1p(units); exog = log price, Black-Friday and pre-Christmas flags."""
    ctx = ctx or {}
    p_hist = ctx.get("price"); p_fut = ctx.get("future_price")
    if p_hist is None or p_fut is None or len(y) < 20:
        return ses(y, h)
    X = _exog(p_hist, ctx.get("flags"))
    Xf = _exog(p_fut, ctx.get("future_flags"), cols=X.columns)
    X = X.loc[:, X.std() > 0]; Xf = Xf[X.columns]
    ly = np.log1p(y)
    try:
        fit = SARIMAX(ly, exog=X.values, order=order, trend="c").fit(disp=False)
        ctx.setdefault("params", {}).update(
            {f"beta_{c}": float(b) for c, b in zip(X.columns, fit.params[1:1 + X.shape[1]])})
        f = np.expm1(fit.forecast(h, exog=Xf.values))
    except Exception:
        return ses(y, h)
    return _clip(f)


def _exog(p, flags, cols=None) -> pd.DataFrame:
    p = np.asarray(p, dtype=float)
    X = pd.DataFrame({"log_price": np.log(np.maximum(p, 0.01))})
    if flags is not None:
        for c in ("bf", "xmas"):
            if c in flags:
                X[c] = np.asarray(flags[c], dtype=float)
    if cols is not None:
        for c in cols:
            if c not in X:
                X[c] = 0.0
        X = X[list(cols)]
    return X


def combo(y, h, ctx=None):
    """Geometric mean of the seasonal and price forecasts (on log1p scale, like the models)."""
    f_s = seasonal(y, h, ctx)
    f_p = price(y, h, ctx)
    return _clip(np.expm1((np.log1p(f_s) + np.log1p(f_p)) / 2))


FUNCS = {"naive": naive, "ses": ses, "trend": trend, "seasonal": seasonal, "price": price,
         "combo": combo}


def run(method: str, y, h, ctx=None):
    return FUNCS[method](np.asarray(y, dtype=float), h, ctx if ctx is not None else {})
