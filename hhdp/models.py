"""Forecasting methods.

Every method has the same signature::

    f(y, h, ctx) -> np.ndarray of length h

y    weekly sales history (np.ndarray, float, oldest first). Missing weeks are NaN and are
     left out of the fit (they are not treated as zero sales).
h    horizon in weeks
ctx  dict with optional extras: price (history), future_price (h values), flags (DataFrame
     history), future_flags (DataFrame h rows). Methods write fitted parameters to
     ctx["params"] and every fallback to a simpler method to ctx["fallbacks"], so results
     can show when a method did not run as named.

Base methods (brief)
--------------------
naive     last observed week
ses       simple exponential smoothing on log units (alpha optimised)
trend     Holt's linear trend with damping, on log units (alpha, beta, phi optimised)
seasonal  year-over-year: last year's same weeks (5-week moving median) x growth factor.
          Holt-Winters with a 52-week season needs two full years; with ~92 weeks it cannot be
          estimated reliably, so the seasonal shape is taken directly from last year.
price     ARIMAX(1,0,0) on log units: log price + Black-Friday / pre-Christmas flags, AR(1)
          errors. Order fixed at (1,0,0): with <= 92 weeks a richer order overfits.
combo     geometric mean of seasonal and price

Promotion-cleaned methods
-------------------------
Promotion weeks (price >= 15 % below the reference price, same rule as promo.py) are replaced by
the median of nearby regular-price weeks before the model is built, so last year's promotion
spikes do not become this year's seasonal pattern.
seasonal_clean, ses_clean
price_neg     ARIMAX that drops the price term when its coefficient comes out positive (price then
              moves with season or product mix, not with promotions)
combo_clean   geometric mean of seasonal_clean and price_neg
combo3        week-by-week median of seasonal_clean, price_neg and ses_clean

Simple level methods (extra candidates)
---------------------------------------
recent_median   median of the last 13 weeks, flat
recent_mean     mean of the last 13 weeks, flat
regime_median   median since the last clear level shift (x2 or /2), else recent median
mape_weighted   weighted median of recent_median, ses_clean, seasonal_clean and price_neg; weights
                1/MAPE on the last 13 weeks of the training data (no future data used)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import SEASON
from .promo import reference_price

warnings.filterwarnings("ignore")

PROMO_DEPTH = 0.15

METHODS = {
    "naive": "Naive (last week)",
    "ses": "Simple exponential smoothing",
    "trend": "Damped trend (Holt)",
    "seasonal": "Seasonal (year-over-year)",
    "price": "Price model (ARIMAX)",
    "combo": "Combination (seasonal x price)",
    "seasonal_clean": "Seasonal, promotions removed",
    "ses_clean": "SES, promotions removed",
    "price_neg": "Price model (price effect ≤ 0)",
    "combo_clean": "Combination, promotions removed",
    "combo3": "Median of 3 (seasonal clean, price, SES clean)",
    "recent_median": "Recent 13-week median",
    "recent_mean": "Recent 13-week mean",
    "regime_median": "Regime median",
    "mape_weighted": "MAPE-weighted median",
}
SHORT = {"naive": "Naive", "ses": "SES", "trend": "Damped trend", "seasonal": "Seasonal",
         "price": "ARIMAX", "combo": "Combo", "seasonal_clean": "Seasonal (clean)",
         "ses_clean": "SES (clean)", "price_neg": "ARIMAX (price ≤ 0)", "combo_clean": "Combo (clean)",
         "combo3": "Median of 3", "recent_median": "Recent median", "recent_mean": "Recent mean",
         "regime_median": "Regime median", "mape_weighted": "MAPE-weighted"}
EXTRA = ("recent_median", "recent_mean", "regime_median", "mape_weighted")
# methods eligible for the official (pooled) selection. The simple level methods (EXTRA) are
# backtested and shown for comparison but not selectable: they won the backtest only on noise and
# lost clearly in the out-of-sample check (last 13 known weeks, same season last year).
CANDIDATES = [m for m in METHODS if m not in EXTRA]
# methods whose forecast depends on the assumed future price
PRICE_METHODS = {"price", "combo", "price_neg", "combo_clean", "combo3", "mape_weighted"}


# =========================================================================== helpers
def _clip(f) -> np.ndarray:
    f = np.asarray(f, dtype=float).copy()
    f[~np.isfinite(f)] = 0.0
    return np.maximum(f, 0.0)


def _finite(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return y[np.isfinite(y)]


def _note(ctx, msg: str) -> None:
    if ctx is not None:
        notes = ctx.setdefault("fallbacks", [])
        if msg not in notes:
            notes.append(msg)


def _memo(fn):
    """Cache a method's forecast inside one backtest origin (ctx["_memo"]), so combinations do
    not refit the same model. Parameters and fallback notes are replayed into the caller."""
    name = fn.__name__

    def wrap(y, h, ctx=None, **kw):
        if ctx is None or "_memo" not in ctx or kw:
            return fn(y, h, ctx, **kw)
        y = np.asarray(y, dtype=float)
        key = (name, h, hash(y.tobytes()))
        memo = ctx["_memo"]
        if key not in memo:
            child = {k: v for k, v in ctx.items() if k not in ("params", "fallbacks")}
            child["params"], child["fallbacks"] = {}, []
            f = fn(y, h, child)
            memo[key] = (np.asarray(f, dtype=float).copy(), dict(child["params"]),
                         list(child["fallbacks"]))
        f, params, notes = memo[key]
        ctx.setdefault("params", {}).update(params)
        for n_ in notes:
            _note(ctx, n_)
        return f.copy()

    wrap.__name__ = name
    wrap.__doc__ = fn.__doc__
    return wrap


def _geo(a, b) -> np.ndarray:
    return _clip(np.expm1((np.log1p(a) + np.log1p(b)) / 2))


def _wmedian(values: np.ndarray, weights: np.ndarray) -> float:
    o = np.argsort(values)
    v, w = values[o], weights[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])


# =========================================================================== base methods
@_memo
def naive(y, h, ctx=None):
    v = _finite(y)
    return _clip(np.repeat(v[-1] if len(v) else 0.0, h))


@_memo
def ses(y, h, ctx=None):
    v = _finite(y)
    if len(v) < 4:
        _note(ctx, "SES → naive (under 4 weeks)")
        return naive(y, h, ctx)
    fit = SimpleExpSmoothing(np.log1p(v), initialization_method="estimated").fit(optimized=True)
    if ctx is not None:
        ctx.setdefault("params", {}).update(alpha=float(fit.params["smoothing_level"]))
    return _clip(np.expm1(fit.forecast(h)))


@_memo
def trend(y, h, ctx=None):
    v = _finite(y)
    if len(v) < 8:
        _note(ctx, "Trend → SES (under 8 weeks)")
        return ses(y, h, ctx)
    fit = Holt(np.log1p(v), damped_trend=True, initialization_method="estimated").fit(optimized=True)
    if ctx is not None:
        ctx.setdefault("params", {}).update(
            alpha=float(fit.params["smoothing_level"]), beta=float(fit.params["smoothing_trend"]),
            phi=float(fit.params["damping_trend"]))
    return _clip(np.expm1(fit.forecast(h)))


@_memo
def seasonal(y, h, ctx=None, smooth: int = 5, level_window: int = 13):
    """Seasonal naive with year-over-year growth.

    F[T+k] = S[T+k-52] * median(y[T-L+1..T]) / median(y[T-52-L+1..T-52])
    S = centred moving median of `smooth` weeks of last year: keeps the seasonal shape but
    not last year's individual spikes. Falls back to SES (labelled) with < 52 + 13 weeks.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < SEASON + level_window:
        _note(ctx, f"Seasonal → SES (under {SEASON + level_window} weeks of history)")
        return ses(y, h, ctx)
    s = pd.Series(y).rolling(smooth, center=True, min_periods=1).median().values
    s = np.where(np.isfinite(s), s, np.nanmedian(y))
    now = np.nanmedian(y[-level_window:])
    then = np.nanmedian(y[n - SEASON - level_window:n - SEASON])
    growth = now / then if then > 0 else 1.0
    growth = float(np.clip(growth, 0.5, 2.0))
    if ctx is not None:
        ctx.setdefault("params", {}).update(growth=growth)
    idx = np.arange(n, n + h) - SEASON
    base = np.where(idx < n, s[np.minimum(idx, n - 1)], s[-1])
    return _clip(base * growth)


@_memo
def price(y, h, ctx=None, order=(1, 0, 0), use_price: bool = True):
    """ARIMAX on log1p(units); exog = log price (optional), Black-Friday and pre-Christmas flags.
    Missing sales weeks are passed as NaN and skipped by the Kalman filter."""
    if ctx is None:
        ctx = {}
    p_hist, p_fut = ctx.get("price"), ctx.get("future_price")
    if p_hist is None or p_fut is None or len(_finite(y)) < 20:
        _note(ctx, "Price model → SES (no price data or under 20 weeks)")
        return ses(y, h, ctx)
    X = _exog(p_hist, ctx.get("flags"))
    Xf = _exog(p_fut, ctx.get("future_flags"), cols=X.columns)
    if not use_price:
        X, Xf = X.drop(columns="log_price"), Xf.drop(columns="log_price")
    X = X.loc[:, X.std() > 0]
    Xf = Xf[X.columns]
    ly = np.log1p(np.asarray(y, dtype=float))
    try:
        exog = X.values if X.shape[1] else None
        fit = SARIMAX(ly, exog=exog, order=order, trend="c").fit(disp=False)
        betas = {f"beta_{c}": float(b) for c, b in zip(X.columns, np.asarray(fit.params)[1:1 + X.shape[1]])}
        ctx.setdefault("params", {}).update(betas)
        f = np.expm1(fit.forecast(h, exog=Xf.values if X.shape[1] else None))
    except Exception:  # noqa: BLE001
        _note(ctx, "Price model → SES (model fit failed)")
        return ses(y, h, ctx)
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


@_memo
def combo(y, h, ctx=None):
    """Geometric mean of the seasonal and price forecasts (on log1p scale, like the models)."""
    return _geo(seasonal(y, h, ctx), price(y, h, ctx))


# =========================================================================== promotion-cleaned
def clean_promos(y, ctx, depth: float = PROMO_DEPTH, window: int = 6) -> np.ndarray:
    """Replace promotion weeks (price >= `depth` below the reference price) with the median of
    nearby regular-price weeks (+-`window` weeks). Uses only the history passed in."""
    y = np.asarray(y, dtype=float).copy()
    p = (ctx or {}).get("price")
    if p is None or len(p) != len(y):
        return y
    p = pd.Series(np.asarray(p, dtype=float))
    ref = reference_price(p, depth).values
    promo = p.values <= (1 - depth) * ref
    if not promo.any() or promo.all():
        return y
    reg = np.where(promo | ~np.isfinite(y), np.nan, y)
    for i in np.flatnonzero(promo):
        near = reg[max(0, i - window): i + window + 1]
        near = near[np.isfinite(near)]
        y[i] = np.median(near) if len(near) else np.nanmedian(reg)
    return y


@_memo
def seasonal_clean(y, h, ctx=None):
    """Seasonal year-over-year, built on history with promotion weeks cleaned out."""
    return seasonal(clean_promos(y, ctx), h, ctx)


@_memo
def ses_clean(y, h, ctx=None):
    """SES on history with promotion weeks cleaned out."""
    return ses(clean_promos(y, ctx), h, ctx)


@_memo
def price_neg(y, h, ctx=None):
    """ARIMAX; if the fitted price coefficient is positive, refit without the price term."""
    if ctx is None:
        ctx = {}
    f = price(y, h, ctx)
    if ctx.get("params", {}).get("beta_log_price", 0.0) > 0:
        ctx["params"]["price_dropped"] = True
        _note(ctx, "price term dropped (coefficient was positive)")
        f = price(y, h, ctx, use_price=False)
    return f


@_memo
def combo_clean(y, h, ctx=None):
    """Geometric mean of seasonal_clean and price_neg."""
    return _geo(seasonal_clean(y, h, ctx), price_neg(y, h, ctx))


@_memo
def combo3(y, h, ctx=None):
    """Week-by-week median of seasonal_clean, price_neg and ses_clean."""
    return _clip(np.median(np.vstack([seasonal_clean(y, h, ctx), price_neg(y, h, ctx),
                                      ses_clean(y, h, ctx)]), axis=0))


# =========================================================================== simple level methods
@_memo
def recent_median(y, h, ctx=None, window: int = 13):
    v = _finite(y)[-window:]
    return _clip(np.repeat(np.median(v) if len(v) else 0.0, h))


@_memo
def recent_mean(y, h, ctx=None, window: int = 13):
    v = _finite(y)[-window:]
    return _clip(np.repeat(np.mean(v) if len(v) else 0.0, h))


def regime_start(y, min_len: int = 8, look: int = 52, ratio: float = 2.0):
    """Start index of the most pronounced level shift in the last `look` weeks, if the median
    after it differs from the median before it by at least `ratio` (either direction)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    best, best_t = np.log(ratio), None
    for t in range(max(min_len, n - look), n - min_len + 1):
        before = np.nanmedian(y[max(0, t - look):t])
        after = np.nanmedian(y[t:])
        if not (np.isfinite(before) and np.isfinite(after)):
            continue
        d = abs(np.log1p(after) - np.log1p(before))
        if d >= best:
            best, best_t = d, t
    return best_t


@_memo
def regime_median(y, h, ctx=None):
    t = regime_start(y)
    if t is None:
        _note(ctx, "Regime median → recent median (no level shift found)")
        return recent_median(y, h, ctx)
    if ctx is not None:
        ctx.setdefault("params", {}).update(regime_weeks=int(len(y) - t))
    return _clip(np.repeat(np.nanmedian(np.asarray(y, dtype=float)[t:]), h))


MW_BASES = ("recent_median", "ses_clean", "seasonal_clean", "price_neg")


@_memo
def mape_weighted(y, h, ctx=None, holdout: int = 13):
    """Weighted median of MW_BASES; weights = 1 / MAPE on the last `holdout` weeks of the
    training data, forecast ex-ante (regular price at the inner origin)."""
    y = np.asarray(y, dtype=float)
    if ctx is None:
        ctx = {}
    if len(_finite(y)) < holdout + 20 or ctx.get("price") is None:
        _note(ctx, "MAPE-weighted → recent median (too little history for an inner check)")
        return recent_median(y, h, ctx)
    p = np.asarray(ctx["price"], dtype=float)
    inner = dict(price=p[:-holdout],
                 future_price=np.repeat(reference_price(pd.Series(p[:-holdout])).values[-1], holdout))
    if ctx.get("flags") is not None:
        fl = ctx["flags"].reset_index(drop=True)
        inner.update(flags=fl.iloc[:-holdout].reset_index(drop=True),
                     future_flags=fl.iloc[-holdout:].reset_index(drop=True))
    y_tr, y_te = y[:-holdout], y[-holdout:]
    ok = np.isfinite(y_te) & (y_te > 0)
    w, fs = [], []
    for m in MW_BASES:
        f_in = FUNCS[m](y_tr, holdout, dict(inner))
        mape = np.mean(np.abs(f_in[ok] - y_te[ok]) / y_te[ok]) if ok.any() else 1.0
        w.append(1.0 / max(mape, 0.05))
        fs.append(FUNCS[m](y, h, ctx))
    w, fs = np.array(w), np.vstack(fs)
    ctx.setdefault("params", {}).update({f"w_{m}": float(x / w.sum()) for m, x in zip(MW_BASES, w)})
    return _clip([_wmedian(fs[:, k], w) for k in range(h)])


FUNCS = {"naive": naive, "ses": ses, "trend": trend, "seasonal": seasonal, "price": price,
         "combo": combo, "seasonal_clean": seasonal_clean, "ses_clean": ses_clean,
         "price_neg": price_neg, "combo_clean": combo_clean, "combo3": combo3,
         "recent_median": recent_median, "recent_mean": recent_mean,
         "regime_median": regime_median, "mape_weighted": mape_weighted}


def run(method: str, y, h, ctx=None):
    return FUNCS[method](np.asarray(y, dtype=float), h, ctx if ctx is not None else {})
