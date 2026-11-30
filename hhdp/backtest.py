"""Rolling-origin backtest, accuracy metrics, method selection, out-of-sample check, forecasts.

Backtest: every method is tested on exactly the same origins and weeks: origins at train lengths
n-h, n-h-4, n-h-8, ... down to `min_train` (39 weeks); each origin forecasts h = 13 weeks ahead
using only data available at the origin. The last origin's test window is the last 13 known weeks.

Metrics (per series x method, over all origins and horizon weeks; weeks with missing actuals are
excluded, weeks with actual 0 are excluded from MAPE only)
  MAPE   mean |F - A| / A
  Bias   sum(F - A) / sum(A)        (> 0 forecasts too high, < 0 too low)
  MAE    mean |F - A|
  Fallback  share of origins where the method ran as a simpler fallback, and the reason

Price assumption for future weeks (ex-ante): regular (reference) price at the forecast origin.

Out-of-sample check (`holdout_check`): methods are chosen with a backtest on earlier data only and
then scored on (a) the last 13 known weeks and (b) the same 13 calendar weeks one year before the
forecast horizon. It does not change the official forecast.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import HORIZON
from .data import Dataset, event_flags
from .models import CANDIDATES, METHODS, run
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
        return np.repeat(np.nanmean(p[-13:]), h)
    ref = reference_price(pd.Series(p)).values      # information up to the origin only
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
        out.append(T)
        T -= step
    return sorted(out)


def backtest_series(g: pd.DataFrame, methods=None, h: int = HORIZON, price_mode: str = "reference",
                    step: int = 4, min_train: int = 39) -> pd.DataFrame:
    """Long table: origin, Week, step, actual, method, forecast, fallback."""
    g = _active(g)
    methods = methods or list(METHODS)
    n = len(g)
    rows = []
    for T in origins(n, h, step, min(min_train, max(20, n - h - 1))):
        tr, te = g.iloc[:T], g.iloc[T:T + h]
        k = len(te)
        fp = future_prices(tr, k, price_mode, te["Price"].values)
        base = make_ctx(tr, te.index, fp)
        base["_memo"] = {}                       # shared by all methods at this origin
        y = tr["Sales_units"].values
        for m in methods:
            c = dict(base, params={}, fallbacks=[])
            f = run(m, y, k, c)
            fb = "; ".join(c["fallbacks"])
            for i in range(k):
                rows.append((tr.index[-1], te.index[i], i + 1, te["Sales_units"].iloc[i], m, f[i], fb))
    return pd.DataFrame(rows, columns=["origin", "Week", "step", "actual", "method", "forecast", "fallback"])


def _top_note(s: pd.Series) -> str:
    c = Counter(x for x in s if isinstance(x, str) and x)
    return c.most_common(1)[0][0] if c else ""


def metrics(bt: pd.DataFrame, by=("method",)) -> pd.DataFrame:
    d = bt[bt["actual"].notna()].copy()
    d["err"] = d["forecast"] - d["actual"]
    d["ape"] = np.where(d["actual"] > 0, d["err"].abs() / d["actual"].where(d["actual"] > 0), np.nan)
    g = d.groupby(list(by))
    out = pd.DataFrame({
        "MAPE": g["ape"].mean(),
        "Bias": g["err"].sum() / g["actual"].sum(),
        "MAE": g["err"].apply(lambda e: e.abs().mean()),
        "n": g.size(),
    })
    if "fallback" in d:
        per_origin = d.drop_duplicates(list(by) + ["origin"]) if "origin" in d else d
        fg = per_origin.groupby(list(by))["fallback"]
        out["Fallback_share"] = fg.apply(lambda s: float((s.fillna("") != "").mean()))
        out["Fallback_note"] = fg.apply(_top_note)
    return out.reset_index()


def backtest_all(ds: Dataset, methods=None, h: int = HORIZON, price_mode: str = "reference",
                 **kw) -> pd.DataFrame:
    parts = []
    for s in ds.series:
        b = backtest_series(ds.get(s), methods, h, price_mode, **kw)
        b.insert(0, "Series", s)
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def _product(series: pd.Series) -> pd.Series:
    return series.str.rsplit(" ", n=1).str[-1]


def select(met: pd.DataFrame, pool_regions: bool = True, candidates=None) -> pd.DataFrame:
    """Lowest-MAPE method among `candidates` (default models.CANDIDATES).

    pool_regions: choose per *product group* on the average MAPE of its regions (one method per
    group: less exposed to backtest noise, regional forecasts stay consistent).
    """
    cand = list(candidates or CANDIDATES)
    met = met[met["method"].isin(cand)].copy()
    met["Product"] = _product(met["Series"])
    key = "Product" if pool_regions else "Series"
    pooled = met.groupby([key, "method"])["MAPE"].mean().rename("MAPE_pooled").reset_index()
    winner = pooled.loc[pooled.groupby(key)["MAPE_pooled"].idxmin(), [key, "method", "MAPE_pooled"]]
    best = met.merge(winner, on=[key, "method"])
    best = best.rename(columns={"method": "best_method"}).sort_values("Series")
    return best.drop(columns="Product").reset_index(drop=True)


def selection_table(met: pd.DataFrame, candidates=None) -> pd.DataFrame:
    """Official pooled choice per series next to the best method for that series alone."""
    pooled = select(met, True, candidates)
    single = select(met, False, candidates)[["Series", "best_method", "MAPE"]].rename(
        columns={"best_method": "series_best_method", "MAPE": "series_best_MAPE"})
    out = pooled.merge(single, on="Series", how="left")
    out["method_name"] = out["best_method"].map(METHODS)
    out["series_best_name"] = out["series_best_method"].map(METHODS)
    out["same_choice"] = out["best_method"] == out["series_best_method"]
    return out


# =========================================================================== out-of-sample check
def holdout_check(ds: Dataset, methods=None, h: int = HORIZON, candidates=None,
                  official: dict | None = None, horizon_start=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose methods with a backtest on data before each test window, score on the window.

    Windows: 'Last 13 known weeks' and 'Same season last year' (the 13 weeks starting 52 weeks
    before the forecast horizon). Returns (summary per window x series, all methods' MAPE).
    """
    methods = methods or list(METHODS)
    last = ds.hist["Week"].max()
    fstart = pd.Timestamp(horizon_start) if horizon_start is not None else last + pd.Timedelta(weeks=1)
    windows = {"Last 13 known weeks": last - pd.Timedelta(weeks=h - 1),
               "Same season last year": fstart - pd.Timedelta(weeks=52)}
    summary, allm = [], []
    for name, start in windows.items():
        end = start + pd.Timedelta(weeks=h - 1)
        bt_parts, test_rows = [], []
        for s in ds.series:
            g = _active(ds.get(s))
            tr, te = g[g.index < start], g[(g.index >= start) & (g.index <= end)]
            if len(tr) < 20 or te.empty:
                continue
            b = backtest_series(tr, methods, h)
            if len(b):
                b.insert(0, "Series", s)
                bt_parts.append(b)
            base = make_ctx(tr, te.index, future_prices(tr, len(te)))
            base["_memo"] = {}
            for m in methods:
                c = dict(base, params={}, fallbacks=[])
                f = run(m, tr["Sales_units"].values, len(te), c)
                fb = "; ".join(c["fallbacks"])
                for i in range(len(te)):
                    test_rows.append((s, te.index[-1], te.index[i], i + 1, te["Sales_units"].iloc[i], m, f[i], fb))
        test = pd.DataFrame(test_rows, columns=["Series", "origin", "Week", "step", "actual", "method",
                                                "forecast", "fallback"])
        tm = metrics(test, by=("Series", "method"))
        tm.insert(0, "window", name)
        allm.append(tm)
        if bt_parts:
            sel = select(metrics(pd.concat(bt_parts), by=("Series", "method")), True, candidates)
            chosen = dict(zip(sel["Series"], sel["best_method"]))
        else:
            chosen = {}
        cand = list(candidates or CANDIDATES)
        for s in tm["Series"].unique():
            t = tm[tm["Series"] == s].set_index("method")
            c = chosen.get(s)
            note = "" if c else "no earlier backtest possible → SES"
            c = c or "ses"
            best = t.loc[t.index.isin(cand), "MAPE"].idxmin()
            off = (official or {}).get(s)
            summary.append(dict(
                window=name, window_start=start.date(), window_end=end.date(), Series=s,
                chosen_method=c, chosen_MAPE=t.loc[c, "MAPE"], chosen_Bias=t.loc[c, "Bias"],
                chosen_fallback=t.loc[c, "Fallback_note"], note=note,
                official_method=off, official_MAPE=t.loc[off, "MAPE"] if off in t.index else np.nan,
                hindsight_best=best, hindsight_best_MAPE=t.loc[best, "MAPE"],
                naive_MAPE=t.loc["naive", "MAPE"] if "naive" in t.index else np.nan))
    return pd.DataFrame(summary), pd.concat(allm, ignore_index=True)


def forecast_series(g: pd.DataFrame, method: str, weeks, price_mode: str = "reference",
                    future_price=None) -> pd.DataFrame:
    """Final forecast from all available history (retrained on every known week)."""
    g = _active(g)
    weeks = pd.DatetimeIndex(weeks)
    h = len(weeks)
    fp = np.asarray(future_price, dtype=float) if future_price is not None else future_prices(g, h, price_mode)
    ctx = make_ctx(g, weeks, fp)
    f = run(method, g["Sales_units"].values, h, ctx)
    return pd.DataFrame({"Week": weeks, "forecast": f, "assumed_price": fp, "method": method,
                         "fallback": "; ".join(ctx.get("fallbacks", []))})
