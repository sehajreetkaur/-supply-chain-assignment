"""Price-cut analysis: reference price, baseline at the reference price, uplift vs break-even.

Definitions
-----------
reference price  Regular shelf price: centred 13-week rolling median of the price in weeks
                 that are not deep discounts (two-pass, so promotions do not drag it down).
promo week       Price at least `depth` (default 15 %) below the reference price.
baseline units   Units we would have sold at the reference price in that week. Two estimates:
                   * local   - median units of nearby (+-6 weeks) regular-price, non-event weeks,
                               times the product's Black-Friday / pre-Christmas multiplier when the
                               week falls in one of those windows (we sell more before the holidays
                               anyway - that part of the lift is not caused by the price cut)
                   * model   - log-log regression with season and event terms, price set to ref
                 Alternative baselines for a robustness check (`baseline_comparison`):
                   * plain    - the same local median without the holiday adjustment
                   * holiday  - holiday-matched: median of regular-price weeks of the same kind
                                (Black Friday / pre-Christmas / normal) within +-13 weeks, else the
                                same window in the other year
                   * model    - the price regression above
break-even uplift  Extra units needed to keep revenue (or gross profit) unchanged:
                   revenue: ref/p - 1      profit: (ref - c)/(p - c) - 1, c = unit cost
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .data import Dataset


def reference_price(price: pd.Series, depth: float = 0.15, window: int = 13) -> pd.Series:
    p = price.astype(float)
    first = p.rolling(window, center=True, min_periods=3).median()
    regular = p.where(p >= (1 - depth) * first)
    ref = regular.rolling(window, center=True, min_periods=3).median()
    return ref.fillna(first).ffill().bfill()


def annotate(ds: Dataset, depth: float = 0.15) -> pd.DataFrame:
    """Per-week table with reference price, discount, promo flag and baselines."""
    out = []
    for s in ds.series:
        g = ds.get(s).copy()
        g = g[g["active"] == 1]
        g["ref_price"] = reference_price(g["Price"], depth)
        g["discount"] = 1 - g["Price"] / g["ref_price"]
        g["promo"] = (g["discount"] >= depth).astype(int)
        normal = (g["promo"] == 0) & (g["bf"] == 0) & (g["xmas"] == 0) & (g["outlier"] == 0)
        y = g["Sales_units"].where(normal)
        g["baseline_local"] = y.rolling(13, center=True, min_periods=3).median().ffill().bfill()
        g["baseline_plain"] = g["baseline_local"]
        g["baseline_holiday"] = _holiday_matched(g)
        out.append(g.reset_index())
    wk = pd.concat(out, ignore_index=True)
    wk = _add_model_baseline(wk)
    wk["baseline_local"] = wk["baseline_local"] * wk["event_mult"]
    wk["baseline_holiday"] = wk["baseline_holiday"].fillna(wk["baseline_local"])
    return wk


def _holiday_matched(g: pd.DataFrame, window: int = 13) -> np.ndarray:
    """Median of regular-price weeks of the same kind (Black Friday / pre-Christmas / normal)
    within +-`window` weeks; for holiday weeks without such neighbours, the same window in any
    year. NaN when nothing comparable exists (filled with the current baseline later)."""
    kind = np.select([g["bf"] == 1, g["xmas"] == 1], ["bf", "xmas"], "none")
    regular = ((g["promo"] == 0) & (g["outlier"] == 0) & g["Sales_units"].notna()).values
    y = g["Sales_units"].values
    pos = np.arange(len(g))
    out = np.full(len(g), np.nan)
    for i in range(len(g)):
        same = regular & (kind == kind[i]) & (pos != i)
        near = same & (np.abs(pos - i) <= window)
        if near.sum() >= 2:
            out[i] = np.median(y[near])
        elif kind[i] != "none" and same.sum() >= 1:
            out[i] = np.median(y[same])
    return out


def _add_model_baseline(wk: pd.DataFrame) -> pd.DataFrame:
    """Pooled (both regions) log-log demand model per product group."""
    wk = wk.copy()
    wk["baseline_model"] = np.nan
    wk["elasticity"] = np.nan
    wk["event_mult"] = 1.0
    for prod, g in wk.groupby("Product"):
        g = g[(g["Sales_units"] > 0) & (g["Price"] > 0)].copy()
        if len(g) < 30:
            continue
        g["ly"] = np.log(g["Sales_units"])
        g["lp"] = np.log(g["Price"] / g["ref_price"])
        g["lref"] = np.log(g["ref_price"])
        g["q"] = g["Week"].dt.quarter.astype(str)
        g["t"] = (g["Week"] - g["Week"].min()).dt.days / 365.25
        try:
            m = smf.ols("ly ~ C(Region) + lp + lref + bf + xmas + C(q) + t", data=g).fit()
        except Exception:
            continue
        cf = g.copy(); cf["lp"] = 0.0
        resid_med = 0.0  # median back-transform (exp of mean log) -> unbiased for the median
        wk.loc[g.index, "baseline_model"] = np.exp(m.predict(cf) + resid_med)
        rows = wk["Product"] == prod
        wk.loc[rows, "elasticity"] = m.params["lp"]
        # holiday lift at regular price, bounded so a noisy estimate cannot dominate
        mult = np.exp(m.params["bf"] * wk.loc[rows, "bf"] + m.params["xmas"] * wk.loc[rows, "xmas"])
        wk.loc[rows, "event_mult"] = np.clip(mult, 0.5, 3.0)
    return wk


def elasticities(wk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for prod, g in wk.groupby("Product"):
        g = g[(g["Sales_units"] > 0)].copy()
        g["ly"] = np.log(g["Sales_units"]); g["lp"] = np.log(g["Price"] / g["ref_price"])
        g["lref"] = np.log(g["ref_price"])
        g["q"] = g["Week"].dt.quarter.astype(str)
        g["t"] = (g["Week"] - g["Week"].min()).dt.days / 365.25
        m = smf.ols("ly ~ C(Region) + lp + lref + bf + xmas + C(q) + t", data=g).fit()
        lo, hi = m.conf_int().loc["lp"]
        rows.append(dict(Product=prod, elasticity=m.params["lp"], ci_low=lo, ci_high=hi,
                         bf_multiplier=np.exp(m.params["bf"]), xmas_multiplier=np.exp(m.params["xmas"]),
                         south_vs_north=np.exp(m.params.get("C(Region)[T.South]", 0.0)),
                         r2=m.rsquared, n=int(m.nobs), promo_weeks=int(g["promo"].sum()),
                         promo_share=g["promo"].mean()))
    return pd.DataFrame(rows)


def promo_events(wk: pd.DataFrame, margin: float = 0.40, baseline: str = "baseline_local") -> pd.DataFrame:
    """One row per promo week with the revenue and profit test.

    margin = gross margin at the reference price (unit cost c = (1 - margin) * ref).
    """
    ev = wk[wk["promo"] == 1].copy()
    nxt = wk.sort_values("Week").groupby("Series")
    wk = wk.assign(next_units=nxt["Sales_units"].shift(-1), next_base=nxt[baseline].shift(-1),
                   next_promo=nxt["promo"].shift(-1))
    ev = ev.join(wk[["next_units", "next_base", "next_promo"]])
    b = ev[baseline]
    ev["baseline"] = b
    ev["extra_units"] = ev["Sales_units"] - b
    ev["uplift"] = ev["Sales_units"] / b - 1
    ev["breakeven_rev"] = ev["ref_price"] / ev["Price"] - 1
    c = (1 - margin) * ev["ref_price"]
    ev["breakeven_profit"] = np.where(ev["Price"] > c, (ev["ref_price"] - c) / (ev["Price"] - c) - 1, np.inf)
    ev["rev_promo"] = ev["Sales_units"] * ev["Price"]
    ev["rev_base"] = b * ev["ref_price"]
    ev["rev_gain"] = ev["rev_promo"] - ev["rev_base"]
    ev["profit_promo"] = ev["Sales_units"] * (ev["Price"] - c)
    ev["profit_base"] = b * (ev["ref_price"] - c)
    ev["profit_gain"] = ev["profit_promo"] - ev["profit_base"]
    # post-promo dip: next regular week below its baseline -> demand pulled forward
    ev["post_dip"] = np.where(ev["next_promo"] == 0, ev["next_units"] / ev["next_base"] - 1, np.nan)
    ev["pays_revenue"] = ev["rev_gain"] > 0
    ev["pays_profit"] = ev["profit_gain"] > 0
    ev["event"] = np.select([ev["bf"] == 1, ev["xmas"] == 1], ["Black Friday", "pre-Christmas"], "")
    cols = ["Series", "Region", "Product", "Week", "event", "Price", "ref_price", "discount", "Sales_units",
            "baseline", "baseline_local", "baseline_model", "extra_units", "uplift", "breakeven_rev",
            "breakeven_profit", "rev_promo", "rev_base", "rev_gain", "profit_gain", "pays_revenue",
            "pays_profit", "post_dip"]
    return ev[cols].reset_index(drop=True)


def promo_summary(ev: pd.DataFrame) -> pd.DataFrame:
    if ev.empty:
        return pd.DataFrame()
    g = ev.groupby("Series")
    return pd.DataFrame({
        "promo_weeks": g.size(),
        "avg_discount": g["discount"].mean(),
        "avg_uplift": g["uplift"].median(),
        "avg_breakeven_rev": g["breakeven_rev"].median(),
        "share_pays_revenue": g["pays_revenue"].mean(),
        "share_pays_profit": g["pays_profit"].mean(),
        "rev_gain_total": g["rev_gain"].sum(),
        "profit_gain_total": g["profit_gain"].sum(),
        "avg_post_dip": g["post_dip"].median(),
    }).reset_index()


def discount_curve(wk: pd.DataFrame, product: str, margin: float = 0.40) -> pd.DataFrame:
    """Model-implied uplift and break-even for discounts 0..60 % (constant elasticity)."""
    e = wk.loc[wk["Product"] == product, "elasticity"].dropna()
    if e.empty:
        return pd.DataFrame()
    e = float(e.iloc[0])
    d = np.linspace(0, 0.6, 61)
    p = 1 - d
    uplift = p ** e - 1
    be_rev = 1 / p - 1
    c = 1 - margin
    be_prof = np.where(p > c, (1 - c) / np.maximum(p - c, 1e-9) - 1, np.nan)
    return pd.DataFrame(dict(discount=d, uplift=uplift, breakeven_rev=be_rev, breakeven_profit=be_prof,
                             rev_index=p * (1 + uplift), profit_index=(p - c) * (1 + uplift) / (1 - c)))


# =========================================================================== robustness checks
BASELINES = {
    "baseline_local": "Local median × holiday lift (current)",
    "baseline_plain": "Local median (no holiday adjustment)",
    "baseline_holiday": "Holiday-matched weeks",
    "baseline_model": "Price regression",
}


def baseline_comparison(wk: pd.DataFrame, margin: float = 0.5) -> pd.DataFrame:
    """Promotion verdict per series under each baseline, and whether the conclusion agrees."""
    rows = []
    for b, label in BASELINES.items():
        ev = promo_events(wk, margin=margin, baseline=b)
        ev = ev[np.isfinite(ev["baseline"]) & ev["Sales_units"].notna()]
        for s, g in ev.groupby("Series"):
            rows.append(dict(
                Series=s, Product=str(g["Product"].iloc[0]), baseline=label, promo_weeks=len(g),
                median_uplift=g["uplift"].median(), share_pays_revenue=g["pays_revenue"].mean(),
                share_pays_profit=g["pays_profit"].mean(), rev_gain_total=g["rev_gain"].sum(),
                profit_gain_total=g["profit_gain"].sum(),
                verdict_revenue="gains" if g["rev_gain"].sum() > 0 else "loses",
                verdict_profit="gains" if g["profit_gain"].sum() > 0 else "loses"))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    agree = out.groupby("Series").agg(rev_n=("verdict_revenue", "nunique"),
                                      prof_n=("verdict_profit", "nunique"))
    out["same_conclusion"] = out["Series"].map((agree["rev_n"] == 1) & (agree["prof_n"] == 1))
    return out


def margin_sensitivity(wk: pd.DataFrame, margins=(0.3, 0.4, 0.5, 0.6),
                       baseline: str = "baseline_local") -> pd.DataFrame:
    """Do price cuts pay in gross profit at each margin? Per series and per product group."""
    rows = []
    for m in margins:
        ev = promo_events(wk, margin=m, baseline=baseline)
        ev = ev[ev["Sales_units"].notna()]
        groups = [(s, g) for s, g in ev.groupby("Series")]
        groups += [(f"Group {p}", g) for p, g in ev.groupby("Product")]
        for name, g in groups:
            rows.append(dict(level="series" if not name.startswith("Group") else "group", name=name,
                             Product=str(g["Product"].iloc[0]), margin=m, promo_weeks=len(g),
                             share_pays_profit=g["pays_profit"].mean(),
                             profit_gain_total=g["profit_gain"].sum(),
                             pays_overall=bool(g["profit_gain"].sum() > 0)))
    return pd.DataFrame(rows)


def max_breakeven_discount(elasticity: float, margin: float, step: float = 0.001) -> float:
    """Largest discount at which gross profit is not below the regular-price profit, for a
    constant-elasticity demand curve. Profit index = (1-d-c)/(1-c) * (1-d)^e, c = 1 - margin."""
    c = 1 - margin
    best = 0.0
    for d in np.arange(step, margin, step):
        if (1 - d - c) / (1 - c) * (1 - d) ** elasticity >= 1:
            best = d
    return float(best)


def discount_advice(wk: pd.DataFrame, el: pd.DataFrame, margins=(0.3, 0.4, 0.5, 0.6),
                    bands=(0.15, 0.25, 0.35, 0.45, 1.0)) -> pd.DataFrame:
    """Maximum discount that still breaks even on profit, per margin, for every group with a
    significantly negative elasticity: (a) from the elasticity, (b) from the observed promotion
    weeks (deepest discount band where at least half of the weeks paid in profit)."""
    rows = []
    groups = el[el["ci_high"] < 0]
    for _, r in groups.iterrows():
        p = str(r["Product"])
        for m in margins:
            ev = promo_events(wk[wk["Product"].astype(str) == p], margin=m)
            ev = ev[ev["Sales_units"].notna()]
            ev["band"] = pd.cut(ev["discount"], list(bands), include_lowest=True)
            share = ev.groupby("band", observed=False)["pays_profit"].mean()
            ok = [b for b, v in share.items() if np.isfinite(v) and v >= 0.5]
            obs = f"up to {ok[-1].right:.0%}" if ok else "none"
            obs = obs.replace("up to 100%", "any depth")
            rows.append(dict(Product=p, elasticity=float(r["elasticity"]), margin=m,
                             max_discount_elasticity=max_breakeven_discount(float(r["elasticity"]), m),
                             max_discount_observed=obs))
    return pd.DataFrame(rows)
