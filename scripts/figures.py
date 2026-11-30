"""Report figures (PNG) from the pipeline results. Called by run_pipeline.py.

Every chart is generic: series are picked by rules (highest share, lowest / highest volatility,
largest promotion) rather than by name, so the same script works on new data.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hhdp import HORIZON, data as D, promo as P  # noqa: E402
from hhdp.models import METHODS, SHORT  # noqa: E402

C_UNITS, C_PROMO, C_PRICE, C_FCST, C_OTHER, C_BAD, C_EVENT = (
    "#2F6690", "#E07A1F", "#5B5B5B", "#3A7D44", "#9DB4C0", "#B23A48", "#C9A227")
REGION_COLORS = ["#2F6690", "#9DB4C0", "#3A7D44", "#E07A1F"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "xtick.color": "#444", "ytick.color": "#444",
})


def _bands(ax, weeks, flags):
    for col in ("bf", "xmas"):
        on = flags[col].values == 1
        w = pd.to_datetime(pd.Series(weeks)).values
        i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                ax.axvspan(w[i] - np.timedelta64(3, "D"), w[j] + np.timedelta64(4, "D"),
                           color=C_EVENT, alpha=0.18, lw=0, zorder=0)
                i = j + 1
            else:
                i += 1


def _datefmt(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))


def _save(fig, out: Path, name: str):
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- data
def fig_data_overview(ds, out):
    """Heat map of weekly units per series with data-quality markers."""
    piv = ds.hist.pivot(index="Series", columns="Week", values="Sales_units").reindex(ds.series)
    pm = ds.hist.pivot(index="Series", columns="Week", values="price_imputed").reindex(ds.series)
    ol = ds.hist.pivot(index="Series", columns="Week", values="outlier").reindex(ds.series)
    act = ds.hist.pivot(index="Series", columns="Week", values="active").reindex(ds.series)
    z = np.log10(piv.where(act == 1).values + 1)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    im = ax.imshow(z, aspect="auto", cmap="Blues", interpolation="nearest")
    for (i, j) in zip(*np.where(act.values == 0)):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#eee", lw=0))
    yi, xi = np.where(pm.values == 1)
    ax.scatter(xi, yi, marker="x", color=C_BAD, s=40, lw=2, label="price missing (last known price used)")
    yi, xi = np.where(ol.values == 1)
    ax.scatter(xi, yi, marker="o", facecolor="none", edgecolor=C_PROMO, s=36, lw=1.5,
               label="unusual week (robust z > 3.5)")
    yi, xi = np.where((piv.values == 0) & (act.values == 1))
    ax.scatter(xi, yi, marker="s", color="black", s=22, label="zero sales after launch")
    ax.set_yticks(range(len(ds.series)), ds.series)
    weeks = pd.DatetimeIndex(piv.columns)
    ticks = [i for i, w in enumerate(weeks) if w.month in (1, 4, 7, 10) and w.day <= 7]
    ax.set_xticks(ticks, [weeks[i].strftime("%b %y") for i in ticks])
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("units / week (log)")
    cb.set_ticks([1, 2, 3], labels=["10", "100", "1,000"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=10)
    ax.set_title("Weekly units per series · grey = not yet listed")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, out, "01_data_overview.png")


# --------------------------------------------------------------------------- history
def fig_share(ds, out):
    h = ds.hist
    t = h.groupby(["Product", "Region"])["Sales_units"].sum().unstack()
    t = t.loc[t.sum(axis=1).sort_values().index]
    summ = D.series_summary(ds)
    cv = summ.groupby("Product")["CV"].mean()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    left = np.zeros(len(t))
    for i, r in enumerate(t.columns):
        ax.barh([f"Group {p}" for p in t.index], t[r] / 1000, left=left, color=REGION_COLORS[i], label=r)
        left += t[r].values / 1000
    tot = t.sum(axis=1)
    for k, (p, v) in enumerate(tot.items()):
        ax.text(v / 1000 + 2, k, f"{v / tot.sum():.0%} · CV {cv[p]:.2f}", va="center", fontsize=10.5)
    ax.set_xlabel("Units sold, thousand (Jul 2020 – Apr 2022)")
    ax.set_xlim(0, tot.max() / 1000 * 1.45)
    ax.legend(loc="lower right")
    ax.set_title("Share of units and volatility (CV) by group")
    _save(fig, out, "02_share.png")


def fig_groups(ds, wk, out):
    """Small multiples: weekly units per product group (regions summed), promo weeks orange."""
    prods = sorted(ds.hist["Product"].unique(), key=lambda p: (len(p), p))
    fig, axes = plt.subplots(len(prods), 1, figsize=(12, 1.55 * len(prods) + 0.6), sharex=True)
    for ax, p in zip(np.atleast_1d(axes), prods):
        h = ds.hist[ds.hist["Product"] == p].groupby("Week")["Sales_units"].sum()
        pr = wk[wk["Product"] == p].groupby("Week")["promo"].max().reindex(h.index).fillna(0)
        fl = D.event_flags(pd.Series(h.index)).set_index(h.index)
        _bands(ax, h.index, fl)
        ax.bar(h.index, h.where(pr == 0), width=6, color=C_UNITS)
        ax.bar(h.index, h.where(pr == 1), width=6, color=C_PROMO)
        ax.set_ylabel(f"Group {p}", rotation=0, ha="right", va="center", fontweight="bold")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1000:.0f}k" if h.max() >= 5000 else f"{v / 1000:.1f}k"))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.tick_params(axis="y", labelsize=9)
    _datefmt(axes[-1])
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=C_UNITS, label="regular price"),
                            Patch(color=C_PROMO, label="price cut ≥ 15%"),
                            Patch(color=C_EVENT, alpha=.4, label="Black Friday / pre-Christmas")],
                   ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=10)
    axes[0].set_title("Weekly units by product group (North + South)", pad=30)
    _save(fig, out, "03_groups.png")


def fig_steady_spiky(ds, wk, out):
    summ = D.series_summary(ds)
    full = summ[summ["Active_weeks"] == summ["Weeks"].max()]
    steady = full.loc[full["CV"].idxmin(), "Series"]
    spiky = full.loc[full["CV"].idxmax(), "Series"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=False)
    for ax, s, lab in zip(axes, (steady, spiky), ("Steady seller", "Spiky seller")):
        g = ds.get(s)
        w = wk[wk["Series"] == s].set_index("Week")
        _bands(ax, g.index, g[["bf", "xmas"]])
        ax.bar(g.index, g["Sales_units"].where(w["promo"] == 0), width=6, color=C_UNITS)
        ax.bar(g.index, g["Sales_units"].where(w["promo"] == 1), width=6, color=C_PROMO)
        a2 = ax.twinx()
        a2.plot(g.index, g["Price"], color=C_PRICE, lw=1.2)
        a2.set_ylim(0, g["Price"].max() * 1.6)
        a2.set_ylabel("price €", color=C_PRICE)
        a2.spines["top"].set_visible(False)
        cv = summ.set_index("Series").loc[s, "CV"]
        ax.set_title(f"{lab}: {s} (CV {cv:.2f})")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0].set_ylabel("units / week")
    _save(fig, out, "04_steady_spiky.png")


# --------------------------------------------------------------------------- price cuts
def responsive(ev, el):
    """Price-cut weeks of groups whose price elasticity is significantly negative (generic rule):
    in the other groups, average-price moves reflect season or product mix, not promotions."""
    ok = set(el.loc[el["ci_high"] < 0, "Product"].astype(str))
    return ev[ev["Product"].astype(str).isin(ok)], sorted(ok)


def fig_promo_scatter(ev, el, out):
    fig, ax = plt.subplots(figsize=(6.6, 5))
    ev, groups = responsive(ev, el)
    e = ev[np.isfinite(ev["uplift"]) & np.isfinite(ev["breakeven_rev"])]
    col = np.where(e["pays_profit"], C_FCST, np.where(e["pays_revenue"], C_PROMO, C_BAD))
    regions = sorted(e["Region"].unique())
    for k, r in enumerate(regions):
        m = (e["Region"] == r).values
        ax.scatter(e["breakeven_rev"][m] * 100, e["uplift"][m] * 100, c=col[m], s=46,
                   marker="o" if k == 0 else "^", edgecolor="white", lw=.6, label=r, alpha=.9)
    hol = e["event"].fillna("") != ""
    ax.scatter(e["breakeven_rev"][hol] * 100, e["uplift"][hol] * 100, s=150, facecolor="none",
               edgecolor="black", lw=1, label="holiday window")
    lim = 160
    ax.plot([0, lim], [0, lim], color="#333", lw=1, ls="--")
    ax.text(lim * .97, lim * 1.05, "break-even (revenue)", ha="right", fontsize=9, color="#333")
    ax.axhline(0, color="#bbb", lw=.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(-100, 480)
    ax.set_xlabel("Extra units needed to keep revenue, %")
    ax.set_ylabel("Extra units achieved, %")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
         ((C_FCST, "paid in profit"), (C_PROMO, "revenue only"), (C_BAD, "did not pay"))]
    h += [Line2D([], [], marker=m, ls="", color="#777", label=r) for m, r in zip("o^", regions)]
    h += [Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="black",
                 markersize=10, label="holiday window")]
    ax.legend(handles=h, fontsize=9, loc="upper left", ncol=2)
    ax.set_title(f"Every price-cut week, groups {' & '.join(groups)}: uplift vs needed")
    _save(fig, out, "05_promo_scatter.png")


def fig_depth(ev, el, out):
    ev, groups = responsive(ev, el)
    e = ev[np.isfinite(ev["uplift"])].copy()
    bins = [0.15, 0.25, 0.35, 0.45, 1.0]
    labels = ["15–25%", "25–35%", "35–45%", ">45%"]
    e["bin"] = pd.cut(e["discount"], bins, labels=labels, include_lowest=True)
    t = e.groupby("bin", observed=False).agg(n=("uplift", "size"), rev=("pays_revenue", "mean"),
                                             prof=("pays_profit", "mean"), upl=("uplift", "median"),
                                             need=("breakeven_rev", "median"))
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    x = np.arange(len(t))
    ax.bar(x - .2, t["rev"] * 100, .4, color=C_PROMO, label="paid in revenue")
    ax.bar(x + .2, t["prof"] * 100, .4, color=C_FCST, label="paid in profit")
    for i, r in enumerate(t.itertuples()):
        ax.text(i - .2, r.rev * 100 + 2, f"{r.rev:.0%}", ha="center", fontsize=10)
        ax.text(i + .2, r.prof * 100 + 2, f"{r.prof:.0%}", ha="center", fontsize=10)
        ax.text(i, -14, f"n={r.n}", ha="center", fontsize=9, color="#666")
    ax.set_xticks(x, t.index)
    ax.set_ylim(-18, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Discount vs regular price")
    ax.set_ylabel("% of price-cut weeks that paid off")
    ax.legend(loc="upper right")
    ax.set_title(f"Deeper cuts stop paying (groups {' & '.join(groups)})")
    _save(fig, out, "06_discount_depth.png")


def fig_promo_case(wk, ev, el, out):
    """Waterfall for the price-cut week with the most extra units: normal → holiday → price cut."""
    top = ev.loc[ev["extra_units"].idxmax()]
    rows = ev[(ev["Product"] == top["Product"]) & (ev["Week"] == top["Week"])].sort_values("Region")
    fig, axes = plt.subplots(1, len(rows), figsize=(6.2 * len(rows) / 1.4, 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (_, r) in zip(axes, rows.iterrows()):
        w = wk[(wk["Series"] == r["Series"]) & (wk["Week"] == r["Week"])].iloc[0]
        normal = r["baseline"] / w["event_mult"]
        holiday = r["baseline"] - normal
        extra = r["Sales_units"] - r["baseline"]
        steps = [("regular week", 0, normal, C_UNITS), ("holiday lift", normal, holiday, C_EVENT),
                 ("price cut", r["baseline"], extra, C_PROMO), ("actual", 0, r["Sales_units"], "#333")]
        for i, (lab, b, v, c) in enumerate(steps):
            ax.bar(i, v, bottom=b, color=c, width=.62)
            ax.text(i, b + v + r["Sales_units"] * .02, f"{v:,.0f}", ha="center", fontsize=10.5)
        ax.set_xticks(range(4), [s[0] for s in steps], fontsize=10)
        ax.set_title(f"{r['Series']} · {r['Week']:%d %b %Y} · −{r['discount']:.0%}")
        need = r["breakeven_rev"]
        ax.text(0.02, 0.97, f"uplift {r['uplift']:+.0%} vs needed {need:+.0%} (revenue)\n"
                            f"revenue {r['rev_gain']:+,.0f} € · profit {r['profit_gain']:+,.0f} €",
                transform=ax.transAxes, va="top", fontsize=9.5, color="#333")
    axes[0].set_ylabel("units")
    axes[0].set_ylim(0, rows["Sales_units"].max() * 1.25)
    _save(fig, out, "07_promo_case.png")
    return rows


def fig_margin(wk, out, products=None):
    el = P.elasticities(wk)
    products = products or [str(p) for p in el.loc[el["ci_high"] < 0, "Product"]]
    ms = np.arange(0.25, 0.71, 0.05)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for k, p in enumerate(products):
        y = [P.promo_events(wk[wk["Product"] == p], margin=m)["profit_gain"].sum() / 1000 for m in ms]
        ax.plot(ms * 100, y, marker="o", color=[C_UNITS, C_PROMO, C_FCST][k % 3], label=f"Group {p}")
    ax.axhline(0, color="#333", lw=1)
    ax.axvline(50, color="#999", ls=":", lw=1)
    ax.text(50.5, ax.get_ylim()[0] * .9, "assumed\n50%", fontsize=9, color="#666")
    ax.set_xlabel("Gross margin at regular price, %")
    ax.set_ylabel("Gross profit vs regular price, k€ (all cuts)")
    ax.legend()
    ax.set_title("Profit effect of all price cuts depends on the margin")
    _save(fig, out, "08_margin_sensitivity.png")


# --------------------------------------------------------------------------- forecasting
def fig_accuracy(ds, met, sel, out):
    mat = met.pivot(index="Series", columns="method", values="MAPE")[list(METHODS)].reindex(ds.series)
    fig, ax = plt.subplots(figsize=(0.82 * len(mat.columns) + 1.6, 4.9))
    z = np.minimum(mat.values, 1.2)
    ax.imshow(z, cmap="RdYlGn_r", vmin=0.35, vmax=1.0, aspect="auto")
    best = sel.set_index("Series")["best_method"]
    for i, s in enumerate(mat.index):
        for j, m in enumerate(mat.columns):
            v = mat.iloc[i, j]
            ax.text(j, i, f"{v:.0%}" if v < 10 else ">999%", ha="center", va="center", fontsize=9,
                    fontweight="bold" if best.get(s) == m else "normal")
            if best.get(s) == m:
                ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92, fill=False, lw=2.2, ec="black"))
    ax.set_xticks(range(len(mat.columns)), [SHORT[m] for m in mat.columns], rotation=35, ha="right",
                  fontsize=10)
    ax.set_yticks(range(len(mat.index)), mat.index)
    ax.set_title("Backtest MAPE (13-week horizon) · box = chosen")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, out, "09_accuracy.png")


def fig_bias(met, sel, out):
    t = met.groupby("method")[["MAPE", "Bias"]].mean().reindex(list(METHODS))
    t = t.drop(index=["naive", "recent_mean"])  # off the scale for the launch series
    fig, ax = plt.subplots(figsize=(5.4, 0.3 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.barh(y, t["Bias"] * 100, color=np.where(t["Bias"] > 0, C_PROMO, C_UNITS))
    for i, (m, r) in enumerate(t.iterrows()):
        ax.text(r["Bias"] * 100 - 1, i, f"{r['Bias']:+.0%}", ha="right", va="center", fontsize=10)
    ax.axvline(0, color="#333", lw=1)
    ax.set_yticks(y, [SHORT[m] for m in t.index])
    ax.invert_yaxis()
    ax.set_xlim(min(-60, t["Bias"].min() * 100 - 12), max(10, t["Bias"].max() * 100 + 12))
    ax.set_xlabel("← too low · bias, % of actual units · too high →")
    ax.set_title("All methods forecast below total volume")
    _save(fig, out, "10_bias.png")


def fig_forecast(ds, fc, out):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.2), sharex=True)
    for ax, s in zip(axes.T.flatten(), ds.series):
        g = ds.get(s).tail(52)
        f = fc[fc["Series"] == s]
        ly = ds.get(s)["Sales_units"].reindex(f["Week"] - pd.Timedelta(weeks=52)).values
        ax.plot(g.index, g["Sales_units"], color=C_UNITS, lw=1)
        ax.plot(f["Week"], ly, color=C_OTHER, lw=1, ls=":")
        ax.plot(f["Week"], f["forecast"], color=C_FCST, lw=2.2)
        ax.axvspan(f["Week"].iloc[0] - pd.Timedelta(days=3), f["Week"].iloc[-1] + pd.Timedelta(days=3),
                   color=C_FCST, alpha=.07, lw=0)
        ax.set_title(f"{s} · {SHORT[f['method'].iloc[0]]}", fontsize=10.5)
        ax.tick_params(labelsize=8.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[4, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=C_UNITS, label="actual (last 52 weeks)"),
                        Line2D([], [], color=C_OTHER, ls=":", label="same weeks last year"),
                        Line2D([], [], color=C_FCST, lw=2.2, label=f"forecast, next {HORIZON} weeks")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), fontsize=11)
    fig.tight_layout()
    _save(fig, out, "11_forecast.png")


def fig_scenarios(ds, sc, out):
    """History + low / central / high scenarios for series with a level shift."""
    if sc is None or sc.empty:
        return
    ss = list(dict.fromkeys(sc["Series"]))
    fig, axes = plt.subplots(1, len(ss), figsize=(6.2 * len(ss), 3.6), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), ss):
        g = ds.get(s)
        g = g[g["active"] == 1].tail(40)
        x = sc[sc["Series"] == s]
        ax.bar(g.index, g["Sales_units"], width=6, color=C_UNITS, label="actual")
        ax.fill_between(x["Week"], x["low"], x["high"], color=C_OTHER, alpha=.35, lw=0, label="low – high")
        ax.plot(x["Week"], x["high"], color=C_PROMO, lw=1.6, ls="--", label=f"high: {x['high_basis'].iloc[0]}")
        ax.plot(x["Week"], x["low"], color=C_UNITS, lw=1.6, ls="--", label=f"low: {x['low_basis'].iloc[0]}")
        ax.plot(x["Week"], x["central"], color=C_FCST, lw=2.4, label="central = official forecast")
        ax.set_title(f"{s}: 13 weeks low {x['low'].sum():,.0f} · central {x['central'].round().sum():,.0f} · "
                     f"high {x['high'].sum():,.0f}", fontsize=11)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    np.atleast_1d(axes)[0].set_ylabel("units / week")
    np.atleast_1d(axes)[0].legend(fontsize=8.5, loc="upper left")
    _save(fig, out, "12_scenarios.png")


def make_figures(ds, R, fc, out: Path, sc=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig_data_overview(ds, out)
    fig_share(ds, out)
    fig_groups(ds, R.weeks, out)
    fig_steady_spiky(ds, R.weeks, out)
    fig_promo_scatter(R.events, R.elasticity, out)
    fig_depth(R.events, R.elasticity, out)
    fig_promo_case(R.weeks, R.events, R.elasticity, out)
    fig_margin(R.weeks, out)
    fig_accuracy(ds, R.metrics, R.selection, out)
    fig_bias(R.metrics, R.selection, out)
    fig_forecast(ds, fc, out)
    fig_scenarios(ds, sc, out)
