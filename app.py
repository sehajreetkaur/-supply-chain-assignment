"""Hafen & Home demand planning suite (Streamlit).

    streamlit run app.py

Five tabs, one per planner question:
  1 Data check         can I trust the data?
  2 Sales history      what sells, when and where?
  3 Price cuts         did the discount pay for itself?
  4 Forecast accuracy  which method would have been right?
  5 Forecast           what do we take to the buying meeting?

All analysis lives in the `hhdp` package; this file only arranges it. Nothing here refers to a
specific product: every message is derived from the data the planner loads.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from hhdp import HORIZON, backtest as B, data as D, pipeline as PL, promo as P
from hhdp.models import METHODS

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sales_price_long.csv"
PRECOMPUTED = ROOT / "data" / "precomputed_backtest.csv"   # optional, browser build only
OUTLOOK = 52

# colours: one accent for "this series / forecast", one for price cuts, greys for context
C_UNITS = "#2F6690"
C_PROMO = "#E07A1F"
C_PRICE = "#5B5B5B"
C_FCST = "#3A7D44"
C_OTHER = "#9DB4C0"
C_BAD = "#B23A48"
METHOD_COLORS = {"naive": "#9E9E9E", "ses": "#7B6D8D", "trend": "#C9A227", "seasonal": "#2F6690",
                 "price": "#E07A1F", "combo": "#3A7D44"}

st.set_page_config(page_title="Hafen & Home · Demand planning", page_icon="📦", layout="wide")


# =========================================================================== data + caching
@st.cache_data(show_spinner=False)
def load(blobs: tuple[bytes, ...], names: tuple[str, ...]) -> D.Dataset:
    return D.prepare(D.load(*blobs, names=list(names)))


@st.cache_data(show_spinner=False)
def backtest(blobs, names) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ds = load(blobs, names)
    bt = None
    if PRECOMPUTED.exists() and _is_sample(blobs):
        bt = pd.read_csv(PRECOMPUTED, parse_dates=["origin", "Week"])
    if bt is None:
        bt = B.backtest_all(ds)
    met = B.metrics(bt, by=("Series", "method"))
    sel = B.select(met)
    return bt, met, sel


@st.cache_data(show_spinner=False)
def promo(blobs, names, margin: float, depth: float):
    ds = load(blobs, names)
    wk = P.annotate(ds, depth=depth)
    ev = P.promo_events(wk, margin=margin)
    el = P.elasticities(wk)
    return wk, ev, el


@st.cache_data(show_spinner=False)
def forecast(blobs, names, series: str, method: str, price: float | None, n: int) -> pd.DataFrame:
    ds = load(blobs, names)
    weeks = PL.future_calendar(ds, n)
    override = {series: np.repeat(price, n)} if price is not None else None
    g = ds.get(series)
    return B.forecast_series(g, method, weeks, future_price=(override or {}).get(series))


@st.cache_data(show_spinner=False)
def forecast_all(blobs, names, choice: tuple[tuple[str, str], ...], n: int) -> pd.DataFrame:
    ds = load(blobs, names)
    return PL.final_forecast(ds, dict(choice), weeks=PL.future_calendar(ds, n))


def _is_sample(blobs) -> bool:
    return len(blobs) == 1 and SAMPLE.exists() and blobs[0] == SAMPLE.read_bytes()


# =========================================================================== formatting
def pct(x, signed=False, digits=0):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def num(x, digits=0):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:,.{digits}f}"


def eur(x, digits=0):
    if x is None or not np.isfinite(x):
        return "–"
    return f"€{x:,.{digits}f}"


def base_layout(fig, h=380, legend=True):
    fig.update_layout(template="simple_white", height=h, margin=dict(l=10, r=10, t=30, b=10),
                      hovermode="x unified", showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def shade_events(fig, weeks: pd.Series, flags: pd.DataFrame):
    """Light bands for the Black-Friday and pre-Christmas windows (+ one legend entry)."""
    fig.add_bar(x=[None], y=[None], name="Black Friday / pre-Christmas", marker_color="#C9A227",
                opacity=0.3, showlegend=True)
    for col in ("bf", "xmas"):
        on = flags[col].values == 1
        w = pd.to_datetime(weeks).values
        i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                fig.add_vrect(x0=w[i] - np.timedelta64(3, "D"), x1=w[j] + np.timedelta64(4, "D"),
                              fillcolor="#C9A227", opacity=0.15, line_width=0, layer="below")
                i = j + 1
            else:
                i += 1


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# =========================================================================== sidebar
st.sidebar.title("📦 Demand planning")
st.sidebar.caption("Hafen & Home · weekly sales, price cuts and forecasts")

src = st.sidebar.radio("Data", ["Sample data", "Upload my files"], horizontal=True,
                       help="Upload either one long file (Week, Region, Product, Sales_units, "
                            "Price_eur) or two wide files: sales and prices, one column per "
                            "series such as 'North 1'.")
if src == "Upload my files":
    files = st.sidebar.file_uploader("CSV files", type="csv", accept_multiple_files=True)
    if not files:
        st.title("Import your data")
        st.info("Upload **one long file** (Week, Region, Product, Sales_units, Price_eur) or "
                "**two wide files** (sales and prices, one column per series like *North 1*). "
                "Empty sales rows at the end of the file are treated as the weeks to forecast.")
        st.stop()
    blobs = tuple(f.getvalue() for f in files)
    names = tuple(f.name for f in files)
else:
    blobs, names = (SAMPLE.read_bytes(),), (SAMPLE.name,)

try:
    ds = load(blobs, names)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the files: {e}")
    st.stop()

regions = sorted(ds.hist["Region"].astype(str).unique())
products = sorted(ds.hist["Product"].astype(str).unique(), key=lambda p: (len(p), p))
st.sidebar.divider()
product = st.sidebar.selectbox("Product group", products, format_func=lambda p: f"Group {p}")
region = st.sidebar.radio("Region", regions, horizontal=True)
series = f"{region} {product}"
other_regions = [r for r in regions if r != region]
if series not in ds.series:
    st.warning(f"No data for {series}.")
    st.stop()

st.sidebar.divider()
with st.sidebar.expander("Assumptions", expanded=False):
    margin = st.slider("Gross margin at regular price", 20, 70, 50, 5, format="%d%%",
                       help="Used for the profit test of price cuts. Unit cost = (1 − margin) × "
                            "regular price.") / 100
    depth = st.slider("Price cut = at least this far below the regular price", 5, 40, 15, 5,
                      format="%d%%") / 100
st.sidebar.caption(f"Margin {margin:.0%} · price cut ≥ {depth:.0%} below regular price")

with st.spinner("Testing all forecasting methods on the history (first run only)…"):
    bt, met, sel = backtest(blobs, names)
wk, ev, el = promo(blobs, names, margin, depth)
g = ds.get(series)
g_wk = wk[wk["Series"] == series].set_index("Week")
rec = sel.set_index("Series").loc[series, "best_method"] if series in set(sel["Series"]) else "ses"

st.title(f"{series}")
life = D.lifecycle(ds).set_index("Series")
st.caption(f"History {g.index.min():%d %b %Y} – {g.index.max():%d %b %Y} · "
           f"{len(g)} weeks · {life.loc[series, 'Status']}")

tabs = st.tabs(["① Data check", "② Sales history", "③ Price cuts", "④ Forecast accuracy",
                "⑤ Forecast"])

# =========================================================================== 1 data check
with tabs[0]:
    st.subheader("Can I trust the data?")
    summ = D.series_summary(ds)
    iss = D.issues_frame(ds)
    c = st.columns(5)
    c[0].metric("Series", len(ds.series))
    c[1].metric("Weeks of history", ds.hist["Week"].nunique())
    c[2].metric("Weeks to forecast in file", len(ds.future_weeks))
    c[3].metric("Missing prices filled", int(summ["Price_imputed"].sum()),
                help="Weeks with sales but no price; the price is interpolated from neighbouring weeks.")
    c[4].metric("Unusual weeks", int(summ["Outliers"].sum()),
                help="Weeks far from the local level (robust z-score > 3.5). Kept in the data, flagged.")

    st.markdown("**Series overview**")
    view = summ.merge(life[["Status"]].reset_index(), on="Series")
    view = view.assign(First_sale=view["First_sale"].dt.strftime("%Y-%m-%d"))
    st.dataframe(
        view[["Series", "First_sale", "Active_weeks", "Units", "Share", "Mean_week", "CV",
              "Zero_weeks", "Price_missing", "Price_imputed", "Outliers", "Status"]],
        hide_index=True, width="stretch",
        column_config={
            "First_sale": "First sale", "Active_weeks": "Weeks selling",
            "Units": st.column_config.NumberColumn("Units", format="%,d"),
            "Share": st.column_config.ProgressColumn("Share of units", format="percent",
                                                     min_value=0, max_value=float(view["Share"].max())),
            "Mean_week": st.column_config.NumberColumn("Avg / week", format="%.0f"),
            "CV": st.column_config.NumberColumn("Volatility (CV)", format="%.2f",
                                                help="Std. deviation / mean of weekly units. "
                                                     "Above ~0.8 = spiky, promotion-driven."),
            "Zero_weeks": "Zero weeks", "Price_missing": "Price missing",
            "Price_imputed": "Price filled", "Outliers": "Unusual",
        })

    st.markdown("**Issues found**")
    types = sorted(iss["type"].unique()) if len(iss) else []
    cc = st.columns([3, 1])
    pick = cc[0].multiselect("Issue type", types, default=types, label_visibility="collapsed")
    only = cc[1].toggle("Only this product group", value=False)
    show_iss = iss[iss["type"].isin(pick)]
    if only:
        show_iss = show_iss[show_iss["series"].astype(str).str.endswith(f" {product}")]
    st.dataframe(show_iss.assign(week=show_iss["week"].dt.strftime("%Y-%m-%d")), hide_index=True,
                 width="stretch", height=260)
    with st.expander("How the data is handled"):
        st.markdown(
            "- Sales and price files are **matched by week and series** (region × product group); "
            "rows present in only one file are reported.\n"
            "- **Leading zero weeks** mean the product was not yet listed: the series starts at its "
            "first sale. Zeros *after* the first sale are kept and flagged as gaps.\n"
            "- **Missing price with sales** → interpolated from neighbouring weeks (flagged). Missing "
            "price with zero sales is expected (no transactions → no average price).\n"
            "- **Unusual weeks** stay in the data (most are real promotions or holiday peaks) but are "
            "excluded when estimating the regular-price level.\n"
            "- The price is an **average realised price** per week. A jump in price together with a "
            "jump in units can mean a change in product mix rather than a price change.")

# =========================================================================== 2 sales history
with tabs[1]:
    st.subheader("What sells, when and where?")
    cmp = st.toggle(f"Compare with {', '.join(other_regions)}", value=False) if other_regions else False

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    promo_mask = g_wk["promo"].reindex(g.index).fillna(0).values == 1
    fig.add_bar(x=g.index, y=np.where(promo_mask, np.nan, g["Sales_units"]), name="Units (regular price)",
                marker_color=C_UNITS)
    fig.add_bar(x=g.index, y=np.where(promo_mask, g["Sales_units"], np.nan), name="Units (price cut)",
                marker_color=C_PROMO)
    if cmp:
        for r in other_regions:
            o = ds.get(f"{r} {product}")
            fig.add_scatter(x=o.index, y=o["Sales_units"], name=f"{r} units", mode="lines",
                            line=dict(color=C_OTHER, width=1.5))
    fig.add_scatter(x=g.index, y=g["Price"], name="Price €", mode="lines",
                    line=dict(color=C_PRICE, width=1.5), secondary_y=True)
    fig.add_scatter(x=g_wk.index, y=g_wk["ref_price"], name="Regular price €", mode="lines",
                    line=dict(color=C_PRICE, width=1, dash="dot"), secondary_y=True)
    shade_events(fig, pd.Series(g.index), g[["bf", "xmas"]])
    fig.update_layout(barmode="overlay", bargap=0.15)
    fig.update_yaxes(title_text="Units / week", secondary_y=False)
    fig.update_yaxes(title_text="€", secondary_y=True, showgrid=False, rangemode="tozero")
    show(base_layout(fig, 420))

    s = D.series_summary(ds).set_index("Series").loc[series]
    c = st.columns(5)
    c[0].metric("Units", num(s["Units"]))
    c[1].metric("Share of all units", pct(s["Share"], digits=1))
    c[2].metric("Avg / week", num(s["Mean_week"]))
    c[3].metric("Volatility (CV)", f"{s['CV']:.2f}",
                help="Below ~0.6: steady seller. Above ~0.8: spiky, driven by promotions or events.")
    c[4].metric("Weeks at a price cut", pct(g_wk["promo"].mean()))

    left, right = st.columns(2)
    with left:
        st.markdown("**Share of units by product group and region**")
        tot = ds.hist.groupby(["Product", "Region"])["Sales_units"].sum().reset_index()
        tot["Product"] = tot["Product"].astype(str)
        f2 = go.Figure()
        for i, r in enumerate(regions):
            t = tot[tot["Region"] == r]
            f2.add_bar(x=t["Product"], y=t["Sales_units"], name=r,
                       marker_color=[C_UNITS, C_OTHER, C_FCST, C_PROMO][i % 4])
        f2.update_layout(barmode="stack", xaxis_title="Product group", yaxis_title="Units (total)")
        show(base_layout(f2, 320))
    with right:
        st.markdown("**Seasonal pattern at regular price** (index, 1.0 = group average)")
        reg = wk[(wk["promo"] == 0) & (wk["outlier"] == 0)].copy()
        reg["Month"] = reg["Week"].dt.month
        idx = reg.groupby(["Product", "Month"])["Sales_units"].mean().unstack()
        idx = idx.div(idx.mean(axis=1), axis=0)
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        f3 = go.Figure(go.Heatmap(z=idx.values, x=[months[m - 1] for m in idx.columns],
                                  y=[f"Group {p}" for p in idx.index], colorscale="RdBu", zmid=1,
                                  zmin=0, zmax=2, text=np.round(idx.values, 2), texttemplate="%{text}",
                                  hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>",
                                  colorbar=dict(title="index")))
        show(base_layout(f3, 320, legend=False))
    st.caption("Regular-price weeks only, so the pattern shows demand, not the promotion calendar. "
               "With under two years of history each month is seen once or twice: treat as indicative.")

# =========================================================================== 3 price cuts
with tabs[2]:
    st.subheader("Did the price cut pay for itself?")
    e_s = ev[ev["Series"] == series].copy()
    elr = el.set_index("Product").loc[product] if product in set(el["Product"].astype(str)) else None

    if e_s.empty:
        st.info(f"No week in this series is at least {depth:.0%} below the regular price.")
    else:
        c = st.columns(6)
        c[0].metric("Price-cut weeks", len(e_s))
        c[1].metric("Typical discount", pct(e_s["discount"].median()))
        c[2].metric("Typical extra units", pct(e_s["uplift"].median(), signed=True),
                    help="Median of (actual units / units expected at regular price − 1).")
        c[3].metric("Needed to keep revenue", pct(e_s["breakeven_rev"].median(), signed=True),
                    help="Regular price / promo price − 1. Below this, the discount loses revenue.")
        c[4].metric("Paid off: revenue", pct(e_s["pays_revenue"].mean()),
                    help="Share of price-cut weeks with more revenue than at regular price.")
        c[5].metric("Paid off: profit", pct(e_s["pays_profit"].mean()),
                    help="Share of price-cut weeks with more gross profit than at regular price "
                         "(at the margin set under Assumptions).")

        f = go.Figure()
        f.add_scatter(x=g.index, y=g["Sales_units"], name="Actual units", mode="lines",
                      line=dict(color=C_UNITS, width=1.5))
        f.add_scatter(x=g_wk.index, y=g_wk["baseline_local"], name="Expected at regular price",
                      mode="lines", line=dict(color=C_PRICE, dash="dash", width=1.5))
        f.add_scatter(x=e_s["Week"], y=e_s["Sales_units"], mode="markers", name="Price-cut week",
                      marker=dict(color=np.where(e_s["pays_profit"], C_FCST,
                                                 np.where(e_s["pays_revenue"], C_PROMO, C_BAD)),
                                  size=9, line=dict(color="white", width=1)),
                      customdata=np.c_[e_s["discount"] * 100, e_s["uplift"] * 100, e_s["breakeven_rev"] * 100],
                      hovertemplate="−%{customdata[0]:.0f}% · uplift %{customdata[1]:+.0f}% "
                                    "(needed %{customdata[2]:+.0f}%)<extra></extra>")
        shade_events(f, pd.Series(g.index), g[["bf", "xmas"]])
        f.update_yaxes(title_text="Units / week")
        show(base_layout(f, 360))
        st.caption("Markers: green = paid off in profit, orange = revenue only, red = neither. "
                   "Expected at regular price = median of nearby regular-price weeks, raised by the "
                   "group's usual Black-Friday / pre-Christmas lift when the week falls in those windows.")

        st.markdown("#### One promotion in detail")
        e_s = e_s.sort_values("Week")
        labels = {i: f"{r.Week:%Y-%m-%d} · −{r.discount:.0%}" + (f" · {r.event}" if r.event else "")
                  for i, r in e_s.iterrows()}
        default = int(e_s["extra_units"].idxmax())
        i = st.selectbox("Promotion week", list(labels), index=list(labels).index(default),
                         format_func=labels.get,
                         help="Pre-selected: the week with the most extra units.")
        r = e_s.loc[i]
        c = st.columns([1, 1, 1.3])
        with c[0]:
            st.metric("Units sold", num(r["Sales_units"]))
            st.metric("At regular price we'd expect", num(r["baseline"]),
                      help=f"Local estimate. Demand-model estimate: {num(r['baseline_model'])}.")
            st.metric("Extra units from the cut", num(r["extra_units"]), pct(r["uplift"], signed=True))
        with c[1]:
            st.metric("Price paid", eur(r["Price"], 2), pct(-r["discount"]), delta_color="off")
            st.metric("Uplift needed – revenue", pct(r["breakeven_rev"], signed=True))
            st.metric("Uplift needed – profit", pct(r["breakeven_profit"], signed=True)
                      if np.isfinite(r["breakeven_profit"]) else "not reachable",
                      help="Below unit cost no uplift can recover the profit.")
        with c[2]:
            rev_ok, prof_ok = bool(r["pays_revenue"]), bool(r["pays_profit"])
            verdict = ("✅ Paid off in revenue **and** profit" if prof_ok else
                       "🟠 Paid off in revenue, **not** in profit" if rev_ok else
                       "❌ Did not pay off: the extra units did not cover the discount")
            st.markdown(f"##### {verdict}")
            st.markdown(f"Revenue vs regular price: **{eur(r['rev_gain'])}**  \n"
                        f"Gross profit vs regular price: **{eur(r['profit_gain'])}**")
            if r["event"]:
                st.markdown(f"This week is in the **{r['event']}** window. The regular-price estimate "
                            f"already includes the usual holiday lift for this group, so the extra "
                            f"units shown are those attributable to the price cut.")
            if np.isfinite(r["post_dip"]):
                st.markdown(f"Next week ran at **{pct(r['post_dip'], signed=True)}** vs its regular "
                            f"level" + (" – a sign of demand pulled forward." if r["post_dip"] < -0.15
                                        else "."))
            for o in other_regions:
                oe = ev[(ev["Series"] == f"{o} {product}") & (ev["Week"] == r["Week"])]
                if len(oe):
                    oe = oe.iloc[0]
                    st.markdown(f"**{o}, same week:** −{oe['discount']:.0%}, uplift "
                                f"{pct(oe['uplift'], signed=True)} (needed {pct(oe['breakeven_rev'], signed=True)}) → "
                                + ("profit ✅" if oe["pays_profit"] else "revenue only 🟠"
                                   if oe["pays_revenue"] else "did not pay ❌"))
                else:
                    st.markdown(f"**{o}, same week:** no price cut.")

    st.markdown("#### Does the pattern repeat across regions?")
    ps = P.promo_summary(ev[ev["Product"].astype(str) == product]) if len(ev) else pd.DataFrame()
    if len(ps):
        st.dataframe(ps, hide_index=True, width="stretch", column_config={
            "promo_weeks": "Price-cut weeks",
            "avg_discount": st.column_config.NumberColumn("Avg discount", format="percent"),
            "avg_uplift": st.column_config.NumberColumn("Median uplift", format="percent"),
            "avg_breakeven_rev": st.column_config.NumberColumn("Needed (revenue)", format="percent"),
            "share_pays_revenue": st.column_config.NumberColumn("Paid in revenue", format="percent"),
            "share_pays_profit": st.column_config.NumberColumn("Paid in profit", format="percent"),
            "rev_gain_total": st.column_config.NumberColumn("Revenue vs regular €", format="%,.0f"),
            "profit_gain_total": st.column_config.NumberColumn("Profit vs regular €", format="%,.0f"),
            "avg_post_dip": st.column_config.NumberColumn("Week after", format="percent")})

    if elr is not None:
        e_ = float(elr["elasticity"])
        lo, hi = float(elr["ci_low"]), float(elr["ci_high"])
        st.markdown("#### What would a different discount do?")
        if hi < 0:
            cur = P.discount_curve(wk, product, margin)
            f = go.Figure()
            f.add_scatter(x=cur["discount"] * 100, y=cur["uplift"] * 100, name="Expected uplift (demand model)",
                          line=dict(color=C_UNITS, width=2.5))
            f.add_scatter(x=cur["discount"] * 100, y=cur["breakeven_rev"] * 100, name="Needed for revenue",
                          line=dict(color=C_PROMO, dash="dash"))
            f.add_scatter(x=cur["discount"] * 100, y=cur["breakeven_profit"] * 100, name="Needed for profit",
                          line=dict(color=C_BAD, dash="dot"))
            f.update_xaxes(title_text="Discount %")
            f.update_yaxes(title_text="Extra units %", range=[0, 300])
            show(base_layout(f, 320))
            st.caption(f"Price elasticity for group {product}: {e_:.2f} (95% CI {lo:.2f} to {hi:.2f}), "
                       f"from a log-log model on both regions with season, holiday and trend terms. "
                       f"Where the blue line is above a dashed line, that discount depth pays. The model "
                       f"averages all weeks; the observed promotion weeks above are the direct evidence.")
        else:
            st.info(f"No reliable price response for group {product}: the estimated elasticity is "
                    f"{e_:.2f} (95% CI {lo:.2f} to {hi:.2f}). Price changes in this group move with the "
                    f"season or with product mix (average realised price), not with promotions, so "
                    f"they cannot tell us how a discount would perform.")

    with st.expander("All price-cut weeks (table)"):
        st.dataframe(e_s if len(e_s) else ev.head(0), hide_index=True, width="stretch")
        st.download_button("Download price-cut weeks (CSV)", ev.to_csv(index=False).encode(),
                           "price_cut_weeks.csv", "text/csv")

# =========================================================================== 4 accuracy
with tabs[3]:
    st.subheader("Which method would have been right?")
    st.caption(f"Each method forecast {HORIZON} weeks ahead from every 4th week of the history, "
               f"using only data available at the time, and was compared with actual sales. "
               f"Same weeks and origins for every method.")
    m_s = met[met["Series"] == series].set_index("method").reindex(list(METHODS)).reset_index()
    m_s["Method"] = m_s["method"].map(METHODS)
    m_s["Pick"] = np.where(m_s["method"] == rec, "★", "")
    left, right = st.columns([1.1, 1])
    with left:
        st.dataframe(m_s[["Pick", "Method", "MAPE", "Bias", "MAE"]], hide_index=True, width="stretch",
                     column_config={
                         "Pick": "", "MAPE": st.column_config.NumberColumn(
                             "MAPE", format="percent", help="Mean absolute % error. Lower is better."),
                         "Bias": st.column_config.NumberColumn(
                             "Bias", format="percent",
                             help="Total over- (+) or under-forecast (−) as % of actual units."),
                         "MAE": st.column_config.NumberColumn("MAE (units)", format="%.0f")})
        st.caption("★ = lowest MAPE averaged over both regions of the product group, so both regions "
                   "use the same method.")
    with right:
        f = go.Figure(go.Bar(x=m_s["Bias"] * 100, y=m_s["Method"], orientation="h",
                             marker_color=np.where(m_s["Bias"] > 0, C_PROMO, C_UNITS),
                             text=[pct(b, signed=True) for b in m_s["Bias"]], textposition="outside",
                             cliponaxis=False))
        f.add_vline(x=0, line_color="#333", line_width=1)
        lim = max(25, float(np.nanmax(np.abs(m_s["Bias"]))) * 100 * 1.35)
        f.update_xaxes(range=[-lim, lim])
        f.update_yaxes(autorange="reversed")
        f.update_xaxes(title_text="← forecasts too low · Bias % · forecasts too high →")
        show(base_layout(f, 280, legend=False))

    st.markdown("**Historical forecasts vs actual sales**")
    b_s = bt[bt["Series"] == series]
    origins = sorted(b_s["origin"].unique())
    cc = st.columns([2, 3])
    o = cc[0].select_slider("Forecast made in week", options=origins, value=origins[-1],
                            format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
    ms = cc[1].multiselect("Methods", list(METHODS), default=list(dict.fromkeys([rec, "naive", "seasonal"])),
                           format_func=METHODS.get)
    f = go.Figure()
    f.add_scatter(x=g.index, y=g["Sales_units"], name="Actual", line=dict(color="#222", width=1.5))
    for m in ms:
        bm = b_s[(b_s["origin"] == o) & (b_s["method"] == m)]
        f.add_scatter(x=bm["Week"], y=bm["forecast"], name=METHODS[m],
                      line=dict(color=METHOD_COLORS.get(m), width=2.5 if m == rec else 1.8))
    f.add_vline(x=pd.Timestamp(o), line_dash="dot", line_color="#999")
    f.update_yaxes(title_text="Units / week")
    show(base_layout(f, 380))

    with st.expander("MAPE for every series and method"):
        mat = met.pivot(index="Series", columns="method", values="MAPE")[list(METHODS)]
        mat = mat.reindex(ds.series).rename(columns=METHODS)
        st.dataframe(mat.style.format("{:.0%}").highlight_min(axis=1, color="#cfe8d3"), width="stretch")

# =========================================================================== 5 forecast
with tabs[4]:
    st.subheader("What do we take to the buying meeting?")
    reg_price = float(g_wk["ref_price"].iloc[-1])
    cc = st.columns([2, 1.3, 1.3])
    method = cc[0].selectbox("Method", list(METHODS), index=list(METHODS).index(rec),
                             format_func=lambda m: METHODS[m] + ("  ★ recommended" if m == rec else ""))
    uses_price = method in ("price", "combo")
    price = cc[1].number_input("Assumed price €", min_value=0.5, value=round(reg_price, 2), step=0.5,
                               disabled=not uses_price,
                               help="Only the price and combination methods use it. Default = current "
                                    "regular price (no promotions planned).")
    cc[2].metric("Current regular price", eur(reg_price, 2))

    fc = forecast(blobs, names, series, method, float(price) if uses_price else None, OUTLOOK)
    m_row = met[(met["Series"] == series) & (met["method"] == method)].iloc[0]
    bias = float(m_row["Bias"])
    fc["volume"] = fc["forecast"] / max(1 + bias, 0.2)
    f13 = fc.head(HORIZON)

    last_year = g["Sales_units"].reindex(fc["Week"] - pd.Timedelta(weeks=52)).values
    ly13 = np.nansum(last_year[:HORIZON]) if np.isfinite(last_year[:HORIZON]).any() else np.nan

    ly_weeks = fc["Week"].head(HORIZON) - pd.Timedelta(weeks=52)
    ly_promo = int(g_wk["promo"].reindex(ly_weeks).fillna(0).sum())

    c = st.columns(4)
    c[0].metric(f"Next {HORIZON} weeks", num(f13["forecast"].sum()),
                pct(f13["forecast"].sum() / ly13 - 1, signed=True) + " vs last year" if ly13 else None)
    c[1].metric("Avg / week", num(f13["forecast"].mean()))
    c[2].metric(f"Volume view ({HORIZON} wks)", num(f13["volume"].sum()),
                help=f"Point forecast corrected for this method's backtest bias ({pct(bias, signed=True)}). "
                     f"The point forecast targets the typical week (best MAPE); the volume view targets "
                     f"total units, including promotion spikes – use it for order quantities.")
    c[3].metric(f"Next {OUTLOOK} weeks", num(fc["forecast"].sum()))

    hist = g.tail(78)
    f = go.Figure()
    f.add_vrect(x0=fc["Week"].iloc[0] - pd.Timedelta(days=3), x1=fc["Week"].iloc[HORIZON - 1] + pd.Timedelta(days=4),
                fillcolor=C_FCST, opacity=0.07, line_width=0, layer="below",
                annotation_text=f"buying window ({HORIZON} weeks)", annotation_position="top left")
    f.add_scatter(x=hist.index, y=hist["Sales_units"], name="Actual", line=dict(color=C_UNITS, width=1.5))
    f.add_scatter(x=fc["Week"], y=last_year, name="Same week last year",
                  line=dict(color=C_OTHER, width=1, dash="dot"))
    f.add_scatter(x=fc["Week"], y=fc["volume"], name="Volume view", line=dict(color=C_FCST, width=1, dash="dash"))
    f.add_scatter(x=fc["Week"], y=fc["forecast"], name=f"Forecast · {METHODS[method]}",
                  line=dict(color=C_FCST, width=2.5))
    f.update_yaxes(title_text="Units / week")
    show(base_layout(f, 420))

    st.caption(f"Forecast assumes the price shown above in every week. The same {HORIZON} weeks last "
               f"year had {ly_promo} price-cut week{'s' if ly_promo != 1 else ''}"
               + (" – that is the main reason last year is higher than the forecast." if ly_promo >= 3 else ".")
               + " Volume view = forecast corrected for the method's backtest bias.")

    life_s = life.loc[series]
    if "phase-out" in life_s["Status"] or "withdrawal" in life_s["Status"] or "relaunch" in life_s["Status"]:
        st.warning(f"**Check before ordering:** {life_s['Status']}. The forecast follows the history; "
                   f"confirm the product's status with the category manager.")
    if m_row["MAPE"] > 0.6:
        st.warning(f"Even the best method missed by {pct(m_row['MAPE'])} on average in the backtest for "
                   f"this series – plan safety stock accordingly.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"**Next {HORIZON} weeks**")
        t = f13.assign(Week=f13["Week"].dt.strftime("%Y-%m-%d"),
                       last_year=last_year[:HORIZON])[["Week", "forecast", "volume", "last_year", "assumed_price"]]
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "forecast": st.column_config.NumberColumn("Forecast", format="%.0f"),
            "volume": st.column_config.NumberColumn("Volume view", format="%.0f"),
            "last_year": st.column_config.NumberColumn("Last year", format="%.0f"),
            "assumed_price": st.column_config.NumberColumn("Price €", format="%.2f")})
    with right:
        st.markdown("**Why this method**")
        mm = met[met["Series"] == series].set_index("method")
        best_alt = mm.drop(index=rec)["MAPE"].idxmin()
        st.markdown(
            f"- **{METHODS[rec]}** had the lowest backtest MAPE for product group {product} "
            f"({pct(mm.loc[rec, 'MAPE'])} here vs {pct(mm.loc['naive', 'MAPE'])} for the naive method "
            f"and {pct(mm.loc[best_alt, 'MAPE'])} for the next best, {METHODS[best_alt]}).\n"
            f"- Bias {pct(mm.loc[rec, 'Bias'], signed=True)}: "
            + ("it tends to forecast **below** total volume – it targets the typical week, not promotion "
               "spikes." if mm.loc[rec, "Bias"] < -0.05 else
               "it tends to forecast **above** actual sales." if mm.loc[rec, "Bias"] > 0.05 else
               "no material over- or under-forecasting.") + "\n"
            f"- Price assumption: regular price {eur(reg_price, 2)} for every week (no promotions planned). "
            f"If a promotion is agreed, raise the forecast for that week using tab ③.")

        choice = tuple(sorted(dict(zip(sel["Series"], sel["best_method"])).items()))
        allf = forecast_all(blobs, names, choice, HORIZON)
        wide = allf.assign(Week=allf["Week"].dt.strftime("%Y-%m-%d"),
                           forecast=allf["forecast"].round().astype(int)).pivot(
            index="Week", columns="Series", values="forecast")
        wide = wide[sorted(wide.columns)]
        st.download_button(f"⬇ Download {HORIZON}-week forecast · all series (recommended methods)",
                           wide.to_csv().encode(), "forecast_13w.csv", "text/csv", type="primary")
        st.download_button(f"⬇ Download {OUTLOOK}-week view · {series} · {METHODS[method]}",
                           fc.assign(Series=series).to_csv(index=False).encode(),
                           f"forecast_{OUTLOOK}w_{series.replace(' ', '_')}.csv", "text/csv")
