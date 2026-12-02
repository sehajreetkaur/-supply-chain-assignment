"""Hafen & Home demand planning suite (Streamlit).

    streamlit run app.py

Five tabs, one per planner question:
  1 Data check         can I trust the data?
  2 Sales history      what sells, when and where?
  3 Price cuts         did the discount pay for itself – and is that conclusion robust?
  4 Forecast accuracy  which method would have been right?
  5 Forecast           what will we sell in the next 13 weeks, and in which scenarios?

All analysis lives in the `hhdp` package; this file only arranges it. Nothing here refers to a
specific product: every message is derived from the data the planner loads.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from hhdp import HORIZON, backtest as B, data as D, pipeline as PL, promo as P
from hhdp.models import METHODS, PRICE_METHODS, SHORT

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sales_price_long.csv"
PRE_BT = ROOT / "data" / "precomputed_backtest.csv"          # browser build only
PRE_VAL = [ROOT / "data" / "precomputed_validation.csv", ROOT / "output" / "validation_holdout.csv"]
OUTLOOK = 52

C_UNITS, C_PROMO, C_PRICE, C_FCST = "#2F6690", "#E07A1F", "#5B5B5B", "#3A7D44"
C_OTHER, C_BAD, C_EVENT = "#9DB4C0", "#B23A48", "#C9A227"
PALETTE = ["#2F6690", "#E07A1F", "#3A7D44", "#7B6D8D", "#C9A227", "#B23A48", "#4C9F9F", "#9E9E9E"]
METHOD_COLORS = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(METHODS)}

st.set_page_config(page_title="Hafen & Home · Demand planning", page_icon="📦", layout="wide")


# =========================================================================== data + caching
@st.cache_data(show_spinner=False)
def load_raw(blobs: tuple[bytes, ...], names: tuple[str, ...]) -> pd.DataFrame:
    return D.load(*blobs, names=list(names))


@st.cache_data(show_spinner=False)
def load(blobs, names) -> D.Dataset:
    return D.prepare(load_raw(blobs, names))


def _is_sample(blobs) -> bool:
    return len(blobs) == 1 and SAMPLE.exists() and blobs[0] == SAMPLE.read_bytes()


@st.cache_data(show_spinner=False)
def backtest(blobs, names):
    ds = load(blobs, names)
    bt = None
    if PRE_BT.exists() and _is_sample(blobs):
        bt = pd.read_csv(PRE_BT, parse_dates=["origin", "Week"])
        bt["fallback"] = bt["fallback"].fillna("")
        if set(bt["method"].unique()) != set(METHODS):
            bt = None                                   # stale file: recompute
    if bt is None:
        bt = B.backtest_all(ds)
    met = B.metrics(bt, by=("Series", "method"))
    return bt, met, B.selection_table(met)


@st.cache_data(show_spinner=False)
def validation(blobs, names, choice: tuple):
    if _is_sample(blobs):
        for f in PRE_VAL:
            if f.exists():
                return pd.read_csv(f)
    vs, _ = B.holdout_check(load(blobs, names), official=dict(choice))
    return vs


@st.cache_data(show_spinner=False)
def promo(blobs, names, margin: float, depth: float):
    ds = load(blobs, names)
    wk = P.annotate(ds, depth=depth)
    ev = P.promo_events(wk, margin=margin)
    el = P.elasticities(wk)
    return wk, ev, el, P.baseline_comparison(wk, margin), P.margin_sensitivity(wk), P.discount_advice(wk, el)


@st.cache_data(show_spinner=False)
def forecast(blobs, names, series: str, method: str, price: float | None, n: int) -> pd.DataFrame:
    ds = load(blobs, names)
    weeks = PL.future_calendar(ds, n)
    fp = np.repeat(price, n) if price is not None else None
    return B.forecast_series(ds.get(series), method, weeks, future_price=fp)


@st.cache_data(show_spinner=False)
def forecast_all(blobs, names, choice: tuple, n: int) -> pd.DataFrame:
    ds = load(blobs, names)
    return PL.final_forecast(ds, dict(choice), weeks=PL.future_calendar(ds, n))


@st.cache_data(show_spinner=False)
def scenarios(blobs, names, choice: tuple) -> pd.DataFrame:
    return PL.demand_scenarios(load(blobs, names), forecast_all(blobs, names, choice, HORIZON))


# =========================================================================== formatting
def pct(x, signed=False, digits=0):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def num(x, digits=0):
    return "–" if x is None or not np.isfinite(x) else f"{x:,.{digits}f}"


def eur(x, digits=0):
    return "–" if x is None or not np.isfinite(x) else f"€{x:,.{digits}f}"


def csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def base_layout(fig, h=380, legend=True):
    fig.update_layout(template="simple_white", height=h, margin=dict(l=10, r=10, t=30, b=10),
                      hovermode="x unified", showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def shade_events(fig, weeks: pd.Series, flags: pd.DataFrame):
    """Light bands for the Black-Friday and pre-Christmas windows (+ one legend entry)."""
    fig.add_bar(x=[None], y=[None], name="Black Friday / pre-Christmas", marker_color=C_EVENT,
                opacity=0.3, showlegend=True)
    w = pd.to_datetime(weeks).values
    for col in ("bf", "xmas"):
        on = flags[col].values == 1
        i = 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                fig.add_vrect(x0=w[i] - np.timedelta64(3, "D"), x1=w[j] + np.timedelta64(4, "D"),
                              fillcolor=C_EVENT, opacity=0.15, line_width=0, layer="below")
                i = j + 1
            else:
                i += 1


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# =========================================================================== sidebar: import
st.sidebar.title("📦 Demand planning")
st.sidebar.caption("Hafen & Home · weekly sales, price cuts and forecasts")

src = st.sidebar.radio("Data", ["Sample data", "Upload my files"], horizontal=True,
                       help="Upload either one long file (Week, Region, Product, Sales_units, "
                            "Price_eur) or two wide files: sales and prices, one column per "
                            "series such as 'North 1', or one Excel workbook with a sales sheet and a price "
                            "sheet. CSV, .xls and .xlsx are accepted.")
if src == "Upload my files":
    files = st.sidebar.file_uploader("CSV or Excel files", type=["csv", "xls", "xlsx"],
                                     accept_multiple_files=True)
    if not files:
        st.title("Import your data")
        st.info("Upload **one long file** (Week, Region, Product, Sales_units, Price_eur) or "
                "**two wide files** (sales and prices, one column per series like *North 1*), or "
                "**one Excel workbook** with a sales sheet and a price sheet. CSV, .xls and .xlsx work. Empty sales rows at the end of the file are treated as "
                "the weeks to forecast.")
        st.stop()
    if len(files) > 2:
        st.error("Please upload one long file, exactly two wide files (sales + prices) or one "
                 "Excel workbook with both sheets.")
        st.stop()
    blobs = tuple(f.getvalue() for f in files)
    names = tuple(f.name for f in files)
else:
    blobs, names = (SAMPLE.read_bytes(),), (SAMPLE.name,)

try:
    raw = load_raw(blobs, names)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the files: {e}")
    st.stop()
checks = D.validate(raw)
errors = [c["message"] for c in checks if c["level"] == "error"]
warnings_ = [c["message"] for c in checks if c["level"] == "warning"]
if errors:
    st.title("The data needs fixing first")
    for m in errors:
        st.error(m)
    for m in warnings_:
        st.warning(m)
    st.stop()
if warnings_:
    with st.sidebar.expander(f"⚠ {len(warnings_)} data note(s)", expanded=src != "Sample data"):
        for m in warnings_:
            st.caption(m)

ds = load(blobs, names)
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

with st.spinner(f"Testing {len(METHODS)} forecasting methods on the history (first run only)…"):
    bt, met, sel = backtest(blobs, names)
wk, ev, el, bc, ms, da = promo(blobs, names, margin, depth)
g = ds.get(series)
g_wk = wk[wk["Series"] == series].set_index("Week")
sel_i = sel.set_index("Series")
rec = sel_i.loc[series, "best_method"] if series in sel_i.index else "ses"
rec_single = sel_i.loc[series, "series_best_method"] if series in sel_i.index else rec
choice = tuple(sorted(dict(zip(sel["Series"], sel["best_method"])).items()))
life = D.lifecycle(ds).set_index("Series")

st.title(series)
st.caption(f"History {g.index.min():%d %b %Y} – {g.index.max():%d %b %Y} · "
           f"{len(g)} weeks · {life.loc[series, 'Status']}")

tabs = st.tabs(["① Data check", "② Sales history", "③ Price cuts", "④ Forecast accuracy",
                "⑤ Forecast"])

# =========================================================================== 1 data check
with tabs[0]:
    st.subheader("Can I trust the data?")
    summ = D.series_summary(ds)
    iss = D.issues_frame(ds)
    c = st.columns(6)
    c[0].metric("Series", len(ds.series))
    c[1].metric("Weeks of history", ds.hist["Week"].nunique())
    c[2].metric("Weeks to forecast in file", len(ds.future_weeks))
    c[3].metric("Missing sales weeks", int(summ["Missing_sales"].sum()),
                help="Kept as missing (not zero) and left out of model fitting and MAPE.")
    c[4].metric("Missing prices filled", int(summ["Price_imputed"].sum()),
                help="Weeks with sales but no price: the last known earlier price is used "
                     "(never a later week, so the backtest cannot look ahead).")
    c[5].metric("Unusual weeks", int(summ["Outliers"].sum()),
                help="Weeks far from the local level (robust z-score > 3.5). Kept, flagged.")

    st.markdown("**Series overview**")
    view = summ.merge(life[["Status"]].reset_index(), on="Series")
    view = view.assign(First_sale=view["First_sale"].dt.strftime("%Y-%m-%d"))
    st.dataframe(
        view[["Series", "Status", "First_sale", "Active_weeks", "Units", "Share", "Mean_week", "CV",
              "Zero_weeks", "Missing_sales", "Price_missing", "Price_imputed", "Outliers"]],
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
            "Zero_weeks": "Zero weeks", "Missing_sales": "Sales missing",
            "Price_missing": "Price missing", "Price_imputed": "Price filled", "Outliers": "Unusual",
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
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇ Series overview (CSV)", csv(view), "series_overview.csv", "text/csv")
    d2.download_button("⬇ Issues (CSV)", csv(iss), "data_quality_issues.csv", "text/csv")
    with st.expander("How the data is handled"):
        st.markdown(
            "- Sales and price files are **matched by week and series** (region × product group); "
            "rows present in only one file are reported. Excel and CSV are read the same way.\n"
            "- The import is **checked first**: unreadable dates, non-numeric values, negative sales, "
            "zero prices, non-weekly dates and duplicate rows are reported; real errors stop the analysis.\n"
            "- **Leading zero weeks** mean the product was not yet listed: the series starts at its "
            "first sale. A recorded 0 after the first sale stays 0 and is flagged as a gap.\n"
            "- **Missing sales** (empty cell) stay missing – they are not counted as zero, and are left "
            "out of model fitting and of MAPE.\n"
            "- **Missing price with sales** → last known earlier price (forward fill; never a later "
            "week, so forecasts tested on the past cannot see the future).\n"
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

    s_ = D.series_summary(ds).set_index("Series").loc[series]
    c = st.columns(5)
    c[0].metric("Units", num(s_["Units"]))
    c[1].metric("Share of all units", pct(s_["Share"], digits=1))
    c[2].metric("Avg / week", num(s_["Mean_week"]))
    c[3].metric("Volatility (CV)", f"{s_['CV']:.2f}",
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
            f2.add_bar(x=t["Product"], y=t["Sales_units"], name=r, marker_color=PALETTE[i % 8])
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
    e_s = ev[(ev["Series"] == series) & ev["Sales_units"].notna()].copy()
    el_i = el.set_index(el["Product"].astype(str))
    elr = el_i.loc[product] if product in el_i.index else None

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
        c[4].metric("Paid off: revenue", pct(e_s["pays_revenue"].mean()))
        c[5].metric("Paid off: profit", pct(e_s["pays_profit"].mean()),
                    help="At the margin set under Assumptions.")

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
                         format_func=labels.get, help="Pre-selected: the week with the most extra units.")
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
            verdict = ("✅ Paid off in revenue **and** profit" if r["pays_profit"] else
                       "🟠 Paid off in revenue, **not** in profit" if r["pays_revenue"] else
                       "❌ Did not pay off: the extra units did not cover the discount")
            st.markdown(f"##### {verdict}")
            st.markdown(f"Revenue vs regular price: **{eur(r['rev_gain'])}**  \n"
                        f"Gross profit vs regular price: **{eur(r['profit_gain'])}**")
            if r["event"]:
                st.markdown(f"This week falls in the **{r['event']}** window. The regular-price estimate "
                            f"already includes the usual holiday lift for this group, so the extra "
                            f"units shown are those attributable to the price cut.")
            # profit verdict for this one week under every baseline method
            wrow = wk[(wk["Series"] == series) & (wk["Week"] == r["Week"])].iloc[0]
            cost = (1 - margin) * r["ref_price"]
            votes = [r["Sales_units"] * (r["Price"] - cost) > wrow[b] * (r["ref_price"] - cost)
                     for b in P.BASELINES if np.isfinite(wrow[b])]
            if votes:
                st.markdown(f"Profit verdict across the {len(votes)} baseline methods: "
                            f"**{sum(votes)} of {len(votes)}** say it paid off.")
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

    st.markdown("#### Is the conclusion robust?")
    b_s = bc[bc["Product"] == product] if len(bc) else bc
    if len(b_s):
        same = b_s.groupby("Series")["same_conclusion"].first()
        for s_name, ok in same.items():
            (st.success if ok else st.warning)(
                f"**{s_name}:** " + ("all four baseline methods reach the same revenue and profit verdict."
                                     if ok else "the baseline methods disagree – treat the verdict as uncertain."))
        st.dataframe(b_s.drop(columns=["Product", "same_conclusion"]), hide_index=True, width="stretch",
                     column_config={
                         "baseline": "Regular-price baseline", "promo_weeks": "Cut weeks",
                         "median_uplift": st.column_config.NumberColumn("Median uplift", format="percent"),
                         "share_pays_revenue": st.column_config.NumberColumn("Paid: revenue", format="percent"),
                         "share_pays_profit": st.column_config.NumberColumn("Paid: profit", format="percent"),
                         "rev_gain_total": st.column_config.NumberColumn("Revenue vs regular €", format="%,.0f"),
                         "profit_gain_total": st.column_config.NumberColumn("Profit vs regular €", format="%,.0f"),
                         "verdict_revenue": "Revenue", "verdict_profit": "Profit"})
        st.caption("Four ways to estimate sales at the regular price: local median × holiday lift (used above), "
                   "local median without holiday adjustment, holiday-matched regular weeks, and the price "
                   "regression. Profit at the margin set under Assumptions.")
    else:
        st.info("No price-cut weeks in this product group.")

    st.markdown("#### Does it pay at a different margin?")
    m_g = ms[ms["Product"] == product]
    if len(m_g):
        piv = m_g.pivot_table(index="name", columns="margin", values="profit_gain_total")
        share = m_g.pivot_table(index="name", columns="margin", values="share_pays_profit")
        tbl = pd.DataFrame({f"{int(round(m * 100))}% margin":
                            [f"{'✅' if piv.loc[n, m] > 0 else '❌'} {eur(piv.loc[n, m])} · {share.loc[n, m]:.0%} of weeks"
                             for n in piv.index] for m in piv.columns}, index=piv.index)
        st.dataframe(tbl, width="stretch")
        st.caption("Gross profit of all price-cut weeks vs selling at regular price, and the share of weeks "
                   "that paid off, at 30–60 % gross margin. ✅ = price cuts paid off in total.")

    st.markdown("#### How deep can a discount go and still pay?")
    if len(da):
        dview = da.assign(Group="Group " + da["Product"].astype(str),
                          margin=(da["margin"] * 100).round().astype(int).astype(str) + "%",
                          max_discount_elasticity=da["max_discount_elasticity"].map(
                              lambda x: "no discount pays" if x <= 0 else f"up to {x:.0%}"))
        st.dataframe(dview[["Group", "elasticity", "margin", "max_discount_elasticity", "max_discount_observed"]],
                     hide_index=True, width="stretch", column_config={
                         "elasticity": st.column_config.NumberColumn("Elasticity", format="%.2f"),
                         "margin": "Gross margin",
                         "max_discount_elasticity": "Max. discount – from elasticity",
                         "max_discount_observed": "Max. discount – observed promotions"})
        st.caption("From elasticity: largest discount at which gross profit does not fall, if demand follows "
                   "the group's average price elasticity. Observed: deepest discount band in which at least "
                   "half of the actual promotion weeks paid off in profit. Promotions lift sales far more than "
                   "the average elasticity implies (display, advertising, event effect) – the observed column "
                   "is the evidence, the elasticity column the cautious bound. Only groups with a significant "
                   "negative elasticity are listed.")

    if elr is not None and float(elr["ci_high"]) >= 0:
        st.info(f"No reliable price response for group {product}: the estimated elasticity is "
                f"{float(elr['elasticity']):.2f} (95% CI {float(elr['ci_low']):.2f} to {float(elr['ci_high']):.2f}). "
                f"Price changes in this group move with the season or with product mix (average realised "
                f"price), not with promotions.")

    with st.expander("Downloads: price-cut weeks and robustness tables"):
        cc = st.columns(4)
        cc[0].download_button("⬇ Price-cut weeks", csv(ev), "price_cut_weeks.csv", "text/csv")
        cc[1].download_button("⬇ Baseline comparison", csv(bc), "promo_baseline_comparison.csv", "text/csv")
        cc[2].download_button("⬇ Margin sensitivity", csv(ms), "margin_sensitivity.csv", "text/csv")
        cc[3].download_button("⬇ Discount advice", csv(da), "discount_advice.csv", "text/csv")

# =========================================================================== 4 accuracy
with tabs[3]:
    st.subheader("Which method would have been right?")
    st.caption(f"Each method forecast {HORIZON} weeks ahead from every 4th week of the history, "
               f"using only data available at the time, and was compared with actual sales. "
               f"Same weeks and origins for every method; weeks with missing sales are left out.")
    m_s = met[met["Series"] == series].set_index("method").reindex(list(METHODS)).reset_index()
    m_s["Method"] = m_s["method"].map(METHODS)
    m_s["Pick"] = np.select([m_s["method"] == rec, m_s["method"] == rec_single], ["★", "◆"], "")
    m_s["Fallback"] = [f"{s_:.0%} of origins: {n_}" if s_ > 0 else "" for s_, n_ in
                       zip(m_s["Fallback_share"].fillna(0), m_s["Fallback_note"].fillna(""))]
    mi = m_s.set_index("method")
    c = st.columns(2)
    c[0].metric("★ Official choice (pooled per group)", SHORT[rec], f"MAPE {pct(mi.loc[rec, 'MAPE'])}",
                delta_color="off")
    c[1].metric("◆ Best for this series alone", SHORT[rec_single], f"MAPE {pct(mi.loc[rec_single, 'MAPE'])}",
                delta_color="off",
                help="Information only. The official forecast uses one method per product group "
                     "(lowest MAPE averaged over its regions) – less exposed to backtest noise.")
    left, right = st.columns([1.5, 1])
    with left:
        st.dataframe(m_s[["Pick", "Method", "MAPE", "Bias", "MAE", "Fallback"]], hide_index=True,
                     width="stretch", height=560, column_config={
                         "Pick": "", "MAPE": st.column_config.NumberColumn(
                             "MAPE", format="percent", help="Mean absolute % error. Lower is better."),
                         "Bias": st.column_config.NumberColumn(
                             "Bias", format="percent",
                             help="Total over- (+) or under-forecast (−) as % of actual units."),
                         "MAE": st.column_config.NumberColumn("MAE (units)", format="%.0f"),
                         "Fallback": st.column_config.TextColumn(
                             "Ran as a simpler method", help="When a method lacks data (e.g. seasonal needs "
                                                             "65 weeks) it falls back – shown here, not hidden.")})
    with right:
        f = go.Figure(go.Bar(x=m_s["Bias"] * 100, y=m_s["method"].map(SHORT), orientation="h",
                             marker_color=np.where(m_s["Bias"] > 0, C_PROMO, C_UNITS),
                             text=[pct(b_, signed=True) for b_ in m_s["Bias"]], textposition="outside",
                             cliponaxis=False))
        f.add_vline(x=0, line_color="#333", line_width=1)
        lim = max(25, float(np.nanmax(np.abs(m_s["Bias"]))) * 100 * 1.35)
        f.update_xaxes(range=[-lim, lim], title_text="← too low · Bias % · too high →")
        f.update_yaxes(autorange="reversed")
        show(base_layout(f, 560, legend=False))

    st.markdown("**Historical forecasts vs actual sales**")
    b_s = bt[bt["Series"] == series]
    origins = sorted(b_s["origin"].unique())
    cc = st.columns([2, 3])
    o = cc[0].select_slider("Forecast made in week", options=origins, value=origins[-1],
                            format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"))
    ms_ = cc[1].multiselect("Methods", list(METHODS), default=list(dict.fromkeys([rec, "naive", "seasonal"])),
                            format_func=lambda m: SHORT[m])
    f = go.Figure()
    f.add_scatter(x=g.index, y=g["Sales_units"], name="Actual", line=dict(color="#222", width=1.5))
    for m in ms_:
        bm = b_s[(b_s["origin"] == o) & (b_s["method"] == m)]
        fb = bm["fallback"].iloc[0] if len(bm) and isinstance(bm["fallback"].iloc[0], str) else ""
        f.add_scatter(x=bm["Week"], y=bm["forecast"], name=SHORT[m] + (" (fallback)" if fb else ""),
                      line=dict(color=METHOD_COLORS.get(m), width=2.5 if m == rec else 1.8,
                                dash="dot" if fb else "solid"))
    f.add_vline(x=pd.Timestamp(o), line_dash="dot", line_color="#999")
    f.update_yaxes(title_text="Units / week")
    show(base_layout(f, 380))

    st.markdown("**Out-of-sample check**: choose with earlier data only, then score")
    st.caption("Methods are chosen (pooled per group) with a backtest on the weeks *before* each test "
               "window, then scored on (a) the last 13 known weeks and (b) the same 13 calendar weeks one "
               "year before the forecast. A check only – the official forecast is not changed.")
    run_val = _is_sample(blobs) or st.button("Run the out-of-sample check (about a minute)")
    if run_val:
        with st.spinner("Running the out-of-sample check…"):
            vs = validation(blobs, names, choice)
        summary = vs.groupby("window")[["chosen_MAPE", "official_MAPE", "hindsight_best_MAPE", "naive_MAPE"]].mean()
        st.dataframe(summary.reset_index(), hide_index=True, width="stretch", column_config={
            "window": "Test window",
            "chosen_MAPE": st.column_config.NumberColumn("Chosen with earlier data", format="percent"),
            "official_MAPE": st.column_config.NumberColumn("Official choice", format="percent"),
            "hindsight_best_MAPE": st.column_config.NumberColumn("Best in hindsight", format="percent"),
            "naive_MAPE": st.column_config.NumberColumn("Naive", format="percent")})
        vv = vs[vs["Series"] == series][["window", "chosen_method", "chosen_MAPE", "official_method",
                                         "official_MAPE", "hindsight_best", "hindsight_best_MAPE"]]
        vv = vv.assign(chosen_method=vv["chosen_method"].map(SHORT), official_method=vv["official_method"].map(SHORT),
                       hindsight_best=vv["hindsight_best"].map(SHORT))
        st.dataframe(vv, hide_index=True, width="stretch", column_config={
            "window": f"{series}: test window", "chosen_method": "Chosen with earlier data",
            "chosen_MAPE": st.column_config.NumberColumn("MAPE", format="percent"),
            "official_method": "Official", "official_MAPE": st.column_config.NumberColumn("MAPE ", format="percent"),
            "hindsight_best": "Best in hindsight",
            "hindsight_best_MAPE": st.column_config.NumberColumn("MAPE  ", format="percent")})
        st.download_button("⬇ Out-of-sample check (CSV)", csv(vs), "validation_holdout.csv", "text/csv")

    with st.expander("MAPE for every series and method · official and per-series choice"):
        mat = met.pivot(index="Series", columns="method", values="MAPE")[list(METHODS)]
        mat = mat.reindex(ds.series).rename(columns=SHORT)
        st.dataframe(mat.style.format("{:.0%}").highlight_min(axis=1, color="#cfe8d3"), width="stretch")
        st.dataframe(sel.assign(best_method=sel["best_method"].map(SHORT),
                                series_best_method=sel["series_best_method"].map(SHORT))[
            ["Series", "best_method", "MAPE", "series_best_method", "series_best_MAPE", "same_choice"]],
            hide_index=True, width="stretch", column_config={
                "best_method": "★ Official (pooled)", "series_best_method": "◆ Best for series alone",
                "MAPE": st.column_config.NumberColumn(format="percent"),
                "series_best_MAPE": st.column_config.NumberColumn("MAPE (series alone)", format="percent"),
                "same_choice": "Same?"})
        cc = st.columns(3)
        cc[0].download_button("⬇ Backtest metrics", csv(met), "backtest_metrics.csv", "text/csv")
        cc[1].download_button("⬇ Method selection", csv(sel), "method_selection.csv", "text/csv")
        cc[2].download_button("⬇ All backtest forecasts", csv(bt), "backtest_forecasts.csv", "text/csv")

# =========================================================================== 5 forecast
with tabs[4]:
    st.subheader("What will we sell in the next 13 weeks?")
    reg_price = float(g_wk["ref_price"].iloc[-1])
    cc = st.columns([2, 1.3, 1.3])
    method = cc[0].selectbox("Method", list(METHODS), index=list(METHODS).index(rec),
                             format_func=lambda m: METHODS[m] + ("  ★ official" if m == rec else ""))
    uses_price = method in PRICE_METHODS
    price = cc[1].number_input("Assumed price €", min_value=0.5, value=round(reg_price, 2), step=0.5,
                               disabled=not uses_price,
                               help="Only price-based methods use it. Default = current regular price "
                                    "(no promotions planned).")
    cc[2].metric("Current regular price", eur(reg_price, 2))

    fc = forecast(blobs, names, series, method, float(price) if uses_price else None, OUTLOOK)
    f13 = fc.head(HORIZON).copy()
    fb_note = fc["fallback"].iloc[0] if "fallback" in fc and isinstance(fc["fallback"].iloc[0], str) else ""
    if fb_note:
        st.info(f"**Ran as a simpler method:** {fb_note}.")

    last_year = g["Sales_units"].reindex(fc["Week"] - pd.Timedelta(weeks=52)).values
    ly13 = np.nansum(last_year[:HORIZON]) if np.isfinite(last_year[:HORIZON]).any() else np.nan
    ly_weeks = fc["Week"].head(HORIZON) - pd.Timedelta(weeks=52)
    ly_promo = int(g_wk["promo"].reindex(ly_weeks).fillna(0).sum())

    # ---- custom scenario: planned promotion weeks + manual adjustment
    with st.expander("➕ Build your own scenario: planned promotion, manual adjustment"):
        sc1, sc2, sc3 = st.columns([2, 1, 1])
        wk_opts = list(f13["Week"].dt.strftime("%Y-%m-%d"))
        promo_weeks = sc1.multiselect("Planned promotion weeks", wk_opts)
        disc = sc2.slider("Discount", 5, 50, 20, 5, format="%d%%") / 100
        adj = sc3.slider("Manual adjustment (all weeks)", -50, 100, 0, 5, format="%+d%%") / 100
        near = ev[(ev["Series"] == series) & ev["Sales_units"].notna() & ((ev["discount"] - disc).abs() <= 0.10)]
        e_ok = elr is not None and float(elr["ci_high"]) < 0
        if len(near) >= 3:
            uplift = float(near["uplift"].median())
            basis = f"median of {len(near)} past cuts of {max(disc - .1, 0):.0%}–{disc + .1:.0%}"
        elif e_ok:
            uplift = (1 - disc) ** float(elr["elasticity"]) - 1
            basis = f"price elasticity {float(elr['elasticity']):.2f} (few comparable past cuts)"
        else:
            uplift, basis = 0.0, "no evidence that a discount lifts this group – no uplift applied"
        st.caption(f"Uplift per promotion week: **{pct(uplift, signed=True)}** ({basis}). "
                   f"Promotion weeks are priced at {eur(reg_price * (1 - disc), 2)}.")
    is_promo = f13["Week"].dt.strftime("%Y-%m-%d").isin(promo_weeks).values
    f13["scenario"] = f13["forecast"] * (1 + adj) * np.where(is_promo, 1 + uplift, 1.0)
    f13["scenario_price"] = np.where(is_promo, reg_price * (1 - disc), reg_price)
    has_sc = bool(promo_weeks) or adj != 0

    c = st.columns(4)
    c[0].metric(f"Next {HORIZON} weeks", num(f13["forecast"].sum()),
                pct(f13["forecast"].sum() / ly13 - 1, signed=True) + " vs last year" if ly13 else None)
    c[1].metric("Avg / week", num(f13["forecast"].mean()))
    c[2].metric(f"Your scenario ({HORIZON} wks)", num(f13["scenario"].sum()) if has_sc else "–",
                pct(f13["scenario"].sum() / f13["forecast"].sum() - 1, signed=True) if has_sc else None)
    c[3].metric(f"Next {OUTLOOK} weeks", num(fc["forecast"].sum()))

    sc_all = scenarios(blobs, names, choice)
    sc_s = sc_all[sc_all["Series"] == series] if len(sc_all) else sc_all

    hist = g.tail(78)
    f = go.Figure()
    f.add_vrect(x0=fc["Week"].iloc[0] - pd.Timedelta(days=3), x1=fc["Week"].iloc[HORIZON - 1] + pd.Timedelta(days=4),
                fillcolor=C_FCST, opacity=0.07, line_width=0, layer="below",
                annotation_text=f"next {HORIZON} weeks", annotation_position="top left")
    f.add_scatter(x=hist.index, y=hist["Sales_units"], name="Actual", line=dict(color=C_UNITS, width=1.5))
    f.add_scatter(x=fc["Week"], y=last_year, name="Same week last year", line=dict(color=C_OTHER, width=1, dash="dot"))
    if len(sc_s):
        f.add_scatter(x=sc_s["Week"], y=sc_s["high"], name="High scenario", line=dict(color=C_PROMO, width=1.2, dash="dash"))
        f.add_scatter(x=sc_s["Week"], y=sc_s["low"], name="Low scenario", line=dict(color=C_UNITS, width=1.2, dash="dash"))
    if has_sc:
        f.add_scatter(x=f13["Week"], y=f13["scenario"], name="Your scenario", line=dict(color=C_BAD, width=2))
    f.add_scatter(x=fc["Week"], y=fc["forecast"], name=f"Forecast · {SHORT[method]}", line=dict(color=C_FCST, width=2.5))
    f.update_yaxes(title_text="Units / week")
    show(base_layout(f, 420))
    st.caption(f"Forecast assumes the price shown above in every week. The same {HORIZON} weeks last "
               f"year had {ly_promo} price-cut week{'s' if ly_promo != 1 else ''}"
               + (" – part of the reason last year differs from the forecast." if ly_promo >= 3 else "."))
    st.info("**This is a sales forecast, not an order quantity.** Turning it into orders needs stock on "
            "hand, open orders and supplier lead times, which are not part of this data.")

    life_s = life.loc[series]
    if len(sc_s):
        x = sc_s
        st.warning(f"**Check before planning:** {life_s['Status']}. Scenarios for the next {HORIZON} weeks: "
                   f"low **{num(x['low'].sum())}** ({x['low_basis'].iloc[0]}), central **{num(x['central'].sum())}** "
                   f"(official forecast, {x['central_method'].iloc[0]}), high **{num(x['high'].sum())}** "
                   f"({x['high_basis'].iloc[0]}). Confirm the product's status with the category manager.")
        # 52-week view: does the seasonal pattern bring back last year's (different) level later on?
        base13 = float(np.median(f13["forecast"]))
        later = fc.iloc[HORIZON:]
        jump = later[later["forecast"] > 3 * max(base13, 1)]
        if len(jump):
            st.info(f"**52-week view:** from {jump['Week'].iloc[0]:%B %Y} the forecast repeats last year's "
                    f"level for those weeks (~{num(jump['forecast'].median())} per week vs ~{num(base13)} now). "
                    f"That is only valid if last year's product line / level returns.")
    elif any(k in life_s["Status"] for k in ("phase-out", "withdrawal", "relaunch")):
        st.warning(f"**Check before planning:** {life_s['Status']}.")
    m_row = met[(met["Series"] == series) & (met["method"] == method)].iloc[0]
    if m_row["MAPE"] > 0.6:
        st.warning(f"This method missed by {pct(m_row['MAPE'])} on average in the backtest for this series.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"**Next {HORIZON} weeks**")
        t = f13.assign(Week=f13["Week"].dt.strftime("%Y-%m-%d"), last_year=last_year[:HORIZON])
        cols = ["Week", "forecast", "last_year", "assumed_price"] + (["scenario", "scenario_price"] if has_sc else [])
        st.dataframe(t[cols], hide_index=True, width="stretch", column_config={
            "forecast": st.column_config.NumberColumn("Forecast", format="%.0f"),
            "last_year": st.column_config.NumberColumn("Last year", format="%.0f"),
            "assumed_price": st.column_config.NumberColumn("Price €", format="%.2f"),
            "scenario": st.column_config.NumberColumn("Scenario", format="%.0f"),
            "scenario_price": st.column_config.NumberColumn("Scenario price €", format="%.2f")})
    with right:
        st.markdown("**Why this method**")
        mm = met[met["Series"] == series].set_index("method")
        alt = mm.drop(index=rec)["MAPE"].idxmin()
        st.markdown(
            f"- **{METHODS[rec]}** had the lowest backtest MAPE averaged over both regions of group "
            f"{product} ({pct(mm.loc[rec, 'MAPE'])} here vs {pct(mm.loc['naive', 'MAPE'])} naive; next best "
            f"{SHORT[alt]} {pct(mm.loc[alt, 'MAPE'])}).\n"
            f"- Best for this series alone: {SHORT[rec_single]} ({pct(mm.loc[rec_single, 'MAPE'])}) – "
            f"shown for information; the official forecast keeps one method per group.\n"
            f"- Bias {pct(mm.loc[rec, 'Bias'], signed=True)}: "
            + ("it tends to forecast **below** total volume – it targets the typical week, not promotion "
               "spikes." if mm.loc[rec, "Bias"] < -0.05 else
               "it tends to forecast **above** actual sales." if mm.loc[rec, "Bias"] > 0.05 else
               "no material over- or under-forecasting.") + "\n"
            f"- Price assumption: regular price {eur(reg_price, 2)} for every week (no promotions planned).")

        allf = forecast_all(blobs, names, choice, HORIZON)
        wide = allf.assign(Week=allf["Week"].dt.strftime("%Y-%m-%d"),
                           forecast=allf["forecast"].round().astype(int)).pivot(
            index="Week", columns="Series", values="forecast")
        wide = wide[sorted(wide.columns)]
        st.download_button(f"⬇ {HORIZON}-week forecast · all series (official methods)",
                           wide.to_csv().encode(), "forecast_13w.csv", "text/csv", type="primary")
        st.download_button(f"⬇ {OUTLOOK}-week view · {series} · {SHORT[method]}",
                           csv(fc.assign(Series=series)), f"forecast_{OUTLOOK}w_{series.replace(' ', '_')}.csv",
                           "text/csv")
        if has_sc:
            st.download_button("⬇ Your scenario (CSV)",
                               csv(f13.assign(Series=series, discount=np.where(is_promo, disc, 0.0),
                                              manual_adjustment=adj, uplift_used=np.where(is_promo, uplift, 0.0))),
                               f"scenario_{series.replace(' ', '_')}.csv", "text/csv")
        if len(sc_all):
            st.download_button("⬇ Low / central / high scenarios (CSV)", csv(sc_all),
                               "demand_scenarios_13w.csv", "text/csv")
