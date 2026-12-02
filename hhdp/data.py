"""Loading, matching and cleaning of the weekly sales / price data.

Accepted inputs (auto-detected, CSV or Excel .xls / .xlsx):
  * one *long* file with columns Week, Region, Product, Sales_units, Price_eur
  * two *wide* files: sales (Week + one column per series) and prices (same layout)

Series names in wide files look like "North 1" = Region "North", Product "1".
Rows after the last observed sales week are kept as *future* rows (forecast horizon).
"""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COLS = ["Week", "Region", "Product", "Series", "Sales_units", "Price_eur"]


# --------------------------------------------------------------------------- loading
XLS_MAGIC = b"\xd0\xcf\x11\xe0"     # legacy Excel (.xls, OLE2)
XLSX_MAGIC = b"PK\x03\x04"           # .xlsx (zip)


def _read(src) -> pd.DataFrame:
    """CSV or Excel (detected from the file content, not the name)."""
    if isinstance(src, pd.DataFrame):
        return src.copy()
    if isinstance(src, (str,)) and src.lower().endswith((".xls", ".xlsx")):
        return pd.read_excel(src)
    if isinstance(src, (bytes, bytearray)):
        head = bytes(src[:4])
        if head == XLS_MAGIC:
            return pd.read_excel(io.BytesIO(src), engine="xlrd")
        if head == XLSX_MAGIC:
            return pd.read_excel(io.BytesIO(src), engine="openpyxl")
        src = io.BytesIO(src)
    return pd.read_csv(src)


def _read_tables(src, name: str = "") -> list[tuple[pd.DataFrame, str]]:
    """Every non-empty table in one source, with a label for telling sales from prices.

    CSV -> one table labelled with the file name. Excel -> one table per non-empty sheet,
    labelled with the sheet name (e.g. 'Sales in unit', 'Prices in Euro').
    """
    head = bytes(src[:4]) if isinstance(src, (bytes, bytearray)) else b""
    is_path_xl = isinstance(src, str) and src.lower().endswith((".xls", ".xlsx"))
    if not (head in (XLS_MAGIC, XLSX_MAGIC) or is_path_xl):
        return [(_read(src), name)]
    engine = "xlrd" if head == XLS_MAGIC or str(src).lower().endswith(".xls") else "openpyxl"
    buf = io.BytesIO(src) if head else src
    with warnings.catch_warnings():        # pandas marks xlrd as deprecated; it is still the
        warnings.simplefilter("ignore")    # only .xls reader available in the browser build
        sheets = pd.read_excel(buf, sheet_name=None, engine=engine)
    out = []
    for sheet, df in sheets.items():
        df = df.dropna(axis=1, how="all").dropna(how="all")   # drop blank columns / rows
        if not df.empty:
            out.append((df, str(sheet)))
    return out


def _split_series(name: str) -> tuple[str, str]:
    parts = str(name).strip().rsplit(" ", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (str(name), "")


def _wide_to_long(df: pd.DataFrame, value: str) -> pd.DataFrame:
    df = df.rename(columns={df.columns[0]: "Week"})
    out = df.melt(id_vars="Week", var_name="Series", value_name=value)
    return out


def _is_long(df: pd.DataFrame) -> bool:
    low = {c.lower() for c in df.columns}
    return {"week", "region", "product"} <= low


def _looks_like_price(df: pd.DataFrame) -> bool:
    """Heuristic for unlabeled wide files: prices are small with decimals."""
    vals = df.iloc[:, 1:].stack()
    vals = pd.to_numeric(vals, errors="coerce").dropna()
    if vals.empty:
        return False
    return vals.median() < 200 and (vals % 1 != 0).mean() > 0.5


def load(*sources, names: list[str] | None = None) -> pd.DataFrame:
    """Load one long file, a sales + price pair of wide files, or one Excel workbook whose
    sheets hold the sales and the prices, into tidy format."""
    names = list(names) if names else [""] * len(sources)
    frames, labels = [], []
    for src, n in zip(sources, names):
        for df, label in _read_tables(src, n):
            frames.append(df)
            labels.append(label)

    longs = [f for f in frames if _is_long(f)]
    if longs:
        df = longs[0]
        rename = {}
        for c in df.columns:
            lc = c.lower()
            if lc == "week": rename[c] = "Week"
            elif lc == "region": rename[c] = "Region"
            elif lc == "product": rename[c] = "Product"
            elif "sales" in lc or "unit" in lc: rename[c] = "Sales_units"
            elif "price" in lc: rename[c] = "Price_eur"
        df = df.rename(columns=rename)
        df["Product"] = df["Product"].astype(str)
        df["Series"] = df["Region"].astype(str) + " " + df["Product"]
    else:
        if len(frames) > 2:   # e.g. a workbook with extra sheets: pick sales and prices by name
            s_i = [i for i, l in enumerate(labels) if "sale" in l.lower() or "unit" in l.lower()]
            p_i = [i for i, l in enumerate(labels) if "price" in l.lower()]
            if len(s_i) == 1 and len(p_i) == 1 and s_i != p_i:
                frames = [frames[s_i[0]], frames[p_i[0]]]
                labels = [labels[s_i[0]], labels[p_i[0]]]
        if len(frames) != 2:
            raise ValueError("Upload one long file, two wide files (sales + prices), or one Excel "
                             "workbook with a sales sheet and a price sheet.")
        # decide which table is prices: sheet / file name first, then value heuristic
        idx_price = None
        for i, n in enumerate(labels):
            if "price" in n.lower():
                idx_price = i
        if idx_price is None:
            idx_price = 0 if _looks_like_price(frames[0]) else 1
        prices, sales = frames[idx_price], frames[1 - idx_price]
        s = _wide_to_long(sales, "Sales_units")
        p = _wide_to_long(prices, "Price_eur")
        s["Week"] = pd.to_datetime(s["Week"]); p["Week"] = pd.to_datetime(p["Week"])
        # match the two data sets by week and series (= region x product group)
        df = s.merge(p, on=["Week", "Series"], how="outer", indicator=True)
        df.attrs["unmatched"] = int((df["_merge"] != "both").sum())
        df = df.drop(columns="_merge")
        rp = df["Series"].map(_split_series)
        df["Region"] = [r for r, _ in rp]
        df["Product"] = [p_ for _, p_ in rp]

    missing_cols = [c for c in COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing column(s): {', '.join(missing_cols)}. Expected a long file with "
                         f"Week, Region, Product, Sales_units, Price_eur, or two wide files.")
    df["Week"] = pd.to_datetime(df["Week"], errors="coerce")
    coerced = 0
    for c in ("Sales_units", "Price_eur"):
        before = df[c].notna()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        coerced += int((before & df[c].isna()).sum())
    attrs = dict(df.attrs)
    attrs["coerced"] = coerced
    attrs["bad_weeks"] = int(df["Week"].isna().sum())
    df = df[df["Week"].notna()]
    df = df[COLS].sort_values(["Series", "Week"]).reset_index(drop=True)
    df.attrs.update(attrs)
    return df


def validate(df: pd.DataFrame) -> list[dict]:
    """Check loaded data before analysis. level 'error' stops the analysis, 'warning' informs."""
    out = []
    err = lambda m: out.append(dict(level="error", message=m))  # noqa: E731
    warn = lambda m: out.append(dict(level="warning", message=m))  # noqa: E731
    if df.empty or df["Sales_units"].notna().sum() == 0:
        err("No sales figures found.")
        return out
    if df.attrs.get("bad_weeks"):
        warn(f"{df.attrs['bad_weeks']} row(s) with an unreadable date were skipped.")
    if df.attrs.get("coerced"):
        warn(f"{df.attrs['coerced']} non-numeric sales / price value(s) were treated as missing.")
    if df.attrs.get("unmatched"):
        warn(f"{df.attrs['unmatched']} row(s) appear in only one of the two files (sales / prices).")
    if (df["Sales_units"] < 0).any():
        err(f"{int((df['Sales_units'] < 0).sum())} negative sales value(s) – please correct the file.")
    if (df["Price_eur"] <= 0).any():
        err(f"{int((df['Price_eur'] <= 0).sum())} price(s) of zero or below – please correct the file.")
    dup = df.duplicated(["Series", "Week"]).sum()
    if dup:
        warn(f"{int(dup)} duplicate series-week row(s); the first one is used.")
    for s, g in df.dropna(subset=["Sales_units"]).groupby("Series"):
        w = g["Week"].drop_duplicates().sort_values()
        gaps = w.diff().dt.days.dropna()
        if len(gaps) and (gaps % 7 != 0).any():
            err(f"{s}: dates are not weekly (steps of {sorted(set(gaps.astype(int)))[:3]} days).")
        if len(w) < 30:
            warn(f"{s}: only {len(w)} weeks of sales – several methods will fall back to simpler ones.")
        if df.loc[df["Series"] == s, "Price_eur"].notna().sum() == 0:
            warn(f"{s}: no prices at all – price analysis and price models are not possible.")
    return out


# --------------------------------------------------------------------------- calendar
def event_flags(weeks: pd.Series) -> pd.DataFrame:
    """Generic retail calendar flags for Monday-starting weeks (German market).

    bf      Black-Friday / Cyber week window (week Monday between 20 Nov and 3 Dec)
    xmas    pre-Christmas weeks (Monday between 4 Dec and 21 Dec)
    """
    w = pd.to_datetime(weeks)
    md = w.dt.month * 100 + w.dt.day
    return pd.DataFrame({
        "bf": ((md >= 1120) & (md <= 1203)).astype(int).values,
        "xmas": ((md >= 1204) & (md <= 1221)).astype(int).values,
    }, index=weeks.index)


# --------------------------------------------------------------------------- cleaning
@dataclass
class Dataset:
    raw: pd.DataFrame                    # as loaded
    hist: pd.DataFrame                   # observed weeks, cleaned
    future_weeks: pd.DatetimeIndex       # weeks to forecast (may be empty)
    issues: list[dict] = field(default_factory=list)

    @property
    def series(self) -> list[str]:
        return sorted(self.hist["Series"].unique(), key=lambda s: (_split_series(s)[1], s))

    def get(self, series: str) -> pd.DataFrame:
        return self.hist[self.hist["Series"] == series].set_index("Week").sort_index()


def prepare(df: pd.DataFrame, horizon: int = 13) -> Dataset:
    """Split history / future, impute prices, flag issues."""
    df = df.copy()
    last_obs = df.loc[df["Sales_units"].notna(), "Week"].max()
    hist = df[df["Week"] <= last_obs].copy()
    fut = sorted(df.loc[df["Week"] > last_obs, "Week"].unique())
    if len(fut) < horizon:  # extend calendar if the file carries no future rows
        start = last_obs if not fut else fut[-1]
        extra = pd.date_range(start + pd.Timedelta(weeks=1), periods=horizon - len(fut), freq="7D")
        fut = list(fut) + list(extra)
    issues: list[dict] = []

    out = []
    for s, g in hist.groupby("Series"):
        g = g.sort_values("Week").copy()
        # duplicate / gap checks
        if g["Week"].duplicated().any():
            issues.append(dict(series=s, week=None, type="duplicate weeks",
                               detail=f"{int(g['Week'].duplicated().sum())} duplicated rows; first kept"))
            g = g.drop_duplicates("Week")
        full = pd.date_range(g["Week"].min(), g["Week"].max(), freq="7D")
        if len(full) != len(g):
            issues.append(dict(series=s, week=None, type="calendar gap",
                               detail=f"{len(full) - len(g)} missing weeks inserted as NaN"))
            g = g.set_index("Week").reindex(full).rename_axis("Week").reset_index()
            g["Series"] = s
            g["Region"], g["Product"] = _split_series(s)

        # missing sales stay missing (NaN): excluded from model fitting and from MAPE.
        # Only a recorded 0 counts as a zero-sales week.
        sales_missing = g["Sales_units"].isna()
        for w in g.loc[sales_missing, "Week"]:
            issues.append(dict(series=s, week=w, type="sales missing",
                               detail="kept as missing; excluded from fitting and MAPE"))
        g["sales_missing"] = sales_missing.astype(int)

        # launch: leading block of zero sales
        nz = np.flatnonzero(g["Sales_units"].values > 0)
        first_sale = g["Week"].iloc[nz[0]] if len(nz) else pd.NaT
        g["active"] = (g["Week"] >= first_sale).astype(int)
        if len(nz) and nz[0] > 0:
            issues.append(dict(series=s, week=first_sale, type="launch",
                               detail=f"no sales in first {nz[0]} weeks; series starts {first_sale:%Y-%m-%d}"))

        zero_in_life = g[(g["active"] == 1) & (g["Sales_units"] == 0)]
        for w in zero_in_life["Week"]:
            issues.append(dict(series=s, week=w, type="zero sales",
                               detail="zero sales after first sale (gap / stock-out?)"))

        # prices: missing price with positive sales -> last known earlier price (forward fill,
        # never a later week: no look-ahead in the backtest). Missing price with zero sales is
        # expected (no transactions -> no average price). Only if no earlier price exists at all
        # (first selling week) is the first known price used, and that is flagged separately.
        miss = g["Price_eur"].isna()
        g["price_imputed"] = (miss & (g["Sales_units"] > 0)).astype(int)
        g["Price"] = g["Price_eur"].ffill()
        no_earlier = g["Price"].isna() & (g["active"] == 1)
        for w in g.loc[(g["price_imputed"] == 1) & ~no_earlier, "Week"]:
            issues.append(dict(series=s, week=w, type="price missing",
                               detail="positive sales but no price; last known earlier price used"))
        for w in g.loc[no_earlier, "Week"]:
            issues.append(dict(series=s, week=w, type="price missing",
                               detail="no earlier price available; first known price used"))
        g["Price"] = g["Price"].bfill()

        # unusual observations: robust z-score on log sales around a rolling median
        y = np.log1p(g["Sales_units"])
        med = y.rolling(9, center=True, min_periods=3).median()
        mad = (y - med).abs().rolling(25, center=True, min_periods=5).median()
        z = (y - med) / (1.4826 * mad.replace(0, np.nan))
        g["outlier"] = ((z.abs() > 3.5) & (g["active"] == 1)).astype(int)

        pmed = g["Price"].rolling(9, center=True, min_periods=3).median()
        g["price_jump"] = ((g["Price"] / pmed - 1).abs() > 0.5).astype(int)
        for _, r in g[g["price_jump"] == 1].iterrows():
            issues.append(dict(series=s, week=r["Week"], type="unusual price",
                               detail=f"price {r['Price']:.2f} vs local median {pmed[_]:.2f}"))
        out.append(g)

    hist = pd.concat(out, ignore_index=True)
    hist = pd.concat([hist, event_flags(hist["Week"])], axis=1)
    # regional consistency: same product, same week, very different N/S ratio
    issues += _regional_checks(hist)
    if df.attrs.get("unmatched"):
        issues.append(dict(series="all", week=None, type="unmatched rows",
                           detail=f"{df.attrs['unmatched']} rows present in only one of the two files"))
    return Dataset(raw=df, hist=hist, future_weeks=pd.DatetimeIndex(fut[:max(horizon, len(fut))]),
                   issues=issues)


def _regional_checks(hist: pd.DataFrame) -> list[dict]:
    issues = []
    for prod, g in hist.groupby("Product"):
        piv = g.pivot(index="Week", columns="Region", values="Sales_units")
        if piv.shape[1] != 2:
            continue
        a, b = piv.columns
        valid = (piv[a] > 20) & (piv[b] > 20)
        ratio = np.log(piv.loc[valid, b] / piv.loc[valid, a])
        dev = ratio - ratio.median()
        mad = 1.4826 * dev.abs().median()
        for w, d in dev[dev.abs() > max(4 * mad, np.log(1.8))].items():
            issues.append(dict(series=f"{a}/{b} {prod}", week=w, type="regional mismatch",
                               detail=f"{b}/{a} ratio {np.exp(ratio[w]):.2f} vs usual {np.exp(ratio.median()):.2f}"))
    return issues


# --------------------------------------------------------------------------- summaries
def series_summary(ds: Dataset) -> pd.DataFrame:
    rows = []
    tot = ds.hist["Sales_units"].sum()
    for s in ds.series:
        g = ds.get(s)
        act = g[g["active"] == 1]
        y = act["Sales_units"]
        rows.append(dict(
            Series=s, Region=g["Region"].iloc[0], Product=g["Product"].iloc[0],
            Weeks=len(g), Active_weeks=len(act), First_sale=act.index.min(),
            Units=int(g["Sales_units"].sum()), Share=g["Sales_units"].sum() / tot,
            Mean_week=y.mean(), CV=y.std() / y.mean() if y.mean() else np.nan,
            Zero_weeks=int((y == 0).sum()), Missing_sales=int(y.isna().sum()),
            Price_missing=int(g["Price_eur"].isna().sum()),
            Price_imputed=int(g["price_imputed"].sum()), Outliers=int(g["outlier"].sum()),
            Median_price=g["Price"].median(),
        ))
    return pd.DataFrame(rows)


def issues_frame(ds: Dataset) -> pd.DataFrame:
    if not ds.issues:
        return pd.DataFrame(columns=["series", "week", "type", "detail"])
    f = pd.DataFrame(ds.issues)
    f["week"] = pd.to_datetime(f["week"])
    return f.sort_values(["type", "series", "week"]).reset_index(drop=True)


def lifecycle(ds: Dataset, recent: int = 4, before: int = 13, low: float = 0.4,
              high: float = 2.5) -> pd.DataFrame:
    """Launch / gap / recent-level-change check per series (generic rules, no SKU knowledge).

    launch        first week with sales is later than the first week in the file
    gaps          runs of zero-sales weeks after launch (temporary gap vs. withdrawal)
    recent level  median of the last `recent` weeks vs. median of the `before` weeks prior;
                  below `low` -> possible withdrawal / phase-out, above `high` -> possible relaunch
    """
    rows = []
    for s in ds.series:
        g = ds.get(s)
        y = g["Sales_units"].values
        act = g["active"].values == 1
        first = g.index[act][0] if act.any() else pd.NaT
        z = (y == 0) & act
        runs, run = [], 0
        for v in z:
            if v:
                run += 1
            elif run:
                runs.append(run); run = 0
        if run:
            runs.append(run)
        ya = y[act]
        r_now = np.nanmedian(ya[-recent:]) if len(ya) >= recent else np.nan
        r_before = np.nanmedian(ya[-recent - before:-recent]) if len(ya) >= recent + before else np.nan
        ratio = r_now / r_before if r_before and r_before > 0 else np.nan
        if len(runs) and z[-1]:
            status = "no sales at the end of the history: possible withdrawal"
        elif np.isfinite(ratio) and ratio < low:
            status = f"last {recent} weeks at {ratio:.0%} of the previous level: possible phase-out"
        elif np.isfinite(ratio) and ratio > high:
            status = f"last {recent} weeks at {ratio:.1f}x the previous level: possible relaunch"
        elif first is not pd.NaT and first > g.index[0]:
            status = f"launched {first:%Y-%m-%d}; selling since"
        else:
            status = "selling throughout"
        rows.append(dict(Series=s, First_sale=first, Zero_runs=len(runs),
                         Longest_gap=max(runs) if runs else 0,
                         Recent_vs_before=ratio, Status=status))
    return pd.DataFrame(rows)
