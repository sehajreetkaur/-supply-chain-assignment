"""Build the 10-slide management report (PowerPoint) from the pipeline outputs.

    python scripts/run_pipeline.py      # figures + CSVs
    python scripts/build_deck.py        # -> report/HafenHome_demand_planning.pptx

Numbers quoted on the slides are read from output/*.csv where they are single figures; the
narrative reflects the analysis of the sample data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output"
FIG = OUT / "figures"
REPORT = ROOT / "report"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x2F, 0x66, 0x90)
ORANGE = RGBColor(0xE0, 0x7A, 0x1F)
GREEN = RGBColor(0x3A, 0x7D, 0x44)
RED = RGBColor(0xB2, 0x3A, 0x48)
GREY = RGBColor(0x5B, 0x5B, 0x5B)
LIGHT = RGBColor(0xF2, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.5)


# =========================================================================== helpers
def text(slide, x, y, w, h, paras, size=14, color=GREY, bold=False, anchor=MSO_ANCHOR.TOP,
         align=PP_ALIGN.LEFT, spacing=6, fill=None, line=None, inset=0.08):
    """paras: list of str or (str, dict(size,bold,color,bullet)) items. '**x**' marks bold runs."""
    box = slide.shapes.add_textbox(x, y, w, h) if fill is None else slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, x, y, w, h)
    if fill is not None:
        box.fill.solid(); box.fill.fore_color.rgb = fill
        if line is None:
            box.line.fill.background()
        else:
            box.line.color.rgb = line
        box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(inset))
    for i, p in enumerate(paras):
        opts = {}
        if isinstance(p, tuple):
            p, opts = p
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = opts.get("align", align)
        par.space_after = Pt(opts.get("spacing", spacing))
        bullet = opts.get("bullet", False)
        if bullet:
            p = "•  " + p
        parts = p.split("**")
        for k, part in enumerate(parts):
            if not part:
                continue
            r = par.add_run()
            r.text = part
            r.font.name = FONT
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold) or (k % 2 == 1)
            r.font.color.rgb = opts.get("color", color)
    return box


def picture(slide, path, x, y, w=None, h=None):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio, centred."""
    im = Image.open(path)
    ar = im.width / im.height
    if w is not None and h is not None:
        if w / h > ar:
            pw, ph = int(h * ar), h
        else:
            pw, ph = w, int(w / ar)
        x, y = x + (w - pw) // 2, y + (h - ph) // 2
        return slide.shapes.add_picture(str(path), x, y, pw, ph)
    return slide.shapes.add_picture(str(path), x, y, w, h)


def header(prs, title, kicker, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), H)
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, MARGIN, Inches(0.28), W - 2 * MARGIN, Inches(0.35), [kicker.upper()], size=11,
         color=ORANGE, bold=True)
    text(s, MARGIN, Inches(0.55), W - 2 * MARGIN, Inches(0.9), [title], size=26, color=NAVY, bold=True)
    text(s, MARGIN, H - Inches(0.42), Inches(9), Inches(0.3),
         ["Hafen & Home · Demand planning · sales and prices Jul 2020 – Apr 2022, 5 product groups × 2 regions"],
         size=9, color=RGBColor(0x99, 0x99, 0x99))
    text(s, W - MARGIN - Inches(1), H - Inches(0.42), Inches(1), Inches(0.3), [str(n)], size=9,
         color=RGBColor(0x99, 0x99, 0x99), align=PP_ALIGN.RIGHT)
    return s


def callout(slide, x, y, w, h, big, small, color=BLUE):
    text(slide, x, y, w, h, [(big, dict(size=26, bold=True, color=color, spacing=2)),
                             (small, dict(size=11.5, color=GREY))], fill=LIGHT, inset=0.14)


# =========================================================================== data
def load():
    d = {}
    d["summ"] = pd.read_csv(OUT / "series_summary.csv")
    d["iss"] = pd.read_csv(OUT / "data_quality_issues.csv")
    d["ev"] = pd.read_csv(OUT / "promo_events.csv", parse_dates=["Week"])
    d["el"] = pd.read_csv(OUT / "elasticities.csv")
    d["met"] = pd.read_csv(OUT / "backtest_metrics.csv")
    d["sel"] = pd.read_csv(OUT / "method_selection.csv")
    d["fc"] = pd.read_csv(OUT / "forecast_13w_long.csv", parse_dates=["Week"])
    d["hist"] = pd.read_csv(ROOT / "data" / "sales_price_long.csv", parse_dates=["Week"]).dropna(
        subset=["Sales_units"])
    d["da"] = pd.read_csv(OUT / "discount_advice.csv")
    d["ms"] = pd.read_csv(OUT / "margin_sensitivity.csv")
    d["vs"] = pd.read_csv(OUT / "validation_holdout.csv")
    sc = OUT / "demand_scenarios_13w.csv"
    d["sc"] = pd.read_csv(sc, parse_dates=["Week"]) if sc.exists() else pd.DataFrame()
    return d


def style_table(tb, rows, cols, size=10, right=()):
    for r_ in range(rows):
        for c_ in range(cols):
            cell = tb.cell(r_, c_)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            for par in cell.text_frame.paragraphs:
                par.alignment = PP_ALIGN.RIGHT if c_ in right else PP_ALIGN.LEFT
                for run in par.runs:
                    run.font.size = Pt(size); run.font.name = FONT
                    run.font.bold = r_ == 0
                    run.font.color.rgb = WHITE if r_ == 0 else GREY
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_ == 0 else (LIGHT if r_ % 2 else WHITE)


def build():
    d = load()
    ev, el, met, sel, fc, hist, summ = d["ev"], d["el"], d["met"], d["sel"], d["fc"], d["hist"], d["summ"]
    resp = set(el.loc[el["ci_high"] < 0, "Product"])
    evr = ev[ev["Product"].isin(resp)]
    mape_sel = sel["MAPE"].mean()
    mape_naive = met[met["method"] == "naive"]["MAPE"].mean()
    fc_tot = fc["Forecast_units"].sum()
    from hhdp.models import METHODS, SHORT
    sel_prod = sel.assign(P=sel["Series"].str.split().str[1]).drop_duplicates("P").set_index("P")["best_method"]
    da, ms, vs, sc = d["da"], d["ms"], d["vs"], d["sc"]
    ly = hist[(hist["Week"] >= fc["Week"].min() - pd.Timedelta(weeks=52)) &
              (hist["Week"] <= fc["Week"].max() - pd.Timedelta(weeks=52))]["Sales_units"].sum()

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # ----------------------------------------------------------------------- 1 title + summary
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(5.2), H)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    text(s, Inches(0.6), Inches(0.9), Inches(4.3), Inches(0.4), ["HAFEN & HOME · BUYING MEETING"],
         size=12, color=ORANGE, bold=True)
    text(s, Inches(0.6), Inches(1.4), Inches(4.3), Inches(2.6),
         ["Do price cuts pay off – and what will we sell?"], size=34, color=WHITE, bold=True)
    text(s, Inches(0.6), Inches(4.3), Inches(4.3), Inches(2.2),
         ["Demand planning suite, sales & price analysis and 13-week forecast",
          ("10 weekly series · 5 product groups × North / South · 6 Jul 2020 – 4 Apr 2022 · "
           "forecast 11 Apr – 4 Jul 2022", dict(size=12, color=RGBColor(0xC8, 0xD3, 0xDF)))],
         size=15, color=WHITE)
    text(s, Inches(5.7), Inches(0.75), Inches(7.1), Inches(0.5), ["The answers in brief"], size=20,
         color=NAVY, bold=True)
    pr = evr.groupby(pd.cut(evr["discount"], [0.15, 0.25, 1.0], include_lowest=True), observed=False)["pays_profit"].mean()
    hol = evr[evr["event"].notna()]
    answers = [
        ("Price cuts sell a lot more – but rarely make more money.",
         f"In groups {' & '.join(map(str, sorted(resp)))} (the only ones that respond to price) a typical cut of "
         f"{evr['discount'].median():.0%} lifted units by {evr['uplift'].median():+.0%}, enough to grow revenue in "
         f"{evr['pays_revenue'].mean():.0%} of weeks but gross profit in only {evr['pays_profit'].mean():.0%} "
         f"(50% margin assumed)."),
        ("Depth and margin decide it.",
         f"Cuts of 15–25% paid in profit {pr.iloc[0]:.0%} of the time; deeper than 35% never did. All cuts together "
         f"only pay at a ~60% gross margin – the maximum sensible discount per margin is on slide 7."),
        ("Both are right about the holidays.",
         f"Demand rises before Black Friday and Christmas even at regular price (×1.3–1.9 for most groups), "
         f"yet holiday price cuts still beat that baseline: {hol['pays_profit'].mean():.0%} paid in profit. "
         f"The same promotions worked in both regions."),
        ("Expected sales: ~{:,.0f} units in the next 13 weeks.".format(round(fc_tot, -2)),
         f"Sales forecast at regular price (last year {ly:,.0f}); backtest MAPE {mape_sel:.0%} vs {mape_naive:.0%} "
         f"naive. Group 5 is uncertain (scenarios on slide 10). Order quantities also need stock, open "
         f"orders and lead times – not part of this data."),
    ]
    y = Inches(1.35)
    for i, (head, body) in enumerate(answers):
        num_ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(5.7), y + Inches(0.05), Inches(0.42), Inches(0.42))
        num_.fill.solid(); num_.fill.fore_color.rgb = [BLUE, ORANGE, GREEN, NAVY][i]; num_.line.fill.background()
        tf = num_.text_frame; tf.margin_left = tf.margin_right = 0
        r = tf.paragraphs[0].add_run(); r.text = str(i + 1); r.font.size = Pt(14); r.font.bold = True
        r.font.color.rgb = WHITE; r.font.name = FONT; tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        text(s, Inches(6.3), y, Inches(6.5), Inches(1.4),
             [(head, dict(size=15, bold=True, color=NAVY, spacing=3)), (body, dict(size=12.5))])
        y += Inches(1.42)

    # ----------------------------------------------------------------------- 2 data quality
    s = header(prs, "The data is complete enough to plan on – after four fixes", "1 · Data check", 2)
    picture(s, FIG / "01_data_overview.png", MARGIN, Inches(1.45), Inches(8.3), Inches(3.6))
    iss = d["iss"]
    n_imp = int(summ["Price_imputed"].sum())
    n_out = int(summ["Outliers"].sum())
    text(s, Inches(9.0), Inches(1.45), Inches(3.85), Inches(5.4), [
        ("What we checked", dict(size=15, bold=True, color=NAVY)),
        (f"Sales and price files matched by week × region × group: **10 series × 92 weeks**, no "
         f"duplicates or calendar gaps; 13 empty weeks = forecast horizon.", dict(bullet=True)),
        (f"**Group 5 starts late** (31 Aug 2020): leading zeros = not yet listed, so its history starts "
         f"at the first sale. The two zero weeks after launch are kept as gaps.", dict(bullet=True)),
        (f"**{n_imp} weeks with sales but no price** → last known earlier price (never a later week, so "
         f"the backtest cannot look ahead), flagged. Missing sales would stay missing, not zero. "
         f"Missing price with zero sales is expected (no transactions).", dict(bullet=True)),
        (f"**{n_out} unusual weeks** (robust z-score) are mostly real promotions and holiday peaks: kept, "
         f"but excluded when estimating the regular-price level.", dict(bullet=True)),
        ("The price is an **average realised price**. In groups 2, 4 and 5 it moves with season and "
         "product mix, not promotions – we do not read those moves as price cuts.", dict(bullet=True)),
    ], size=12.5)
    text(s, MARGIN, Inches(5.25), Inches(8.3), Inches(1.6), [
        ("Regional check:", dict(size=12.5, bold=True, color=NAVY)),
        ("South sells 1.2–1.3× North in groups 1–4 and the same as North in group 5. Weeks where the "
         "ratio breaks sharply (mostly group 3) are listed in the suite under ① Data check – they are "
         "promotions run in one region only, not data errors.", dict(size=12.5))])

    # ----------------------------------------------------------------------- 3 history
    s = header(prs, "Five groups, three stories: shrinking, growing, launching late",
               "2 · Sales history", 3)
    picture(s, FIG / "03_groups.png", MARGIN, Inches(1.4), Inches(7.9), Inches(5.6))
    h = hist.assign(yr=np.where(hist["Week"] >= "2021-07-05", "y2", "y1"))
    yy = h.groupby(["Product", "yr"])["Sales_units"].sum().unstack()
    g = (yy["y2"] / yy["y1"] - 1)
    share = summ.groupby("Product")["Share"].sum()
    text(s, Inches(8.6), Inches(1.45), Inches(4.25), Inches(5.5), [
        ("Group 1 – biggest, but shrinking", dict(size=13.5, bold=True, color=BLUE, spacing=2)),
        (f"{share[1]:.0%} of units. On a price cut one week in three, yet the second year sold "
         f"{g[1]:+.0%} vs the first and the latest 13 weeks run 30–40% below last year.", dict(size=12)),
        ("Groups 2 and 3 – growing", dict(size=13.5, bold=True, color=GREEN, spacing=2)),
        (f"Year two vs year one: group 2 {g[2]:+.0%}, group 3 {g[3]:+.0%}. Group 2 grows almost without "
         f"discounts; its record week (Black Friday 2021, ~11,800 units) was at regular price.",
         dict(size=12)),
        ("Group 4 – the steady seller", dict(size=13.5, bold=True, color=NAVY, spacing=2)),
        (f"Lowest volatility (CV ≈ 0.6), practically never discounted, spring peak in Mar–May.",
         dict(size=12)),
        ("Group 5 – launch, then a different product?", dict(size=13.5, bold=True, color=ORANGE, spacing=2)),
        ("Launched Aug 2020 at ~€12–17 and ~10–30 units/week with occasional one-week spikes. From mid-Dec 2021 "
         "the average price jumps to ~€40 and volume to 300–900 – a mix shift (premium variant), not a "
         "price effect. The last week is back at €19 and 34 / 57 units: possible phase-out.", dict(size=12)),
    ], size=12)

    # ----------------------------------------------------------------------- 4 seasonality
    s = header(prs, "“We always sell more before the holidays” – true, even at regular price",
               "2 · Seasonality & regions", 4)
    picture(s, FIG / "04_steady_spiky.png", MARGIN, Inches(1.45), Inches(8.4), Inches(2.65))
    picture(s, FIG / "02_share.png", MARGIN, Inches(4.2), Inches(4.4), Inches(2.85))
    bf = el.set_index("Product")
    tbl = s.shapes.add_table(6, 4, Inches(5.1), Inches(4.3), Inches(3.8), Inches(2.4)).table
    for j, hname in enumerate(["Group", "Black Friday", "Pre-Christmas", "South / North"]):
        c = tbl.cell(0, j); c.text = hname
    for i, p in enumerate(bf.index, start=1):
        vals = [f"{p}", f"×{bf.loc[p, 'bf_multiplier']:.1f}", f"×{bf.loc[p, 'xmas_multiplier']:.1f}",
                f"×{bf.loc[p, 'south_vs_north']:.2f}"]
        for j, v in enumerate(vals):
            tbl.cell(i, j).text = v
    for r_ in range(6):
        for c_ in range(4):
            cell = tbl.cell(r_, c_)
            for par in cell.text_frame.paragraphs:
                par.alignment = PP_ALIGN.CENTER
                for run in par.runs:
                    run.font.size = Pt(11); run.font.name = FONT
                    run.font.bold = r_ == 0
                    run.font.color.rgb = WHITE if r_ == 0 else GREY
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY if r_ == 0 else (LIGHT if r_ % 2 else WHITE)
    text(s, Inches(9.15), Inches(1.45), Inches(3.7), Inches(5.6), [
        ("Steady vs spiky", dict(size=13.5, bold=True, color=NAVY, spacing=2)),
        ("The steady seller follows the season and barely reacts to price. The spiky seller's peaks are "
         "its holiday weeks – the orange price cuts are rare.", dict(size=12)),
        ("Holiday lift at regular price", dict(size=13.5, bold=True, color=NAVY, spacing=2)),
        ("A demand model on both regions (log units ~ price vs regular, regular price level, quarter, "
         "trend, holiday flags) estimates how much more each group sells in the Black Friday and "
         "pre-Christmas windows **without** a discount (table). Group 5's numbers reflect its product-mix shift.",
         dict(size=12)),
        ("Why it matters", dict(size=13.5, bold=True, color=NAVY, spacing=2)),
        ("A holiday promotion must be compared with a holiday baseline. The suite raises the regular-price "
         "estimate by this multiplier, so only the extra units the discount caused are credited to it.",
         dict(size=12)),
        ("Regions", dict(size=13.5, bold=True, color=NAVY, spacing=2)),
        ("South is the larger region (×1.2–1.4) with the same timing and promotions – one plan, scaled.",
         dict(size=12)),
    ])

    # ----------------------------------------------------------------------- 5 price cuts
    s = header(prs, "Price cuts win volume and revenue – but most do not pay back the margin",
               "3 · Price cuts", 5)
    picture(s, FIG / "05_promo_scatter.png", MARGIN, Inches(1.4), Inches(6.3), Inches(4.85))
    x0 = Inches(7.1)
    callout(s, x0, Inches(1.5), Inches(1.85), Inches(1.15), f"{evr['uplift'].median():+.0%}",
            "typical extra units on a cut")
    callout(s, x0 + Inches(1.95), Inches(1.5), Inches(1.85), Inches(1.15), f"{evr['breakeven_rev'].median():+.0%}",
            "needed to keep revenue", ORANGE)
    callout(s, x0 + Inches(3.9), Inches(1.5), Inches(1.85), Inches(1.15), f"{evr['pays_profit'].mean():.0%}",
            "of cuts grew gross profit", RED)
    text(s, x0, Inches(2.85), Inches(5.75), Inches(4.2), [
        ("Method – “how much would we have sold at the regular price?”", dict(size=13.5, bold=True, color=NAVY)),
        ("**Reference price** = 13-week rolling median of non-discounted weeks. A week is a **price cut** if "
         "the price is ≥ 15% below it.", dict(bullet=True)),
        ("**Regular-price baseline** = median units of nearby regular weeks, × the holiday multiplier in "
         "holiday weeks (cross-checked with the demand model).", dict(bullet=True)),
        ("**Break-even uplift**: revenue = ref / promo price − 1; profit = (ref − cost) / (promo − cost) − 1, "
         "cost = 50% of the regular price (adjustable in the suite).", dict(bullet=True)),
        ("Findings", dict(size=13.5, bold=True, color=NAVY)),
        (f"Groups {' & '.join(map(str, sorted(resp)))}: {len(evr)} cut weeks; {evr['pays_revenue'].mean():.0%} grew revenue, "
         f"only {evr['pays_profit'].mean():.0%} grew profit. Total vs regular price: revenue "
         f"{evr['rev_gain'].sum() / 1e3:+,.0f} k€, gross profit {evr['profit_gain'].sum() / 1e3:+,.0f} k€.",
         dict(bullet=True)),
        ("**No pull-forward**: the week after a cut runs at its normal level (median 0 to +10%).",
         dict(bullet=True)),
        ("Groups 2, 4, 5 show no measurable price response (elasticity not significantly negative): their few ‘cut’ weeks are mix effects.",
         dict(bullet=True)),
    ], size=12)

    # ----------------------------------------------------------------------- 6 case
    top = ev.loc[ev["extra_units"].idxmax()]
    pair = ev[(ev["Product"] == top["Product"]) & (ev["Week"] == top["Week"])].sort_values("Region")
    s = header(prs, "The best promotion: the discount, not the season, drove the extra units", "3 · The promotion in question", 6)
    picture(s, FIG / "07_promo_case.png", MARGIN, Inches(1.45), Inches(8.0), Inches(4.4))
    lines = []
    for _, r in pair.iterrows():
        lines.append((f"**{r['Series']}**: sold {r['Sales_units']:,.0f}; at regular price ≈ {r['baseline']:,.0f} "
                      f"(incl. holiday lift) → {r['extra_units']:,.0f} extra units, {r['uplift']:+.0%} vs "
                      f"{r['breakeven_rev']:+.0%} needed for revenue and {r['breakeven_profit']:+.0%} for profit.",
                      dict(bullet=True)))
    text(s, Inches(8.8), Inches(1.45), Inches(4.05), Inches(5.6), [
        ("Head of sales vs regional buyer", dict(size=14, bold=True, color=NAVY)),
        (f"Week of {top['Week']:%d %b %Y}, group {top['Product']}, −{top['discount']:.0%} in the "
         f"{top['event']} window – the most extra units of any price cut in the data.", dict(size=12)),
        *lines,
        ("Verdict", dict(size=14, bold=True, color=NAVY)),
        ("The buyer is right that the week would have been strong anyway (+40% holiday lift), but that "
         "explains only ~10% of the extra volume. The discount itself paid for itself in revenue **and** "
         "profit in both regions.", dict(size=12)),
        ("Repeat it – with the same shallow depth (~20%) and in the same holiday window. Pre-holiday "
         f"cuts paid in profit {hol['pays_profit'].mean():.0%} of the time; the same discount in a normal "
         "week usually does not.", dict(size=12, bold=True, color=GREEN)),
    ], size=12)
    text(s, MARGIN, Inches(6.0), Inches(8.0), Inches(0.9), [
        "Answer for any week in the suite: ③ Price cuts → pick the week → actual vs regular-price estimate, "
        "uplift needed, revenue and profit verdict, and the same week in the other region."],
        size=11.5, color=GREY, fill=LIGHT, inset=0.12)

    # ----------------------------------------------------------------------- 7 depth & margin
    s = header(prs, "Whether a price cut pays depends on margin and depth",
               "3 · When does a discount pay?", 7)
    picture(s, FIG / "06_discount_depth.png", MARGIN, Inches(1.4), Inches(4.15), Inches(3.1))
    picture(s, FIG / "08_margin_sensitivity.png", Inches(4.75), Inches(1.4), Inches(4.15), Inches(3.1))
    groups = sorted(da["Product"].astype(str).unique())
    margins = sorted(da["margin"].unique())
    cols = 1 + 2 * len(groups)
    tb = s.shapes.add_table(len(margins) + 1, cols, Inches(9.05), Inches(1.45), Inches(3.8),
                            Inches(0.36) * (len(margins) + 1)).table
    tb.cell(0, 0).text = "Margin"
    for k, gname in enumerate(groups):
        tb.cell(0, 1 + 2 * k).text = f"G{gname} elasticity"
        tb.cell(0, 2 + 2 * k).text = f"G{gname} observed"
    for i, m in enumerate(margins, start=1):
        tb.cell(i, 0).text = f"{m:.0%}"
        for k, gname in enumerate(groups):
            r = da[(da["Product"].astype(str) == gname) & (da["margin"] == m)].iloc[0]
            tb.cell(i, 1 + 2 * k).text = "none" if r["max_discount_elasticity"] <= 0 else f"≤{r['max_discount_elasticity']:.0%}"
            tb.cell(i, 2 + 2 * k).text = str(r["max_discount_observed"]).replace("up to ", "≤")
    style_table(tb, len(margins) + 1, cols, size=10)
    text(s, Inches(9.05), Inches(1.45) + Inches(0.36) * (len(margins) + 1) + Inches(0.08), Inches(3.8), Inches(1.6), [
        ("Maximum discount that still breaks even on gross profit. **Elasticity**: if demand follows the "
         "group's average price elasticity. **Observed**: deepest discount band where ≥ 50% of real "
         "promotion weeks paid off.", dict(size=10)),
    ])
    mg = ms[(ms["level"] == "group") & ms["Product"].astype(str).isin(groups)]
    pays = mg[mg["pays_overall"]].groupby("Product")["margin"].min()
    e1 = el.set_index(el["Product"].astype(str))
    text(s, MARGIN, Inches(4.75), Inches(12.3), Inches(2.3), [
        ("**Margin sensitivity:** all price cuts of groups " + " & ".join(groups) + " together lose gross profit at "
         "30–50% margin and only pay at " + ", ".join(f"group {p_}: ≥{v:.0%}" for p_, v in pays.items()) +
         " (sensitivity table and CSV in the suite, tab ③). Ask Finance for the real margins before agreeing budgets.",
         dict(bullet=True)),
        ("**By the average elasticity no discount breaks even on profit** at any margin up to 60% (group 1 "
         f"{e1.loc['1', 'elasticity']:.1f}, group 3 {e1.loc['3', 'elasticity']:.1f}: demand rises less than the "
         "margin falls). **Real promotion weeks did better** – display, advertising and the event lift sales far beyond the "
         "price effect: observed cuts paid up to 25% in group 3 (35% at 60% margin) and up to 25–35% in group 1 "
         "at 40–60% margin (none at 30%).",
         dict(bullet=True)),
        ("**Advice:** treat ~25% as the upper limit for a promotion that must pay for itself, only with promotion "
         "support (not a silent price cut), and preferably in the Black Friday / pre-Christmas windows; stop deeper cuts.",
         dict(bullet=True)),
    ], size=12)

    # ----------------------------------------------------------------------- 8 suite
    s = header(prs, "The planning suite: one question per tab, from import to download",
               "4 · Demand planning suite", 8)
    shots = [("app_3b_promo_detail.png", "③ Price cuts – did this promotion pay?"),
             ("app_3c_promo_robust.png", "③ Is the verdict robust? Baselines and margins"),
             ("app_4_accuracy.png", "④ Accuracy – 15 methods, fallbacks shown"),
             ("app_5b_group5.png", "⑤ Forecast – with low / high scenarios")]
    sw, sh_ = Inches(4.05), Inches(2.48)
    for k, (f, cap) in enumerate(shots):
        cx = MARGIN + (k % 2) * (sw + Inches(0.15))
        cy = Inches(1.45) + (k // 2) * (sh_ + Inches(0.42))
        pic = picture(s, FIG / f, cx, cy, sw, sh_)
        pic.line.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
        text(s, cx, cy + sh_ + Inches(0.02), sw, Inches(0.3), [cap], size=10.5, color=NAVY, bold=True)
    text(s, Inches(8.9), Inches(1.45), Inches(3.95), Inches(5.6), [
        ("How a planner uses it", dict(size=14, bold=True, color=NAVY)),
        ("**Import**: sample data, one long file or the two wide files – CSV, .xls or .xlsx; matched by week "
         "and series; **checked first** (dates, negatives, non-numeric values, duplicates).", dict(bullet=True)),
        ("**Select** a product group and region in the sidebar; every tab follows.", dict(bullet=True)),
        ("① **Data check**: coverage, filled prices, gaps, unusual weeks, launch / phase-out status.",
         dict(bullet=True)),
        ("② **Sales history**: units vs price with promotions and holidays marked; shares; seasonal index.",
         dict(bullet=True)),
        ("③ **Price cuts**: regular-price estimate, uplift vs break-even per week, other region, verdict under "
         "4 baselines, profit at 30–60% margin, maximum discount.", dict(bullet=True)),
        ("④ **Accuracy**: 15 methods backtested; MAPE, bias, fallbacks labelled; pooled vs per-series best; "
         "out-of-sample check.", dict(bullet=True)),
        ("⑤ **Forecast**: official method, price assumption, 52-week view, low / high scenarios, your own "
         "scenario (planned promotion, adjustment); CSV exports in every tab.", dict(bullet=True)),
        ("Runs in the browser from one HTML file (no install); no SKU-specific text – all messages are "
         "generated from the data.", dict(size=11, color=GREY)),
    ], size=11.5, spacing=4)

    # ----------------------------------------------------------------------- 9 accuracy
    s = header(prs, f"15 methods tested on the same history: the selected ones average {mape_sel:.0%} MAPE",
               "5 · Forecast methods & accuracy", 9)
    picture(s, FIG / "09_accuracy.png", MARGIN, Inches(1.35), Inches(8.3), Inches(3.75))
    mean = met.groupby("method")["MAPE"].mean()
    vsum = vs.groupby("window")[["chosen_MAPE", "official_MAPE", "hindsight_best_MAPE", "naive_MAPE"]].mean()
    choice_txt = "; ".join(f"group {p_}: {SHORT[m]}" for p_, m in sel_prod.sort_index().items())
    fb = met[(met["method"] == "seasonal")]["Fallback_share"].mean()
    text(s, Inches(9.0), Inches(1.35), Inches(3.85), Inches(5.7), [
        ("How we tested", dict(size=13, bold=True, color=NAVY)),
        ("Rolling origin: 13 weeks ahead from every 4th week (11 origins), only with data known at the time; "
         "same weeks for every method; missing weeks excluded.", dict(size=10.5)),
        ("Methods", dict(size=13, bold=True, color=NAVY)),
        ("The brief's five (naive, SES, damped trend, seasonal year-over-year, ARIMAX) plus combinations, "
         "a price model that drops a positive price effect, and simple level methods. **Promotion weeks "
         "(≥15% below regular price) are replaced by nearby regular-week medians before the seasonal "
         "pattern is built** – last year's promotions are not copied into this year.", dict(size=10.5)),
        ("Choice", dict(size=13, bold=True, color=NAVY)),
        (f"Lowest MAPE averaged over both regions → one method per group: {choice_txt}. Best per single "
         f"series is shown in the suite for information. Fallbacks are labelled: e.g. seasonal needs 65 weeks and "
         f"ran as SES in {fb:.0%} of origins. The simple level methods (recent median / mean, regime median, "
         f"MAPE-weighted) were tested but **excluded from selection**: they only won the backtest on noise and "
         f"lost clearly out of sample.", dict(size=10.5)),
        ("Out-of-sample check", dict(size=13, bold=True, color=NAVY)),
        (f"Methods chosen with earlier data only, then scored: **last 13 known weeks "
         f"{vsum.loc['Last 13 known weeks', 'chosen_MAPE']:.1%}**, **Apr–Jul 2021 "
         f"{vsum.loc['Same season last year', 'chosen_MAPE']:.1%}** – vs naive "
         f"{vsum.loc['Last 13 known weeks', 'naive_MAPE']:.0%} / {vsum.loc['Same season last year', 'naive_MAPE']:.0%}. "
         f"Expect real errors around 50%, slightly above the backtest's {mape_sel:.0%}.", dict(size=10.5)),
    ], spacing=3)
    text(s, MARGIN, Inches(5.25), Inches(8.3), Inches(1.75), [
        ("Average MAPE over 10 series: " + " · ".join(f"{SHORT[m]} **{mean[m]:.0%}**" for m in
                                                      ["naive", "ses", "trend", "seasonal", "price", "combo"]) +
         " · cleaned / combined: " + " · ".join(f"{SHORT[m]} **{mean[m]:.0%}**" for m in
                                                ["seasonal_clean", "price_neg", "combo_clean", "mape_weighted"]),
         dict(size=11)),
        ("**Bias:** almost every method forecasts below total volume (average bias "
         f"{met.groupby('method')['Bias'].mean().drop(['naive', 'recent_mean']).min():.0%} to "
         f"{met.groupby('method')['Bias'].mean().drop(['naive', 'recent_mean']).max():.0%}; group 5's winter weeks "
         "pull it down) – MAPE rewards hitting the typical week, not the promotion spikes.", dict(size=11)),
    ], spacing=4)

    # ----------------------------------------------------------------------- 10 forecast
    s = header(prs, f"13-week sales forecast: {fc_tot:,.0f} units at regular price",
               "6 · Forecast for the buying meeting", 10)
    picture(s, FIG / "11_forecast.png", MARGIN, Inches(1.3), Inches(8.4), Inches(3.15))
    t = fc.groupby("Series").agg(fc=("Forecast_units", "sum"), m=("Method", "first"))
    ly_s = hist[(hist["Week"] >= fc["Week"].min() - pd.Timedelta(weeks=52)) &
                (hist["Week"] <= fc["Week"].max() - pd.Timedelta(weeks=52))].groupby("Series")["Sales_units"].sum()
    t["ly"] = ly_s
    inv = {v: k for k, v in METHODS.items()}
    order = sorted(t.index, key=lambda x: (x.split()[1], x))
    rows = len(order) + 2
    tb = s.shapes.add_table(rows, 4, Inches(9.05), Inches(1.35), Inches(3.8), Inches(0.27) * rows).table
    for j, hname in enumerate(["Series", "13 wks", "Last yr", "Method"]):
        tb.cell(0, j).text = hname
    for i, sname in enumerate(order, start=1):
        r = t.loc[sname]
        for j, v in enumerate([sname, f"{r['fc']:,.0f}", f"{r['ly']:,.0f}", SHORT.get(inv.get(r["m"]), r["m"])]):
            tb.cell(i, j).text = v
    for j, v in enumerate(["Total", f"{t['fc'].sum():,.0f}", f"{t['ly'].sum():,.0f}", ""]):
        tb.cell(rows - 1, j).text = v
    tb.columns[0].width = Inches(0.8); tb.columns[1].width = Inches(0.7); tb.columns[2].width = Inches(0.7)
    tb.columns[3].width = Inches(1.6)
    style_table(tb, rows, 4, size=9.5, right=(1, 2))
    for c_ in range(4):
        for par in tb.cell(rows - 1, c_).text_frame.paragraphs:
            for run in par.runs:
                run.font.bold = True
    if len(sc):
        picture(s, FIG / "12_scenarios.png", MARGIN, Inches(4.55), Inches(5.3), Inches(1.85))
        tot = sc.groupby("Series")[["low", "high"]].sum()
        tot["central"] = t["fc"].reindex(tot.index)          # = forecast CSV totals
        sc_txt = "; ".join(f"{k}: low {v['low']:,.0f} · **central {v['central']:,.0f}** · high {v['high']:,.0f}"
                           for k, v in tot.iterrows())
    else:
        sc_txt = "no series with a level shift"
    g2 = [x for x in order if x.endswith(" 2")]
    text(s, Inches(5.95), Inches(4.5), Inches(2.95), Inches(2.5), [
        ("Assumptions", dict(size=12.5, bold=True, color=NAVY)),
        ("Every week at today's regular price; no promotions planned – add agreed ones with the scenario "
         "builder in ⑤.", dict(size=10, bullet=True)),
        ("**This is a sales forecast.** Order quantities also need stock on hand, open orders and supplier "
         "lead times, which are not in the data.", dict(size=10, bullet=True)),
    ], spacing=3)
    text(s, Inches(9.05), Inches(1.35) + Inches(0.27) * rows + Inches(0.12), Inches(3.8),
         H - Inches(0.55) - (Inches(1.35) + Inches(0.27) * rows + Inches(0.12)), [
        ("⚠ Group 5 scenarios (13 weeks)", dict(size=12, bold=True, color=WHITE)),
        (sc_txt + ". Low = level before the December shift; central = official forecast (~30–46 units/week); "
         "high = winter level (~450/week) continues. The last weeks point to a phase-out – confirm with the "
         "category manager. The 52-week view repeats last winter's level from Dec 2022 – only valid if the "
         "winter product line returns.", dict(size=9, color=WHITE)),
        ("⚠ Group 2", dict(size=12, bold=True, color=WHITE)),
        ("Conservative forecast with upside risk: the group grew +72% year on year and the last 13 weeks "
         "ran well above the forecast.", dict(size=9, color=WHITE)),
    ], fill=ORANGE, inset=0.1, spacing=3)

    REPORT.mkdir(exist_ok=True)
    path = REPORT / "HafenHome_demand_planning.pptx"
    prs.save(path)
    print(f"wrote {path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
