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
    return d


def build():
    d = load()
    ev, el, met, sel, fc, hist, summ = d["ev"], d["el"], d["met"], d["sel"], d["fc"], d["hist"], d["summ"]
    resp = set(el.loc[el["ci_high"] < 0, "Product"])
    evr = ev[ev["Product"].isin(resp)]
    mape_sel = sel["MAPE"].mean()
    mape_naive = met[met["method"] == "naive"]["MAPE"].mean()
    fc_tot = fc["Forecast_units"].sum()
    vol_tot = fc["Volume_forecast_units"].sum()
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
         ["Do price cuts pay off – and what should we order?"], size=34, color=WHITE, bold=True)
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
        ("Depth decides it: keep discounts at or below ~25%.",
         f"Cuts of 15–25% paid in profit {pr.iloc[0]:.0%} of the time; deeper than 35% never did."),
        ("Both are right about the holidays.",
         f"Demand rises before Black Friday and Christmas even at regular price (×1.3–1.9 for most groups), "
         f"yet holiday price cuts still beat that baseline: {hol['pays_profit'].mean():.0%} paid in profit. "
         f"The same promotions worked in both regions."),
        ("Order ~{:,.0f} units for the next 13 weeks.".format(round(fc_tot, -2)),
         f"Point forecast {fc_tot:,.0f} (last year {ly:,.0f}); plan stock on the volume view of "
         f"{vol_tot:,.0f} that includes promotion spikes. Backtest MAPE {mape_sel:.0%} vs {mape_naive:.0%} naive. "
         f"Group 5 looks like it is being phased out – confirm before ordering."),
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
        (f"**{n_imp} weeks with sales but no price** → interpolated from neighbouring weeks and flagged. "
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
    s = header(prs, "Shallow cuts in the right weeks pay – deep cuts destroy margin",
               "3 · When does a discount pay?", 7)
    picture(s, FIG / "06_discount_depth.png", MARGIN, Inches(1.45), Inches(5.2), Inches(3.75))
    picture(s, FIG / "08_margin_sensitivity.png", Inches(5.9), Inches(1.45), Inches(5.2), Inches(3.75))
    e1 = el.set_index("Product")
    text(s, MARGIN, Inches(5.35), Inches(12.3), Inches(1.7), [
        (f"**Depth:** the median uplift stays at roughly +115–140% whatever the discount, while the uplift needed "
         f"rises steeply (+25% at 20% off, +67% at 40% off, +150% at 60% off for revenue, far more for profit). "
         f"Above ~35% off no cut paid in profit.", dict(bullet=True)),
        (f"**Margin:** at 50% gross margin all cuts in groups 1 and 3 together cost "
         f"{abs(evr['profit_gain'].sum()) / 1e3:,.0f} k€ of gross profit vs selling at regular price; they "
         f"break even only at ~55–60% margin. Ask Finance for the real margins before agreeing promotion budgets.",
         dict(bullet=True)),
        (f"**Elasticity:** group 1 {e1.loc[1, 'elasticity']:.1f}, group 3 {e1.loc[3, 'elasticity']:.1f} "
         f"(log-log, both regions): price-sensitive, but promotion weeks lift sales more than the "
         f"average elasticity implies – customers respond to the event, not just the price.", dict(bullet=True)),
    ], size=12.5)
    text(s, Inches(11.25), Inches(1.6), Inches(1.6), Inches(3.4), [
        ("Proposal", dict(size=13, bold=True, color=WHITE)),
        ("Cap discounts at ~25%", dict(size=12, color=WHITE, bullet=True)),
        ("Concentrate cuts in Black Friday / pre-Christmas", dict(size=12, color=WHITE, bullet=True)),
        ("Stop deep cuts in group 1", dict(size=12, color=WHITE, bullet=True)),
    ], fill=GREEN, inset=0.12)

    # ----------------------------------------------------------------------- 8 suite
    s = header(prs, "The planning suite: one question per tab, from import to download",
               "4 · Demand planning suite", 8)
    shots = [("app_1_data.png", "① Data check – can I trust the data?"),
             ("app_3b_promo_detail.png", "③ Price cuts – did this promotion pay?"),
             ("app_4_accuracy.png", "④ Forecast accuracy – which method was right?"),
             ("app_5_forecast.png", "⑤ Forecast – what do we order?")]
    sw, sh_ = Inches(4.05), Inches(2.48)
    for k, (f, cap) in enumerate(shots):
        cx = MARGIN + (k % 2) * (sw + Inches(0.15))
        cy = Inches(1.45) + (k // 2) * (sh_ + Inches(0.42))
        pic = picture(s, FIG / f, cx, cy, sw, sh_)
        pic.line.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
        text(s, cx, cy + sh_ + Inches(0.02), sw, Inches(0.3), [cap], size=10.5, color=NAVY, bold=True)
    text(s, Inches(8.9), Inches(1.45), Inches(3.95), Inches(5.6), [
        ("How a planner uses it", dict(size=14, bold=True, color=NAVY)),
        ("**Import**: sample data, one long file, or the two wide files (sales + prices) – matched by week "
         "and series automatically; empty weeks at the end = forecast horizon.", dict(bullet=True)),
        ("**Select** a product group and region in the sidebar; every tab follows.", dict(bullet=True)),
        ("① **Data check**: coverage, filled prices, gaps, unusual weeks, launch / phase-out status.",
         dict(bullet=True)),
        ("② **Sales history**: units vs price with promotions and holidays marked; shares; seasonal index.",
         dict(bullet=True)),
        ("③ **Price cuts**: regular-price estimate, uplift vs break-even per week, region comparison, "
         "margin and threshold adjustable.", dict(bullet=True)),
        ("④ **Forecast accuracy**: 6 methods backtested; MAPE, bias (too high / too low), past forecasts vs actuals.",
         dict(bullet=True)),
        ("⑤ **Forecast**: recommended method, price assumption, 52-week view, 13-week CSV download.",
         dict(bullet=True)),
        ("Runs in the browser from one HTML file (no install); no SKU-specific text – all messages are "
         "generated from the data.", dict(size=11, color=GREY)),
    ], size=11.5, spacing=4)

    # ----------------------------------------------------------------------- 9 accuracy
    s = header(prs, f"Six methods tested on the same history: price-aware models cut the error to {mape_sel:.0%}",
               "5 · Forecast methods & accuracy", 9)
    picture(s, FIG / "09_accuracy.png", MARGIN, Inches(1.4), Inches(5.9), Inches(4.2))
    picture(s, FIG / "10_bias.png", Inches(6.55), Inches(1.4), Inches(3.4), Inches(2.4))
    mean = met.groupby("method")["MAPE"].mean()
    text(s, Inches(6.55), Inches(3.95), Inches(3.4), Inches(3.1), [
        ("Average MAPE, 10 series", dict(size=13, bold=True, color=NAVY)),
        *[(f"{lab}: **{mean[m]:.0%}**", dict(size=11.5, spacing=2)) for m, lab in
          [("naive", "Naive"), ("ses", "Exp. smoothing"), ("trend", "Damped trend"),
           ("seasonal", "Seasonal"), ("price", "Price model (ARIMAX)"), ("combo", "Combination")]],
        (f"Selected per group: **{mape_sel:.0%}**", dict(size=12, color=GREEN, bold=True)),
    ])
    text(s, Inches(10.15), Inches(1.4), Inches(2.7), Inches(5.7), [
        ("How we tested", dict(size=13, bold=True, color=NAVY)),
        ("Rolling origin: forecast 13 weeks ahead from every 4th week (11 origins), only with data known "
         "at the time; same weeks for every method.", dict(size=11)),
        ("Methods", dict(size=13, bold=True, color=NAVY)),
        ("Naive · SES · damped Holt trend (log units) · seasonal year-over-year × growth · "
         "**ARIMAX**: log units on log price + holiday flags, AR(1) · **combination** of seasonal and ARIMAX.",
         dict(size=11)),
        ("Choice", dict(size=13, bold=True, color=NAVY)),
        ("Lowest MAPE averaged over both regions of a group → one method per group. Combination for "
         "groups 1 & 3, ARIMAX for 2 & 4, seasonal for 5.", dict(size=11)),
        ("Bias", dict(size=13, bold=True, color=NAVY)),
        ("All methods forecast below total volume: MAPE rewards hitting the typical week, not the "
         "promotion spikes. The suite shows a bias-corrected **volume view** for ordering.", dict(size=11)),
    ])

    # ----------------------------------------------------------------------- 10 forecast
    s = header(prs, f"13-week forecast: {fc_tot:,.0f} units at regular price – plan stock on ~{round(vol_tot, -3):,.0f}",
               "6 · Forecast for the buying meeting", 10)
    picture(s, FIG / "11_forecast.png", MARGIN, Inches(1.35), Inches(8.4), Inches(3.5))
    t = fc.groupby("Series").agg(fc=("Forecast_units", "sum"), vol=("Volume_forecast_units", "sum"),
                                 price=("Assumed_price_eur", "first"), m=("Method", "first"))
    lyr = hist.set_index("Week")
    ly_s = hist[(hist["Week"] >= fc["Week"].min() - pd.Timedelta(weeks=52)) &
                (hist["Week"] <= fc["Week"].max() - pd.Timedelta(weeks=52))].groupby("Series")["Sales_units"].sum()
    t["ly"] = ly_s
    order = sorted(t.index, key=lambda x: (x.split()[1], x))
    rows = len(order) + 2
    tb = s.shapes.add_table(rows, 5, Inches(9.05), Inches(1.4), Inches(3.8), Inches(0.28) * rows).table
    heads = ["Series", "13 wks", "Last yr", "Volume", "Method"]
    for j, hname in enumerate(heads):
        tb.cell(0, j).text = hname
    short = {"Combination (seasonal x price)": "Combo", "Price model (ARIMAX)": "ARIMAX",
             "Seasonal (year-over-year)": "Seasonal"}
    for i, sname in enumerate(order, start=1):
        r = t.loc[sname]
        for j, v in enumerate([sname, f"{r['fc']:,.0f}", f"{r['ly']:,.0f}", f"{r['vol']:,.0f}",
                               short.get(r["m"], r["m"])]):
            tb.cell(i, j).text = v
    for j, v in enumerate(["Total", f"{t['fc'].sum():,.0f}", f"{t['ly'].sum():,.0f}", f"{t['vol'].sum():,.0f}", ""]):
        tb.cell(rows - 1, j).text = v
    tb.columns[0].width = Inches(0.85); tb.columns[4].width = Inches(0.8)
    for j in (1, 2, 3):
        tb.columns[j].width = Inches(0.72)
    for r_ in range(rows):
        for c_ in range(5):
            cell = tb.cell(r_, c_)
            cell.margin_left = cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.01)
            for par in cell.text_frame.paragraphs:
                par.alignment = PP_ALIGN.RIGHT if c_ in (1, 2, 3) else PP_ALIGN.LEFT
                for run in par.runs:
                    run.font.size = Pt(10); run.font.name = FONT
                    run.font.bold = r_ in (0, rows - 1)
                    run.font.color.rgb = WHITE if r_ == 0 else GREY
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_ == 0 else (LIGHT if r_ % 2 else WHITE)
    text(s, MARGIN, Inches(5.0), Inches(8.4), Inches(2.0), [
        ("Assumptions & how to read it", dict(size=13, bold=True, color=NAVY)),
        ("**Price**: every week at today's regular price (13-week median of non-promotion weeks) – no promotions "
         "are planned yet. Agreed promotions should be added on top using the uplifts in ③.", dict(bullet=True)),
        ("**Point forecast** = typical week (submitted CSV, best MAPE). **Volume view** = point ÷ (1 + backtest "
         "bias): expected total incl. spikes – use it for order quantities and safety stock.", dict(bullet=True)),
        ("Group 1 is ~25% below last year because the same weeks last year had ~5 price-cut weeks; groups 2 & 3 above "
         "last year on their growth trend.", dict(bullet=True)),
    ], size=11.5, spacing=3)
    text(s, Inches(9.05), Inches(5.0), Inches(3.8), Inches(2.0), [
        ("⚠ Group 5: confirm status first", dict(size=13, bold=True, color=WHITE)),
        ("The last 4 weeks run at ~35% of the prior level and the price is back at €19. The forecast "
         "assumes the old low level (~20–55 units/week). If the premium variant continues, demand is "
         "10–15× higher – a supplier question, not a statistics one. Ignore its volume view: the "
         "backtest bias (−90%) comes from the premium phase.", dict(size=11, color=WHITE)),
    ], fill=ORANGE, inset=0.12)

    REPORT.mkdir(exist_ok=True)
    path = REPORT / "HafenHome_demand_planning.pptx"
    prs.save(path)
    print(f"wrote {path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
