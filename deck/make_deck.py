"""
@file    make_deck.py
         Builds the novamac CanDIAPL case-study deck in the style of "Twelve days of galaxy fitting, done in
         one" (same master, fonts and palette; its generic capability and model slides are reused as they are).
         Emphasis on parity and performance for one representative piece: one supernova at 128 px.
         Usage: python3 make_deck.py <template.pptx> <out.pptx>
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""
import copy
import math
import sys

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

TEMPLATE, OUT = sys.argv[1], sys.argv[2]

INK, BODY, MUTED = "1B1E24", "565D69", "9CA3AF"
GOLD, GOLD_D, GOLD_L = "B98A2E", "8C661A", "D8C28F"
DARK, CREAM, LIGHT_BG = "23262D", "F5F1E6", "F5F5F3"
CARD, CARD_LINE, SILVER = "FDFDFB", "E3E4E0", "9CA3AF"
X0, W_FULL = 0.89, 11.56

prs = Presentation(TEMPLATE)
layout = prs.slides[0].slide_layout
KEEP = {1: "capability", 8: "model"}  # template slides reused verbatim (0-based)

# drop every template slide except the kept ones
sld_ids = prs.slides._sldIdLst
kept = {}
for i, sld in enumerate(list(sld_ids)):
    if i in KEEP:
        kept[KEEP[i]] = sld
    else:
        prs.part.drop_rel(sld.get(qn("r:id")))
        sld_ids.remove(sld)


# kept slides get part names clear of the new ones (slideN.xml for N = 1..)
from pptx.opc.packuri import PackURI
for n, sld in enumerate(kept.values()):
    prs.part.related_part(sld.get(qn("r:id"))).partname = PackURI(f"/ppt/slides/slide{900 + n}.xml")


def rgb(h):
    return RGBColor.from_string(h)


def new_slide(dark=False):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(DARK if dark else LIGHT_BG)
    return s


def text(s, x, y, w, h, runs, size=13, color=BODY, bold=False, font="Inter", align=PP_ALIGN.LEFT, line=None,
         spc=None, anchor=MSO_ANCHOR.TOP, bullets=False):
    """runs: a string, or a list of paragraphs, each a string or a list of (text, {overrides})."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for pi, para in enumerate(paras):
        p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
        p.alignment = align
        if line:
            p.line_spacing = Pt(line)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.2))))
            pPr.set("indent", str(-Emu(Inches(0.2))))
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
            p.space_after = Pt(5)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = rgb(o.get("color", color))
            if spc is not None or "spc" in o:
                r._r.get_or_add_rPr().set("spc", str(o.get("spc", spc)))
    return tb


def shadow(shape):
    spPr = shape._element.spPr
    eff = etree.SubElement(spPr, qn("a:effectLst"))
    sh = etree.SubElement(eff, qn("a:outerShdw"), blurRad="101600", dist="25400", dir="5400000", algn="bl",
                          rotWithShape="0")
    c = etree.SubElement(sh, qn("a:srgbClr"), val="14181E")
    etree.SubElement(c, qn("a:alpha"), val="5000")


def card(s, x, y, w, h, fill=CARD, line=CARD_LINE, top=None):
    r = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.adjustments[0] = 0.04 if h > 1.2 else 0.08
    r.fill.solid()
    r.fill.fore_color.rgb = rgb(fill)
    r.line.color.rgb = rgb(line)
    r.line.width = Pt(1)
    shadow(r)
    if top:
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.06), Inches(y), Inches(w - 0.12), Inches(0.05))
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(top)
        b.line.fill.background()
    return r


def bar(s, x, y, w, h, color):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(max(w, 0.02)), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = rgb(color)
    r.line.fill.background()
    return r


def header(s, kicker, title, dark=False):
    text(s, X0, 0.89, 11.9, 0.26, kicker.upper(), size=10.5, bold=True, color=GOLD if dark else GOLD_D, spc=100)
    text(s, X0, 1.18, 11.9, 0.6, title, size=28, bold=True, color=CREAM if dark else INK, spc=-50)


def footnote(s, y, t):
    text(s, X0, y, W_FULL, 0.4, t, size=10, color=BODY)


def card_block(s, x, y, w, h, head, body, mono=False, top=None, head_size=14):
    card(s, x, y, w, h, top=top)
    if mono:
        text(s, x + 0.24, y + 0.22, w - 0.4, 0.3, head, size=15, bold=True, color=GOLD_D, font="JetBrains Mono")
    else:
        text(s, x + 0.24, y + 0.22, w - 0.4, 0.3, head, size=head_size, bold=True, color=INK)
    text(s, x + 0.24, y + 0.6, w - 0.44, h - 0.7, body, size=11.5, color=BODY, line=15.5)


def hbars(s, x, y, rows, label_w=2.6, bar_w=6.8, row_h=0.42, value_w=1.4, scale=None, log=False, size=12):
    """rows: (label, value, display, color)."""
    vmax = max(v for _, v, _, _ in rows)
    vmin = min(v for _, v, _, _ in rows)
    for i, (lab, v, disp, col) in enumerate(rows):
        yy = y + i * row_h
        text(s, x, yy + 0.02, label_w, row_h, lab, size=size, color=INK)
        if log:
            lo = math.log10(min(vmin, 1) * 0.5)
            frac = (math.log10(v) - lo) / (math.log10(vmax) - lo)
        else:
            frac = v / (scale or vmax)
        bw = bar_w * frac
        bar(s, x + label_w, yy + 0.04, bw, row_h * 0.62, col)
        text(s, x + label_w + bw + 0.12, yy + 0.04, value_w, row_h, disp, size=size - 1, color=BODY,
             font="JetBrains Mono")


# ---------------------------------------------------------------------------------------------------------------
# 1. Title
s = new_slide(dark=True)
text(s, X0, 2.1, 11.9, 0.26, "CANDIAPL CASE STUDY · NOVAMAC ON DCP · DECEMBER 2026", size=10.5, bold=True, color=GOLD,
     spc=100)
text(s, X0, 2.55, 11.9, 1.5, ["An hour of supernova sampling,", "done in two minutes"], size=44, bold=True,
     color=CREAM, spc=-50, line=50)
text(s, X0, 4.3, 11.2, 0.8,
     "A JAX supernova sampler with a diffusion prior, moved to JavaScript and WebGPU by machine translation, "
     "checked against JAX kernel by kernel, and run on DCP workers: the same answer, 3× faster than JAX on the "
     "same GPU.", size=16, color=GOLD_L, line=22)
text(s, X0, 5.35, 11.9, 0.26, "Parity · Performance · Memory · On DCP", size=11, color=GOLD_L)

# 2. Capability (template)
order = [s._element]

# 3. Summary
s = new_slide()
text(s, X0, 0.89, 11.9, 0.26, "SUMMARY", size=10.5, bold=True, color=GOLD_D, spc=100)
cols = [
    ("Parity", "Same answer",
     [[("Final log densities equal Python's to ", {}), ("print precision", {"bold": True}),
       (", on every seed tried and on DCP", {})]]),
    ("Performance", "3× faster",
     ["One supernova at 128 px on a T4: 6.1 min with JAX (CUDA), under 2 min with jax-js (WebGPU) on DCP"]),
    ("Memory", "7× less GPU",
     ["GPU memory per run 8.9 GB → 1.3 GB, toward laptops with 8 GB of shared memory"]),
    ("On DCP", "4 in 4 minutes",
     ["Four supernovae on two GPU workers, one per slice, 4 min 19 s for the job"]),
]
for i, (h, m, b) in enumerate(cols):
    x = X0 + i * 2.95
    text(s, x, 1.25, 2.8, 0.45, h, size=26, bold=True, color=INK, spc=-50)
    card(s, x, 1.85, 2.72, 2.05)
    text(s, x + 0.24, 2.07, 2.3, 0.3, m, size=15, bold=True, color=GOLD_D, font="JetBrains Mono")
    text(s, x + 0.24, 2.45, 2.28, 1.4, b, size=11.5, color=BODY, line=15.5)
# mini visuals
y = 4.1
card(s, X0, y, 2.72, 1.3)  # parity: two pairs of bars, python silver vs js gold
for j, (py, js) in enumerate([(296251.3, 296251.0), (252638.0, 252638.1)]):
    bar(s, X0 + 0.25, y + 0.25 + j * 0.5, 2.1 * py / 296251.3, 0.17, SILVER)
    bar(s, X0 + 0.25, y + 0.45 + j * 0.5, 2.1 * js / 296251.3, 0.17, GOLD)
text(s, X0, y + 1.38, 2.72, 0.5, "Final log density per chain: silver JAX, gold jax-js on DCP", size=9.5,
     color=BODY)
x = X0 + 2.95
card(s, x, y, 2.72, 1.3)
for j, (v, c) in enumerate([(366, SILVER), (117, GOLD)]):
    bar(s, x + 0.25, y + 0.3 + j * 0.45, 2.1 * v / 366, 0.28, c)
text(s, x, y + 1.38, 2.72, 0.5, "Seconds per supernova on a T4: silver JAX 366, gold jax-js 117", size=9.5,
     color=BODY)
x = X0 + 5.9
card(s, x, y, 2.72, 1.3)
bar(s, x + 0.35, y + 0.2, 0.75, 0.95, SILVER)
bar(s, x + 1.55, y + 0.2 + 0.95 * (1 - 1.27 / 8.9), 0.75, 0.95 * 1.27 / 8.9, GOLD)
text(s, x + 0.35, y + 0.25, 0.75, 0.3, "8.9", size=12, bold=True, color="FFFFFF", font="JetBrains Mono",
     align=PP_ALIGN.CENTER)
text(s, x + 1.55, y + 0.78, 0.75, 0.3, "1.3", size=12, bold=True, color=GOLD_D, font="JetBrains Mono",
     align=PP_ALIGN.CENTER)
text(s, x, y + 1.38, 2.72, 0.5, "GPU GB per run: silver before, gold jax-js@0.1.37", size=9.5, color=BODY)
x = X0 + 8.85
card(s, x, y, 2.72, 1.3)
for j, (st, d) in enumerate([(0, 117.6), (0, 118.2), (117.6, 62.5), (118.2, 64)]):
    row = j % 2
    bar(s, x + 0.25 + 2.1 * st / 260, y + 0.3 + row * 0.45, 2.1 * d / 260 - 0.03, 0.28, GOLD if j < 2 else GOLD_L)
text(s, x, y + 1.38, 2.72, 0.5, "Two workers, four slices over time (later slices reuse compiled kernels)", size=9.5,
     color=BODY)
order.append(s._element)

# 3b. Onboarding timeline
s = new_slide()
header(s, "Onboarding", "From first prompt to a DCP job in 11 hours")
# time axis 01:00 to 12:30 EST, 7 December 2026
T0, T1, AX, AW = 1.0, 12.5, X0 + 0.1, W_FULL - 0.2


def tx(h):
    return AX + AW * (h - T0) / (T1 - T0)


phases = [(1.07, 1.70, "Plan", GOLD_L), (1.70, 3.40, "Translate, port, replay", GOLD),
          (3.40, 6.55, "pause", "E3E4E0"), (6.55, 7.80, "Production size", GOLD),
          (7.80, 9.90, "Parity", GOLD), (9.90, 11.25, "Perf and memory", GOLD), (11.25, 12.43, "DCP job", GOLD)]
for a, b, lab, col in phases:
    bar(s, tx(a), 2.05, tx(b) - tx(a) - 0.03, 0.42, col)
    text(s, tx(a) + 0.06, 2.12, tx(b) - tx(a) - 0.1, 0.3, lab, size=9.5, bold=True,
         color=MUTED if lab == "pause" else ("FFFFFF" if col == GOLD else INK))
for h in range(1, 13):
    text(s, tx(h) - 0.3, 2.66, 0.6, 0.25, f"{h:02d}:00", size=8.5, color=MUTED, font="JetBrains Mono",
         align=PP_ALIGN.CENTER)
miles = [(1.07, "01:04", "First prompt: \"one looks like it uses jax\""),
         (2.0, "02:00", "Diffusion model and gradient match JAX on WebGPU"),
         (3.2, "03:12", "Whole sampler on jax-js matches Python (16 px)"),
         (9.33, "09:20", "128 px end to end on a T4 matches Python"),
         (9.88, "09:53", "Six seeds match Python, chain by chain"),
         (11.23, "11:14", "jax-js 0.1.37: GPU memory 8.9 → 1.3 GB"),
         (12.43, "12:26", "DCP job: 4 supernovae, JAX's answer")]
for i, (h, t, lab) in enumerate(miles):
    y = 3.0 + i * 0.37
    m = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(tx(h) - 0.06), Inches(2.49), Inches(0.12), Inches(0.12))
    m.fill.solid()
    m.fill.fore_color.rgb = rgb(GOLD_D)
    m.line.fill.background()
    text(s, X0, y, 1.0, 0.3, t, size=11, bold=True, color=GOLD_D, font="JetBrains Mono")
    text(s, X0 + 1.0, y, 5.5, 0.3, lab, size=11.5, color=INK)
card(s, X0 + 7.1, 3.0, 4.46, 2.55)
text(s, X0 + 7.34, 3.2, 4.0, 0.4, "11 h 22 min", size=24, bold=True, color=GOLD_D, font="JetBrains Mono")
text(s, X0 + 7.34, 3.75, 4.0, 1.8, [
    "wall clock, 7 December 2026, including a 2 h 40 min pause and one laptop crash: about 8 h 40 min of work",
    "One person directing Claude Code; 31 commits by the first job; no kernel written by hand",
], size=11.5, color=BODY, line=15.5, bullets=True)
footnote(s, 5.85, "Times EST, from the session transcript and the repository's commits. Before the clock started: the "
                  "CanDIAPL use-case inventory (22 November) and the submission (27 November).")
order.append(s._element)

# 4. Parity overview
s = new_slide()
header(s, "Parity", "The same answer as JAX, checked kernel by kernel")
text(s, X0, 1.94, 5.8, 0.46, "Same answer", size=22, bold=True, color=GOLD_D, font="JetBrains Mono")
text(s, X0 + 0.06, 2.5, 5.6, 2.2, [
    "One supernova at 128 px, end to end: final log densities 296251.0 / 252638.1 on DCP, 296251.3 / 252638.0 "
    "in JAX (one part in a million)",
    "Six more supernovae at 32 px: every chain's final log density equal to 0.1, final positions within "
    "1.2e-5 of each chain's spread",
    "The ported sampler loop replays Python's run call for call: 64 of 64 kernel calls, same order, same inputs",
], size=12.5, color=BODY, line=17, bullets=True)
text(s, X0 + 5.92, 1.94, 5.8, 0.33, "How it is checked (the 3KIDNAS method)", size=15, bold=True, color=INK)
text(s, X0 + 5.98, 2.4, 5.6, 2.3, [
    "Python's exact inputs are forced into every kernel call, so maths errors are measured without "
    "trajectories drifting apart",
    "Errors in float32 units (ULPs) against JAX and against a float64 truth, to say which side is wrong",
    "Each equation of a kernel run alone with XLA's own inputs, to find the operation at fault",
], size=12.5, color=BODY, line=17, bullets=True)
rows = [("Seed", "JAX", "jax-js", "max |Δ position| / spread")]
seeds = [(1, "227330.8  218518.4", "227330.8  218518.4", "5.1e-6  3.1e-6"),
         (2, "232494.3  228615.3", "232494.3  228615.4", "3.0e-6  1.2e-5"),
         (3, "228584.9  229210.5", "228584.9  229210.6", "6.2e-6  7.1e-6"),
         (4, "210022.9  218942.6", "210022.9  218942.6", "2.1e-6  2.7e-6"),
         (5, "226777.0  220703.3", "226777.0  220703.3", "4.3e-6  3.9e-6"),
         (6, "213368.2  213884.1", "213368.2  213884.2", "4.4e-6  2.9e-6")]
tbl = s.shapes.add_table(7, 4, Inches(X0), Inches(4.65), Inches(W_FULL), Inches(1.95)).table
widths = [1.2, 3.4, 3.4, 3.56]
for c, wd in enumerate(widths):
    tbl.columns[c].width = Inches(wd)
for r, row in enumerate([rows[0]] + [(str(a), b, c, d) for a, b, c, d in seeds]):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(CARD if r else "ECEAE3")
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        tf = cell.text_frame
        tf.paragraphs[0].text = v
        f = tf.paragraphs[0].runs[0].font
        f.size = Pt(10.5)
        f.name = "Inter" if (r == 0 or c == 0) else "JetBrains Mono"
        f.bold = r == 0
        f.color.rgb = rgb(INK if r == 0 else (GOLD_D if c == 2 else BODY))
footnote(s, 6.68, "32 px, T4 WebGPU, data seed and sampler seed = s; final log density per chain (two chains). "
                  "jax-js ran about 37 s per seed, JAX on the CPU 190 s.")
order.append(s._element)

# 5. Parity: the maths
s = new_slide()
header(s, "Parity · the maths", "Maths that matches XLA, not just JavaScript's")
text(s, X0, 1.94, 5.6, 0.33, "Transcendentals: error at the 99th percentile", size=15, bold=True, color=INK)
text(s, X0, 2.3, 5.6, 0.3, "ULPs against float64 truth, 1 million inputs per op, WebAssembly", size=10.5,
     color=BODY)
ops = [("log", 4590, 1), ("sin, cos", 700, 1), ("pow", 409, 0), ("erf_inv", 48, 3), ("exp", 47, 1),
       ("atan2", 22, 1), ("logistic", 9, 1)]
yy = 2.7
for i, (op, before, after) in enumerate(ops):
    y = yy + i * 0.46
    text(s, X0, y + 0.03, 1.1, 0.3, op, size=11.5, color=INK, font="JetBrains Mono")
    lo, hi = math.log10(0.5), math.log10(5000)
    wb = 3.6 * (math.log10(before) - lo) / (hi - lo)
    wa = 3.6 * (math.log10(after) - lo) / (hi - lo) if after else 0.03
    bar(s, X0 + 1.15, y + 0.02, wb, 0.17, SILVER)
    bar(s, X0 + 1.15, y + 0.21, wa, 0.17, GOLD)
    text(s, X0 + 1.15 + wb + 0.1, y - 0.01, 1.2, 0.25, f"{before:,}", size=10, color=BODY, font="JetBrains Mono")
    text(s, X0 + 1.15 + wa + 0.1, y + 0.18, 1.2, 0.25, f"{after}", size=10, color=GOLD_D, font="JetBrains Mono")
text(s, X0, 6.0, 5.6, 0.5, "Silver: jax-js built-ins. Gold: our replacements (Cephes algorithms, as XLA uses), "
                          "built from plain jax-js ops so they run on wasm and WebGPU alike. Log scale.",
     size=10, color=BODY, line=13)
x2 = X0 + 6.1
text(s, x2, 1.94, 5.5, 0.33, "Log likelihood, the whole kernel", size=15, bold=True, color=INK)
text(s, x2, 2.3, 5.5, 0.3, "Error against XLA, 99th percentile, in float32 epsilons of the output", size=10.5,
     color=BODY)
steps = [("jax-js as is", 41, SILVER), ("+ accurate exp, log", 33, GOLD_L), ("+ exact pow", 9.9, GOLD_L),
         ("+ XLA's sum order", 7.5, GOLD_L), ("+ XLA's FMAs, conv", 7.0, GOLD)]
for i, (lab, v, c) in enumerate(steps):
    y = 2.7 + i * 0.42
    text(s, x2, y + 0.03, 2.0, 0.3, lab, size=11.5, color=INK)
    bar(s, x2 + 2.05, y + 0.04, 2.9 * v / 41, 0.3, c)
    text(s, x2 + 2.05 + 2.9 * v / 41 + 0.1, y + 0.05, 0.8, 0.3, f"{v:g}", size=10.5, color=BODY,
         font="JetBrains Mono")
card(s, x2, 4.82, 5.5, 2.0)
text(s, x2 + 0.24, 4.99, 5.1, 0.3, "Found by reading the outputs, not the docs", size=13, bold=True, color=INK)
text(s, x2 + 0.24, 5.35, 5.1, 1.4, [
    "XLA sums a long last axis in 8 strided lanes then a halving tree; copying that makes the sums bit-exact",
    "XLA fuses multiply-adds and flushes subnormals; emulating both on wasm makes pow, conv and complex products exact",
    "Apple's GPU compiler re-associates float maths, so exact steps use integer arithmetic",
], size=10.5, color=BODY, line=14, bullets=True)
order.append(s._element)

# 5b. Parity: what's left (2026-12-08)
s = new_slide()
header(s, "Parity · what's left", "Same decisions as JAX; the last digits, and why they differ")
text(s, X0, 1.94, 5.6, 0.33, "Fixed since first publication", size=15, bold=True, color=INK)
text(s, X0 + 0.06, 2.36, 5.5, 2.6, [
    "Run to run: WebGPU float scatter-add used atomics, so its sum order followed thread scheduling. Now in "
    "XLA's sequential order, every run identical, and faster (jax-js 0.1.40; upstream PR #274)",
    "x86 CPU: XLA's FFT (DUCC), its 16-lane sum, exp and multiply-add rules read from the machine code and "
    "reproduced: bit-exact on wasm",
    "GPU FFT: twiddles from a float64 table, error 204 to 12 ε at 128 px; with convolution and reduction "
    "kernels, 17% faster and 0.6 GB less memory (jax-js 0.1.43, by community contributor jbemmel)",
], size=11.5, color=BODY, line=15, bullets=True)
card(s, X0, 4.55, 5.6, 1.75)
text(s, X0 + 0.24, 4.69, 5.1, 0.3, "Accept decisions matching JAX, 12 chains", size=13, bold=True, color=INK)
dec = [("WebGPU", "12/12", "12/12"), ("CPU fallback (wasm)", "5/12", "11/12")]
text(s, X0 + 2.75, 5.03, 1.2, 0.25, "today", size=10, color=BODY)
text(s, X0 + 3.85, 5.03, 1.6, 0.25, "energy fix", size=10, color=GOLD_D)
for i, (a, b, c) in enumerate(dec):
    y = 5.33 + i * 0.4
    text(s, X0 + 0.24, y, 2.5, 0.3, a, size=12, color=INK)
    text(s, X0 + 2.75, y, 1.0, 0.3, b, size=13, bold=True, color=BODY, font="JetBrains Mono")
    text(s, X0 + 3.85, y, 1.0, 0.3, c, size=13, bold=True, color=GOLD_D, font="JetBrains Mono")
x2 = X0 + 6.1
text(s, x2, 1.94, 5.5, 0.33, "Still different on the GPU, and why", size=15, bold=True, color=INK)
left = [("GPU compilers relax maths", "Metal and Vulkan fuse a*b+c and reorder sums (about 70% plain). Exact "
                                      "steps use integer barriers; a strict mode belongs in Dawn"),
        ("exp, log, pow, sqrt, divide", "the GPU vendor's built-ins, within 0.3 to 0.9 ε of XLA's"),
        ("FFT order", "twiddles now accurate (3 to 12 ε); the butterfly order still differs from XLA's DUCC"),
        ("The reference moves too", "XLA's own FFT bits change with core count: one T4 type is the reference")]
for i, (h, b) in enumerate(left):
    y = 2.36 + i * 1.08
    card(s, x2, y, 5.5, 0.96)
    text(s, x2 + 0.22, y + 0.1, 5.1, 0.3, h, size=12, bold=True, color=INK)
    text(s, x2 + 0.22, y + 0.4, 5.1, 0.55, b, size=10.5, color=BODY, line=13)
footnote(s, 6.85, "128 px, jax-js 0.1.43: final log densities 4448980.0 / 4372652.0 on WebGPU vs 4448979.0 / 4372652.0 in "
                  "JAX (float32 spacing there is 0.5). Energy fix proposed to novamac (issue #2). ε: float32 epsilon.")
order.append(s._element)

# 6. Performance
s = new_slide()
header(s, "Performance", "3× faster than JAX on the same GPU")
rows = [("JAX on 8 CPU cores", 54.3, "54.3 min", SILVER),
        ("JAX on the T4 GPU (CUDA)", 6.1, "6.1 min", SILVER),
        ("jax-js on DCP, fresh worker", 117.1 / 60, "2.0 min", GOLD),
        ("jax-js on DCP, warm worker", 62.3 / 60, "1.0 min", GOLD)]
hbars(s, X0, 1.95, rows, label_w=2.7, bar_w=7.4, row_h=0.47)
text(s, X0, 4.0, 5.8, 0.33, "Faster per supernova", size=15, bold=True, color=INK)
text(s, X0 + 0.06, 4.4, 5.6, 2.0, [
    "One supernova at 128 px, end to end, compiling included, on one AWS g4dn T4 machine",
    "JAX's kernels run unchanged: they are traced, translated and fused into WebGPU shaders by jax-js",
    "A worker that already ran a supernova reuses its compiled kernels: half the time",
], size=12.5, color=BODY, line=17, bullets=True)
text(s, X0 + 5.92, 4.0, 5.8, 0.33, "Faster per job: everything at once", size=15, bold=True, color=INK)
text(s, X0 + 5.98, 4.4, 5.6, 2.0, [
    "Each supernova is an independent slice, so a job's length is one supernova, not the catalogue",
    "Four supernovae on two workers took 4 min 19 s",
    "LSST-scale catalogues (~100,000 supernovae) spread over whatever GPUs and laptops are idle",
], size=12.5, color=BODY, line=17, bullets=True)
footnote(s, 6.6, "Fast sampler profile, production-size diffusion prior (assumed configuration). JAX 0.12.1, "
                 "jax-js@0.1.37, dcp-worker 8.0.1, 7 December 2026.")
order.append(s._element)

# 7. Performance: how
s = new_slide()
header(s, "Performance · how", "Library fixes, each checked to change no result")
items = [("Compile", "120 s → 80 s",
          "jax-js rewrote the whole fused expression tree once per equation; skipping no-op rewrites cut the "
          "128 px loop by a third"),
         ("Kernel cache", "14% faster",
          "concurrent requests each compiled the same kernel (11,280 compiles for 744 kernels); the wasm module "
          "was instantiated on every call (48,885 times)"),
         ("FFT and scatter", "5 to 9%",
          "twiddle factors and coordinates recomputed per element; now tables and an odometer"),
         ("Wasm run", "1.8× faster",
          "sharing constant arrays between compiled functions also halved a 32 px wasm run (29 → 16 min)")]
for i, (h, m, b) in enumerate(items):
    x = X0 + (i % 2) * 5.85
    y = 1.95 + (i // 2) * 1.95
    card(s, x, y, 5.7, 1.75)
    text(s, x + 0.24, y + 0.2, 2.8, 0.3, h, size=14, bold=True, color=INK)
    text(s, x + 3.0, y + 0.2, 2.5, 0.3, m, size=15, bold=True, color=GOLD_D, font="JetBrains Mono",
         align=PP_ALIGN.RIGHT)
    text(s, x + 0.24, y + 0.62, 5.2, 1.1, b, size=11.5, color=BODY, line=15.5)
footnote(s, 6.0, "Every change is kept only if the outputs stay bit-identical on the real kernels (wasm) and the "
                 "final state matches. Published to DCP as jax-js 0.1.35 to 0.1.37.")
order.append(s._element)

# 8. Memory
s = new_slide()
header(s, "Memory", "From 8.9 GB to 1.3 GB of GPU memory")
rows = [("jax-js@0.1.36", 8.884, "8.9 GB", SILVER), ("jax-js@0.1.37", 1.266, "1.3 GB", GOLD)]
hbars(s, X0, 1.95, rows, label_w=2.2, bar_w=7.9, row_h=0.5)
text(s, X0, 3.2, 5.8, 0.33, "What was holding it", size=15, bold=True, color=INK)
text(s, X0 + 0.06, 3.6, 5.6, 2.5, [
    "Arrays of zeros built inside compiled code became a full GPU buffer per compiled function, kept for the "
    "whole run: 2,118 buffers holding 40 distinct values",
    "Now one shared read-only buffer per distinct constant; same speed, results byte-identical",
    "Earlier: buffer pools and dropping each fused expression after its last use (host 845 → 548 MB at 16 px)",
], size=12.5, color=BODY, line=17, bullets=True)
text(s, X0 + 5.92, 3.2, 5.8, 0.33, "Why it matters", size=15, bold=True, color=INK)
text(s, X0 + 5.98, 3.6, 5.6, 2.5, [
    "Laptops share memory between CPU and GPU; 8.9 GB ruled out every 8 GB machine",
    "At 1.3 GB on the GPU, one supernova fits beside the browser on an ordinary school laptop "
    "(host-side memory still being trimmed)",
    "The same fix helps every jax-js job on DCP, including AI fine-tuning",
], size=12.5, color=BODY, line=17, bullets=True)
footnote(s, 6.4, "One supernova at 128 px on a T4: live GPU buffers at the end of the run, measured by the jax-js "
                 "memory counters.")
order.append(s._element)

# 9. On DCP
s = new_slide()
header(s, "On DCP", "Four supernovae on two GPU workers in four minutes")
hdr = ("Supernova", "Worker", "Load", "Sample", "Final log density (two chains)")
data = [("0 (with JAX reference)", "fresh", "6.7 s", "110.4 s", "296251.0  252638.1   JAX: 296251.3  252638.0"),
        ("1", "fresh", "6.7 s", "111.0 s", "19290.3  208947.3"),
        ("2", "warm", "6.5 s", "55.5 s", "144380.9  239007.0"),
        ("3", "warm", "6.6 s", "55.8 s", "161734.3  240869.7")]
tbl = s.shapes.add_table(5, 5, Inches(X0), Inches(1.95), Inches(W_FULL), Inches(1.6)).table
for c, wd in enumerate([2.4, 1.1, 1.0, 1.2, 5.86]):
    tbl.columns[c].width = Inches(wd)
for r, row in enumerate([hdr] + data):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(CARD if r else "ECEAE3")
        tf = cell.text_frame
        tf.paragraphs[0].text = v
        f = tf.paragraphs[0].runs[0].font
        f.size = Pt(11)
        f.name = "Inter" if (r == 0 or c < 2) else "JetBrains Mono"
        f.bold = r == 0
        f.color.rgb = rgb(INK if r == 0 else BODY)
steps = [("Client", "Records the setup to the step-size search (about 2 min of Python per supernova) and packs "
                    "each supernova's state: 0.4 MB"),
         ("Data server", "Serves the shared pack (60 MB of kernels and weights) and the states inside the "
                         "network; the scheduler never sees the data"),
         ("Worker", "Runs the rest in its sandbox: step-size search, warm-up, annealing, sampling; returns the "
                    "posterior samples (2 MB)")]
for i, (h, b) in enumerate(steps):
    card_block(s, X0 + i * 3.9, 3.85, 3.75, 1.75, h, b)
footnote(s, 5.85, "Job QYRT8FMknZTv1WZUHQP7fW, 7 December 2026: our own compute group, two AWS g4dn T4 workers "
                  "(dcp-worker 8.0.1, one sandbox each), first slice to last result 4 min 19 s.")
order.append(s._element)

# 10. How it was moved
s = new_slide()
header(s, "Method", "From JAX to JavaScript by machine, checked at every step")
flow = [("Trace", "Every compiled JAX function the real run calls, with real inputs: 13 kernels, 81 primitives"),
        ("Normalise", "Lower JAX's wrappers to 75 plain primitives, then dump each kernel as JSON plus weights"),
        ("Interpret", "One jax-js rule per primitive; jax-js compiles the result to WebGPU or wasm"),
        ("Port the loop", "330 lines of sampler orchestration to JS, verified by replaying Python's run"),
        ("Pack", "Deduplicate weights (17× repeats) and derive each supernova's constants from its state")]
for i, (h, b) in enumerate(flow):
    x = X0 + i * 2.33
    card(s, x, 1.95, 2.2, 2.3, top=GOLD if i in (0, 2) else None)
    text(s, x + 0.2, 2.15, 1.9, 0.3, f"{i + 1}", size=15, bold=True, color=GOLD_D, font="JetBrains Mono")
    text(s, x + 0.2, 2.5, 1.9, 0.3, h, size=14, bold=True, color=INK)
    text(s, x + 0.2, 2.88, 1.85, 1.35, b, size=11, color=BODY, line=14.5)
text(s, X0, 4.55, 5.8, 0.33, "Built with Claude, mostly tools", size=15, bold=True, color=INK)
text(s, X0 + 0.06, 4.95, 5.6, 1.6, [
    "Tracers, translators, a replay harness, bisectors and a parity ledger, reusable for the next JAX workload",
    "No kernel written by hand; the hand-written part is the sampler loop, and replay proves it",
], size=12.5, color=BODY, line=17, bullets=True)
text(s, X0 + 5.92, 4.55, 5.8, 0.33, "Bugs found on the way", size=15, bold=True, color=INK)
text(s, X0 + 5.98, 4.95, 5.6, 1.6, [
    "Four in jax-js (wrong scatter offset, dropped pad mask, two WGSL codegen errors), one in our own patches",
    "All fixed or worked around; fixes published to DCP as jax-js 0.1.35 to 0.1.37",
], size=12.5, color=BODY, line=17, bullets=True)
order.append(s._element)

# 11. What's next
s = new_slide()
header(s, "What's next", "From one supernova to a survey")
nxt = [("Production settings", "Confirm the prior and sampler configuration with the novamac author; the run here "
                               "used the fast profile"),
       ("Posterior statistics", "Compare posteriors over many supernovae and seeds, not only final states"),
       ("Laptops and school GPUs", "Trim host memory so one supernova fits an 8 GB machine; test on Windows "
                                   "and Mac workers"),
       ("Last parity items", "GPU maths matching XLA's (FFT, divide, exp) behind switches, and the "
                             "energy fix in novamac itself (issue #2)"),
       ("Scale", "~100,000 LSST supernovae: one slice each, spread over idle GPUs"),
       ("Reuse", "The same tools for other JAX science codes in the CanDIAPL inventory")]
for i, (h, b) in enumerate(nxt):
    card_block(s, X0 + (i % 3) * 3.9, 1.95 + (i // 3) * 1.85, 3.75, 1.65, h, b)
order.append(s._element)

# 12. Model (template), then backup
s = new_slide()
header(s, "Backup · parity ledger", "Where JAX and jax-js still differ, and by how much")
ledger = [("Every other equation", "bit-exact with XLA", "wasm, x86 and Apple: pow, exp, FFT, division, sums, FMAs"),
          ("Conv (x86 only)", "0.9 ε", "XLA uses Eigen's GEMM; its order varies by position"),
          ("FFT on WebGPU", "3 to 12 ε", "was 21 to 204: float64 twiddle table (jbemmel, jax-js 0.1.43)"),
          ("Divide, sqrt on WebGPU", "0.6-0.9 ε", "the GPU divides by a reciprocal; vendor sqrt"),
          ("exp, pow on WebGPU", "0.3-0.4 ε", "vendor built-ins; XLA's formulas run on wasm"),
          ("GPU fusion", "~70% plain", "Metal and Vulkan fuse a*b+c; integer barriers where exact"),
          ("Run to run", "fixed", "deterministic scatter-add, jax-js 0.1.40 (was: atomics)"),
          ("One wasm chain at 32 px", "one near-tie", "per-term drift after the energy fix (11/12 match)")]
for i, (a, b, c) in enumerate(ledger):
    y = 1.95 + i * 0.52
    card(s, X0, y, W_FULL, 0.45)
    text(s, X0 + 0.24, y + 0.11, 3.8, 0.3, a, size=12, bold=True, color=INK)
    text(s, X0 + 4.1, y + 0.11, 2.4, 0.3, b, size=12, bold=True, color=GOLD_D, font="JetBrains Mono")
    text(s, X0 + 6.6, y + 0.11, 4.8, 0.3, c, size=11.5, color=BODY)
footnote(s, 6.2, "ε: float32 epsilon of the output's scale, per equation with XLA's inputs (log-likelihood kernel). "
                 "Full ledger: notes/PARITY.md; one-page status: notes/PARITY-STATUS.md.")
backup = s._element

# reorder: title, capability, summary ..., what's next, model, backup
final = [order[0], kept["capability"]] + order[1:] + [kept["model"], backup]
id_of = {}
for sld in list(sld_ids):
    rid = sld.get(qn("r:id"))
    id_of[prs.part.related_part(rid)._element] = sld
for sld in list(sld_ids):
    sld_ids.remove(sld)
for el in final:
    if el in id_of:
        sld_ids.append(id_of[el])
    else:  # kept template slides are sldId elements already
        sld_ids.append(el)
prs.save(OUT)
print("wrote", OUT, len(sld_ids), "slides")
