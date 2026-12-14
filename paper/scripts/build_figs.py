#!/usr/bin/env python3
"""Data-driven pure-vector SVG generator for context-folding.typ (Figs. 1-5).

All coordinates are Typst points at 100% text width (468 pt = 6.50 in), so every
font size below is the size rendered on the page (>= 8.0 pt, zero rasterization).

Shared design system
  canvas     opaque #FFFFFF
  ink        #182230  titles, primary labels, axis baselines
  slate      #5B6778  secondary annotation
  hairline   #E2E8F0 / #CBD5E1  grids and dividers
  reference  #94A3B8 / #64748B  baselines and comparators (they recede)
  cobalt     #0B5FA5  Context Folding (default CF-Count-Realloc) in every figure
  teal       #0F766E  witness arms and positive deltas
  amber      #C26D1A  CF-Phase and optional steps only
  vermilion  #B83B2A  warnings and rejections only

Type is Liberation Sans (Arial metrics). The advance-width table below gives exact
label extents, and Svg.text() refuses any glyph outside that table or any label
that leaves the canvas. Typst sets a whole <text> run in a fallback face when one
glyph is missing, so subscripts are dropped full-size letters and the reject
cross is a drawn path.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" if (ROOT / "data").exists() else ROOT.parent / "data"
FIGS_DIR = ROOT / "figs"

INK = "#182230"
SLATE = "#5B6778"
HAIR = "#E2E8F0"
HAIR2 = "#CBD5E1"
REF = "#94A3B8"
REF_DK = "#64748B"
REF_LT = "#B4BFCD"
COBALT = "#0B5FA5"
COBALT_LT = "#9DBFDB"
COBALT_WASH = "#EDF4FA"
TEAL = "#0F766E"
TEAL_LT = "#87BAB6"
TEAL_WASH = "#EAF4F2"
AMBER = "#C26D1A"
AMBER_TX = "#A35A12"
AMBER_LT = "#E3BE97"
VERM = "#B83B2A"
VERM_WASH = "#FAECE9"
WHITE = "#FFFFFF"

FONT_SANS = '"Liberation Sans", Arial, Arimo, Helvetica, "Nimbus Sans", sans-serif'

# Liberation Sans advance widths (units per 2048 em), regular and bold.
_WCH = (
    " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`"
    "abcdefghijklmnopqrstuvwxyz{|}~–—×→←·−≥≤βαΔ↑↓≈±’‘“”…°µ"
)
_WR = (
    569,569,727,1139,1139,1821,1366,391,682,682,797,1196,569,682,569,569,1139,1139,1139,
    1139,1139,1139,1139,1139,1139,1139,569,569,1196,1196,1196,1139,2079,1366,1366,1479,
    1479,1366,1251,1593,1479,569,1024,1366,1139,1706,1479,1593,1366,1593,1479,1366,1251,
    1479,1366,1933,1366,1366,1251,569,569,569,961,1139,682,1139,1139,1024,1139,1139,569,
    1139,1139,455,455,1024,455,1706,1139,1139,1139,1139,682,1024,569,1139,1024,1479,1024,
    1024,1024,684,532,684,1196,1139,2048,1196,2048,2048,569,1196,1124,1124,1178,1184,1368,
    1024,1024,1124,1124,455,455,682,682,2048,819,1180,
)
_WB = (
    569,682,971,1139,1139,1821,1479,487,682,682,797,1196,569,682,569,569,1139,1139,1139,
    1139,1139,1139,1139,1139,1139,1139,682,682,1196,1196,1196,1251,1997,1479,1479,1479,
    1479,1366,1251,1593,1479,569,1139,1479,1251,1706,1479,1593,1366,1593,1479,1366,1251,
    1479,1366,1933,1366,1366,1251,682,569,682,1196,1139,682,1139,1251,1139,1251,1139,682,
    1251,1251,569,569,1139,569,1821,1251,1251,1251,1251,797,1139,682,1251,1139,1593,1139,
    1139,1024,797,573,797,1196,1139,2048,1196,2048,2048,569,1196,1124,1124,1250,1259,1472,
    1024,1024,1124,1124,569,569,1024,1024,2048,819,1180,
)
assert len(_WCH) == len(_WR) == len(_WB)
_ADV = {False: dict(zip(_WCH, _WR)), True: dict(zip(_WCH, _WB))}


def tw(s: str, size: float = 8.0, bold: bool = False) -> float:
    """Exact advance width of `s` in Liberation Sans (KeyError = unsupported glyph)."""
    adv = _ADV[bold]
    return sum(adv[ch] for ch in s) * size / 2048.0


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


class Svg:
    """Tiny SVG writer: every label is measured, validated, and kept on the canvas."""

    def __init__(self, w: float, h: float, title: str) -> None:
        self.w, self.h = w, h
        self.o = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1f}pt" height="{h:.1f}pt" '
            f'viewBox="0 0 {w:.1f} {h:.1f}">',
            f"  <title>{esc(title)}</title>",
            "  <style>",
            f"    text {{ font-family: {FONT_SANS}; fill: {INK}; }}",
            "    .t8 { font-size: 8px; }",
            "    .t9 { font-size: 9px; }",
            "    .t10 { font-size: 10px; }",
            "    .b { font-weight: 700; }",
            f"    .slate {{ fill: {SLATE}; }}",
            f"    .cobalt {{ fill: {COBALT}; }}",
            f"    .teal {{ fill: {TEAL}; }}",
            f"    .amber {{ fill: {AMBER_TX}; }}",
            f"    .verm {{ fill: {VERM}; }}",
            f"    .white {{ fill: {WHITE}; }}",
            "  </style>",
            f'  <rect x="0" y="0" width="{w:.1f}" height="{h:.1f}" fill="#FFFFFF"/>',
        ]

    def raw(self, s: str) -> None:
        self.o.append("  " + s)

    @staticmethod
    def _paint(stroke, sw, dash, cap=None, join=None) -> str:
        if not stroke:
            return ""
        a = f' stroke="{stroke}" stroke-width="{sw:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if cap:
            a += f' stroke-linecap="{cap}"'
        if join:
            a += f' stroke-linejoin="{join}"'
        return a

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=0.6, rx=0.0, dash=None) -> None:
        r = f' rx="{rx:g}"' if rx else ""
        self.raw(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"{r} '
            f'fill="{fill}"{self._paint(stroke, sw, dash)}/>'
        )

    def line(self, x1, y1, x2, y2, stroke=INK, sw=0.6, dash=None, cap=None) -> None:
        self.raw(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"'
            f"{self._paint(stroke, sw, dash, cap)}/>"
        )

    def circle(self, cx, cy, r, fill=WHITE, stroke=None, sw=0.6) -> None:
        self.raw(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:g}" fill="{fill}"'
            f"{self._paint(stroke, sw, None)}/>"
        )

    def path(self, d, fill="none", stroke=None, sw=0.6, dash=None, cap=None, join=None) -> None:
        self.raw(f'<path d="{d}" fill="{fill}"{self._paint(stroke, sw, dash, cap, join)}/>')

    def text(self, x, y, spans, size=8, anchor="start", cls="") -> float:
        """Write one label. `spans` is a string or [(text, classes), ...]; returns its width."""
        if isinstance(spans, str):
            spans = [(spans, "")]
        base_bold = "b" in cls.split()
        width = sum(tw(t, size, base_bold or "b" in c.split()) for t, c in spans)
        left = x - {"start": 0.0, "middle": width / 2.0, "end": width}[anchor]
        label = "".join(t for t, _ in spans)
        assert left >= -0.6 and left + width <= self.w + 0.6, f"label off canvas: {label!r}"
        assert size >= 8, f"label below 8 pt: {label!r}"
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        klass = f"t{size:g} {cls}".strip()
        if len(spans) == 1 and not spans[0][1]:
            body = esc(spans[0][0])
        else:
            body = "".join(
                f'<tspan class="{c}">{esc(t)}</tspan>' if c else f"<tspan>{esc(t)}</tspan>"
                for t, c in spans
            )
        self.raw(f'<text x="{x:.2f}" y="{y:.2f}" class="{klass}"{a} xml:space="preserve">{body}</text>')
        return width

    def arrow(self, pts, color=INK, sw=0.8, head=4.2, dash=None) -> None:
        """Polyline with a solid triangular head on its last point."""
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        ang = math.atan2(yb - ya, xb - xa)
        ux, uy = math.cos(ang), math.sin(ang)
        bx, by = xb - head * ux, yb - head * uy
        body = pts[:-1] + [(bx + 0.3 * ux, by + 0.3 * uy)]
        d = " ".join(f"{'M' if i == 0 else 'L'} {px:.2f} {py:.2f}" for i, (px, py) in enumerate(body))
        self.path(d, stroke=color, sw=sw, dash=dash, join="round")
        hw = head * 0.40
        self.path(
            f"M {xb:.2f} {yb:.2f} L {bx - hw * uy:.2f} {by + hw * ux:.2f} "
            f"L {bx + hw * uy:.2f} {by - hw * ux:.2f} Z",
            fill=color,
        )

    def cross(self, cx, cy, r=2.4, color=VERM, sw=1.2) -> None:
        self.line(cx - r, cy - r, cx + r, cy + r, stroke=color, sw=sw, cap="round")
        self.line(cx - r, cy + r, cx + r, cy - r, stroke=color, sw=sw, cap="round")

    def hatch(self, x, y, w, h, color=WHITE, gap=2.8, sw=0.8) -> None:
        """45-degree hatch clipped to a rectangle (no <pattern> dependency)."""
        c = -h + gap / 2.0
        while c < w:
            t0, t1 = max(0.0, -c), min(h, w - c)
            if t1 - t0 > 0.4:
                self.line(x + c + t0, y + h - t0, x + c + t1, y + h - t1, stroke=color, sw=sw)
            c += gap

    def vrule(self, x, y1, y2) -> None:
        self.line(x, y1, x, y2, stroke=HAIR, sw=0.7)

    def render(self) -> str:
        return "\n".join(self.o) + "\n</svg>\n"


def build_fig1_architecture() -> str:
    W, H = 468.0, 222.0
    s = Svg(W, H, "Context Folding Lifecycle, Equal-Cap Byte Ledger, and Transactional Replay")

    # ---------- (a) two-zone lifecycle: document time | query time ----------
    s.text(0, 9, "(a) Query-Blind Prefill → Query-Time Replay", size=9, cls="b")

    PAD, CH = 7.0, 14.0
    ya, yb = 29.0, 53.0  # chip rows
    styles = {
        "neutral": (WHITE, REF_DK, None),
        "doc": (COBALT_WASH, COBALT, None),
        "query": (TEAL_WASH, TEAL, None),
        "opt": (WHITE, AMBER, "2.4,1.6"),
    }

    def chip(x, y, w, label, kind):
        fill, stroke, dash = styles[kind]
        s.rect(x, y, w, CH, fill=fill, stroke=stroke, sw=0.7, rx=2.0, dash=dash)
        s.text(x + w / 2.0, y + 9.9, label, anchor="middle")
        return (x, y, w)

    def cw(*labels):
        return max(tw(t) for t in labels) + 2 * PAD

    # Document-time zone (left): one straight run, optional snapshot hangs below.
    gl = 13.0
    x_reset, w_reset = 0.5, cw("Reset")
    x_comp, w_comp = x_reset + w_reset + gl, cw("Compress (BF16/Q4)")
    x_frz, w_frz = x_comp + w_comp + gl, cw("Freeze β")
    left_end = x_frz + w_frz
    w_snap = cw("Opt. Snap 21.6 MiB")
    x_snap = left_end - w_snap

    xbnd = left_end + 17.0  # "query arrives" boundary
    xr0 = xbnd + 17.0
    c1, c2, c3 = cw("Observe Q", "Restore Snap"), cw("CSR Route", "Answer"), cw("Re-encode", "Reserve/Commit")
    gr = (W - 0.5 - xr0 - c1 - c2 - c3) / 2.0
    xc1, xc2, xc3 = xr0, xr0 + c1 + gr, xr0 + c1 + gr + c2 + gr

    chip(x_reset, ya, w_reset, "Reset", "neutral")
    chip(x_comp, ya, w_comp, "Compress (BF16/Q4)", "doc")
    chip(x_frz, ya, w_frz, "Freeze β", "doc")
    chip(x_snap, yb, w_snap, "Opt. Snap 21.6 MiB", "opt")
    chip(xc1, ya, c1, "Observe Q", "query")
    chip(xc2, ya, c2, "CSR Route", "query")
    chip(xc3, ya, c3, "Re-encode", "query")
    chip(xc3, yb, c3, "Reserve/Commit", "query")
    chip(xc2, yb, c2, "Answer", "query")
    chip(xc1, yb, c1, "Restore Snap", "opt")

    ma, mb = ya + CH / 2.0, yb + CH / 2.0
    g = 1.8
    # Main path (solid): prefill, cross the boundary, replay, answer.
    s.arrow([(x_reset + w_reset + g, ma), (x_comp - g, ma)])
    s.arrow([(x_comp + w_comp + g, ma), (x_frz - g, ma)])
    s.arrow([(left_end + g, ma), (xc1 - g, ma)])
    s.arrow([(xc1 + c1 + g, ma), (xc2 - g, ma)])
    s.arrow([(xc2 + c2 + g, ma), (xc3 - g, ma)])
    s.arrow([(xc3 + c3 / 2.0, ya + CH + g), (xc3 + c3 / 2.0, yb - g)])
    s.arrow([(xc3 - g, mb), (xc2 + c2 + g, mb)])
    # Optional prefix reuse (dashed amber): snapshot, restore, next question.
    dash = "2.6,1.8"
    s.arrow([(x_frz + w_frz / 2.0, ya + CH + g), (x_frz + w_frz / 2.0, yb - g)], color=AMBER, dash=dash)
    s.arrow([(left_end + g, mb), (xc1 - g, mb)], color=AMBER, dash=dash)
    s.arrow([(xc2 - g, mb), (xc1 + c1 + g, mb)], color=AMBER, dash=dash)
    s.arrow([(xc1 + c1 / 2.0, yb - g), (xc1 + c1 / 2.0, ya + CH + g)], color=AMBER, dash=dash)

    # Boundary: broken where the two crossing arrows pass.
    for y1, y2 in [(26.5, ma - 4.0), (ma + 4.0, mb - 4.0), (mb + 4.0, yb + CH + 3.0)]:
        s.line(xbnd, y1, xbnd, y2, stroke=INK, sw=0.9, dash="2.2,1.8")
    s.text(xbnd, 21.0, [("Query arrives", "b"), (" · No doc-time Q", "slate")], anchor="middle")

    note = "Optional multi-query reuse · 18–26 ms bit-exact restore"
    nx = xr0 + (W - xr0) / 2.0 - (tw(note) + 18.0) / 2.0
    s.line(nx, 77.4, nx + 13.0, 77.4, stroke=AMBER, sw=0.8, dash=dash)
    s.text(nx + 18.0, 80.2, note, cls="amber")

    s.line(0, 90.0, W, 90.0, stroke=HAIR, sw=0.7)

    # ---------- (b) equal-cap byte ledger ----------
    s.text(0, 103, "(b) Equal-Cap 15% Byte Ledger", size=9, cls="b")
    s.text(0, 113.5, "Qwen2.5-3B 4K · cap 21.59 MiB · all active buffers", cls="slate")

    bw = 226.0
    cap_mib = 22634496.0 / (1024.0 * 1024.0)
    sc = bw / cap_mib
    phase_std = 12.734
    rows = [
        ("CF-Count-Realloc", " · 24 B meta · 425 L0", [6.187, 0.415, 13.632, 1.350], "1,547 std slots", 128.0),
        ("CF-Witness+Val", " · 417 L0 (−8) + 231 L0 residuals", [6.187, 0.415, 13.632, 1.350], "1,547 std slots", 158.0),
        ("CF-Phase", " · 44 B meta · 416 L0", [6.187, 0.406, 12.734, 2.258], "1,445 std slots", 188.0),
    ]
    BH = 11.0
    seg_x = {}
    for name, detail, (sinks, l0, std, meta), inbar, y in rows:
        s.text(0, y, [(name, "b"), (detail, "slate")])
        by = y + 5.5
        x = 0.0
        s.rect(x, by, sinks * sc, BH, fill=HAIR2)
        x += sinks * sc
        s.rect(x, by, l0 * sc, BH, fill=REF)
        x += l0 * sc
        x_std = x
        s.rect(x, by, min(std, phase_std) * sc, BH, fill=COBALT)
        x += min(std, phase_std) * sc
        if std > phase_std:  # bytes reinvested from phase metadata into extra slots
            s.rect(x, by, (std - phase_std) * sc, BH, fill=TEAL)
            x += (std - phase_std) * sc
        s.rect(x, by, meta * sc, BH, fill=AMBER_LT)
        s.text(x_std + 6.0, by + 8.4, inbar, cls="b white")
        seg_x[name] = (sinks * sc, x_std, x, by)
    s.text(bw - 6.0, 128.0, "+7.1% std slots", anchor="end", cls="b teal")
    s.text(bw - 6.0, 188.0, "Meta+Log", anchor="end", cls="amber")
    s.line(bw, 131.0, bw, 207.0, stroke=INK, sw=0.8, dash="2.2,1.8")

    w_sinks, x_std, x_meta, _ = seg_x["CF-Phase"]
    s.text(w_sinks / 2.0, 216.5, "Sinks+W", anchor="middle", cls="slate")
    s.text((w_sinks + x_std) / 2.0, 216.5, "L0", anchor="middle", cls="slate")
    s.text((x_std + x_meta) / 2.0, 216.5, "L1–35 Q4", anchor="middle", cls="slate")
    s.text(bw, 216.5, "15% cap", anchor="end", cls="slate")

    s.vrule(238.0, 96.0, 218.0)

    # ---------- (c) transactional replay: validate, then edit ----------
    cx0, cwid = 250.0, 218.0
    s.text(cx0, 103, "(c) Transactional Replay (Eq. 4)", size=9, cls="b")
    s.text(cx0, 113.5, "All-split stress case · planned before any edit", cls="slate")

    px = cwid / 512.0
    xcap = cx0 + 416.0 * px
    s.text(cx0, 128.0, [("Unchecked demand: ", "slate"), ("2 × 256 = 512 > 416 slots", "")])
    s.rect(cx0, 133.5, 416.0 * px, BH, fill=HAIR)
    s.rect(xcap, 133.5, 96.0 * px, BH, fill=VERM_WASH)
    s.text(cx0 + 208.0 * px, 141.9, "416 slots", anchor="middle")
    s.text(xcap + 48.0 * px, 141.9, "−96", anchor="middle", cls="b verm")

    s.text(cx0, 158.0, [("Pre-validated: ", "slate"), ("208 of 256 splits accepted", "")])
    s.rect(cx0, 163.5, 208.0 * px, BH, fill=COBALT)
    s.rect(cx0 + 208.0 * px, 163.5, 208.0 * px, BH, fill=TEAL)
    s.text(cx0 + 104.0 * px, 171.9, "208 Src", anchor="middle", cls="b white")
    s.text(cx0 + 312.0 * px, 171.9, "208 Vic", anchor="middle", cls="b white")
    s.rect(xcap + 3.5, 164.0, 96.0 * px - 4.0, BH - 1.0, fill=WHITE, stroke=REF, sw=0.7, dash="2.2,1.6")
    s.text(xcap + 3.5 + (96.0 * px - 4.0) / 2.0, 171.9, "48 rej.", anchor="middle", cls="slate")
    s.line(xcap, 131.0, xcap, 177.0, stroke=INK, sw=0.8, dash="2.2,1.8")

    s.text(cx0, 204.0, [("Donor surplus ", "slate"), ("N − M + K ≥ K", "b")])
    s.text(cx0, 216.5, [("876,918 swaps · ", "b"), ("0 aborts", "b teal")])

    return s.render()


def build_fig2_confirmatory_forest(phase_c: dict) -> str:
    W, H = 468.0, 188.0
    hyps = phase_c.get("hypotheses", [])
    secs = phase_c.get("secondary_contrasts", [])
    s = Svg(W, H, "Confirmatory H1-H6 Forest Plot and Unadjusted Secondary Contrasts")

    x_id, x_cell = 5.0, 22.0
    cells = {
        "H1": "Qwen 16K", "H2": "Qwen 4K", "H3": "SmolLM2 4K",
        "H4": "Qwen 16K", "H5": "Qwen 16K", "H6": "Qwen 16K R6",
    }
    contrasts = {
        "H1": "CF-CR+R vs. H2O-Q4+R",
        "H2": "CF-CR+R vs. H2O-Q4+R",
        "H3": "CF-CR+R vs. H2O-Q4+R",
        "H4": "CF-Phase vs. CF-CR",
        "H5": "CF-CR (NR) vs. H2O-Q4 (NR)",
        "H6": "CF-CR+R vs. KeyDiff (NR)",
    }
    x_con = x_cell + max(tw(c, bold=True) for c in cells.values()) + 8.0
    label_end = x_con + max(tw(c, bold=True) for c in contrasts.values())

    # Right-hand numeric rail: every column right-aligned on tabular figures.
    xp = W - 12.0
    xc = xp - tw("<0.0001", bold=True) - 9.0
    xb = xc - tw("+23.66]", bold=True) - 3.0
    xa = xb - tw("[+12.10,", bold=True) - 6.0
    num_left = xa - tw("+17.86", bold=True)

    x_pl, x_pr = label_end + 12.0, num_left - 12.0
    vmin, vmax = -10.0, 26.0

    def xmap(v: float) -> float:
        return x_pl + (v - vmin) / (vmax - vmin) * (x_pr - x_pl)

    def sgn(v: float) -> str:
        return f"{v:+.2f}".replace("-", "−")

    # Header
    s.text(x_id, 10, [("Confirmatory Family H1–H6", "b"), ("  Holm α = 0.05", "slate")], size=9)
    s.text((x_pl + x_pr) / 2.0, 10, "Paired Δ (pp)", anchor="middle", cls="b")
    s.text(xa, 10, "Δ", anchor="end", cls="b")
    s.text(xc, 10, "95% CI", anchor="end", cls="b")
    s.text(xp, 10, "Holm p", anchor="end", cls="b")
    s.line(0, 15.5, W, 15.5, stroke=INK, sw=0.7)

    row_h, y_first = 14.9, 26.5
    yc = [y_first + i * row_h for i in range(len(hyps))]
    y_div = yc[-1] + row_h / 2.0 + 5.0
    sec_h = 13.3
    ys = [y_div + 22.0 + i * sec_h for i in range(len(secs))]
    y_axis = ys[-1] + sec_h / 2.0 + 2.0

    # Pale cobalt wash only behind the Holm-confirmed rows.
    sig_rows = [y for y, r in zip(yc, hyps) if float(r["p_holm"]) < 0.05]
    if sig_rows:
        s.rect(0, sig_rows[0] - row_h / 2.0, W, sig_rows[-1] - sig_rows[0] + row_h, fill=COBALT_WASH)

    # Gridlines at -10, 0, +10, +20 pp, interrupted by the secondary subheader.
    spans_y = [(15.5, y_div), (ys[0] - sec_h / 2.0 + 1.5, y_axis)]
    for tv in (-10, 0, 10, 20):
        for y1, y2 in spans_y:
            if tv == 0:
                s.line(xmap(tv), y1, xmap(tv), y2, stroke=REF_DK, sw=0.8)
            else:
                s.line(xmap(tv), y1, xmap(tv), y2, stroke=HAIR2, sw=0.6)

    for y, r in zip(yc, hyps):
        hid = r["id"]
        ph = float(r["p_holm"])
        sig = ph < 0.05
        d, lo, hi = (float(r[k]) for k in ("diff_pp_raw", "ci_low_pp_raw", "ci_high_pp_raw"))
        b = "b" if sig else ""
        ty = y + 2.8
        s.text(x_id, ty, hid, cls="b")
        s.text(x_cell, ty, cells[hid], cls=(b + " slate").strip())
        s.text(x_con, ty, contrasts[hid], cls=b)
        if sig:
            s.line(xmap(lo), y, xmap(hi), y, stroke=COBALT, sw=2.0, cap="round")
            s.circle(xmap(d), y, 3.4, fill=COBALT, stroke=WHITE, sw=0.9)
        else:
            col = AMBER if hid == "H4" else REF_DK
            s.line(xmap(lo), y, xmap(hi), y, stroke=col, sw=1.2, cap="round")
            s.circle(xmap(d), y, 2.7, fill=WHITE, stroke=col, sw=1.3)
        s.text(xa, ty, sgn(d), anchor="end", cls=b)
        s.text(xb, ty, f"[{sgn(lo)},", anchor="end", cls=b)
        s.text(xc, ty, f"{sgn(hi)}]", anchor="end", cls=b)
        s.text(xp, ty, "<0.0001" if ph < 0.0001 else f"{ph:.4f}", anchor="end", cls=b)
        if hid == "H4":
            s.cross(xp + 7.0, y, r=2.3)

    s.line(0, y_div, W, y_div, stroke=HAIR2, sw=0.7)
    s.text(
        x_id, y_div + 10.6,
        [("Secondary contrasts", "b slate"), (" · descriptive, unadjusted 95% CIs (outside H1–H6)", "slate")],
    )
    for y, r in zip(ys, secs):
        d, lo, hi = (float(r[k]) for k in ("diff_pp_raw", "ci_low_pp_raw", "ci_high_pp_raw"))
        ty = y + 2.8
        s.text(x_cell, ty, r["cell"].split(" (")[0], cls="slate")
        s.text(x_con, ty, r["label"].replace("CF-Count-Realloc", "CF-CR"), cls="slate")
        s.line(xmap(lo), y, xmap(hi), y, stroke=REF, sw=1.1, dash="2.4,1.6")
        s.rect(xmap(d) - 2.5, y - 2.5, 5.0, 5.0, fill=WHITE, stroke=REF, sw=1.2)
        s.text(xa, ty, sgn(d), anchor="end", cls="slate")
        s.text(xb, ty, f"[{sgn(lo)},", anchor="end", cls="slate")
        s.text(xc, ty, f"{sgn(hi)}]", anchor="end", cls="slate")
        s.text(xp, ty, "unadj.", anchor="end", cls="slate")

    s.line(x_pl, y_axis, x_pr, y_axis, stroke=INK, sw=0.7)
    for tv in (-10, 0, 10, 20):
        s.line(xmap(tv), y_axis, xmap(tv), y_axis + 2.5, stroke=INK, sw=0.7)
        lab = "0" if tv == 0 else f"{tv:+d}".replace("-", "−")
        s.text(xmap(tv), y_axis + 11.4, lab, anchor="middle", cls="slate")
    s.text(num_left, y_axis + 11.4, "→ favors first-listed arm", cls="slate")
    s.cross(x_id + 2.6, y_axis + 8.6, r=2.3)
    s.text(x_id + 9.0, y_axis + 11.4, "H4 fails Holm and the latency gate", cls="slate")

    return s.render()


def build_fig3_mechanism_cascade(ev: dict) -> str:
    W, H = 468.0, 200.0
    ct = ev["audit_a_common_trace"]["readouts"]
    traj = ev["audit_a_trajectory"]["arms"]
    s = Svg(W, H, "Audit A Common-Trace Readout Paradox and 10-Layer Means After Layer 0 Changes")

    # ---------- (a) common-trace paradox: three metrics, each scaled to Plain log n ----------
    s.text(0, 9, "(a) Common-Trace Paradox", size=9, cls="b")
    s.text(0, 20, "Frozen trace · 4 docs · 10 layers (lower is better)", cls="slate")

    arms = [
        ("Plain log n", ct["plain_logn"], REF_LT, ""),
        ("Calib. Count", ct["indep_countonly"], COBALT, "b"),
        ("4-Band Phase", ct["cf_4band"], AMBER_LT, ""),
    ]
    blocks = [
        ("Mean |log-mass err| (nats)", "abs_mass_mean", "{:.2f}"),
        ("Attention TV", "tv_mean", "{:.3f}"),
        ("Relative output L2", "out_rel_l2_mean", "{:.3f}"),
    ]
    x_lab, x_bar, plain_len = 52.0, 56.0, 62.0
    x_ref = x_bar + plain_len
    x_val = x_ref + 7.0
    for k, (title, key, fmt) in enumerate(blocks):
        y0 = 37.0 + 51.0 * k
        s.text(0, y0, title, cls="b")
        plain = float(ct["plain_logn"][key])
        for i, (name, d, col, bold) in enumerate(arms):
            v = float(d[key])
            y = y0 + 5.0 + 11.0 * i
            ln = v / plain * plain_len
            s.text(x_lab, y + 6.9, name, anchor="end", cls=bold or "slate")
            s.rect(x_bar, y, ln, 8.0, fill=col)
            spans = [(fmt.format(v), bold)]
            if key == "abs_mass_mean" and name == "Calib. Count":
                spans.append(("  ↑ +0.05", "b verm"))
            s.text(x_val, y + 6.9, spans)
    # Reference: every Plain log n bar ends on this line.
    s.line(x_ref, 40.0, x_ref, 177.0, stroke=REF_DK, sw=0.6, dash="1.6,1.8")

    # Share of Phase's output-L2 gain that Count captures, from the unrounded per-document readouts.
    l2 = {}
    for k in ("plain_logn", "indep_countonly", "cf_4band"):
        per_doc = [float(v) for v in ct[k]["per_doc_out_l2"]]
        l2[k] = sum(per_doc) / len(per_doc)
        # The bars above plot the rounded summary; it must be the mean of these documents.
        assert f"{l2[k]:.4f}" == f"{float(ct[k]['out_rel_l2_mean']):.4f}", (k, l2[k])
    pct = (l2["plain_logn"] - l2["indep_countonly"]) / (l2["plain_logn"] - l2["cf_4band"]) * 100.0
    assert f"{pct:.1f}" == "88.8", pct  # the manuscript states 88.8%; stale inputs fail here
    # Integrated callout, directly under the output-L2 block it summarizes.
    s.text(0, 192.0, f"Count captures {pct:.1f}% of Phase’s L2 gain", cls="b cobalt")

    s.vrule(191.0, 2.0, 196.0)

    # ---------- (b) 10-layer means after Layer 0 changes ----------
    bx = 200.0
    s.text(bx, 9, "(b) 10-Layer Means After L0 Changes (4 docs)", size=9, cls="b")
    s.text(bx, 20, "Left: relative L2 norms (lower is better) · Right: signed sq. cross-term", cls="slate")

    arm_order = [
        ("CF-Count-Realloc", COBALT, "Count-Realloc"),
        ("CF-Witness", TEAL, "Witness (0 B)"),
        ("CF-Witness+Val", TEAL_LT, "Witness+Val (18 B/head)"),
    ]
    px0, pw, y0 = 218.0, 168.0, 120.0
    k_l = 90.0 / 0.27

    def yl(v: float) -> float:
        return y0 - v * k_l

    for gv in (0.0, 0.1, 0.2):
        s.text(px0 - 4.0, yl(gv) + 2.8, f"{gv:.1f}", anchor="end", cls="slate")
    metrics = [("out_rel_l2", [("Out L2", "b")]), ("E_V", None), ("E_M", None)]
    sub = {"E_V": ("Value E", "V"), "E_M": ("Mass E", "M")}
    grp_w, bar_w, bar_g = pw / 3.0, 13.0, 3.0
    for m_idx, (m_key, _) in enumerate(metrics):
        gx = px0 + m_idx * grp_w + grp_w / 2.0
        for a_idx, (a_name, a_col, _) in enumerate(arm_order):
            v = float(traj[a_name]["all_10_layers"][m_key])
            x = gx + (a_idx - 1.5) * bar_w + (a_idx - 1) * bar_g
            s.rect(x, yl(v), bar_w, y0 - yl(v), fill=a_col)
            for gv in (0.1, 0.2):  # white gridlines erase through the bars only
                if v > gv:
                    s.line(x, yl(gv), x + bar_w, yl(gv), stroke=WHITE, sw=0.7)
            top = v
            if m_key == "out_rel_l2":
                for doc_i, doc in enumerate(traj[a_name]["per_doc"]):
                    dv = float(doc["out_rel_l2_10layers"])
                    top = max(top, dv + 1.6 / k_l)
                    s.circle(x + 2.0 + 3.0 * doc_i, yl(dv), 1.5, fill=WHITE, stroke=INK, sw=0.6)
            s.text(x + bar_w / 2.0, yl(top) - 4.0, f"{v:.2f}"[1:], anchor="middle")
        if m_key == "out_rel_l2":
            s.text(gx, y0 + 11.0, "Out L2", anchor="middle", cls="b")
        else:
            _sub_label(s, gx, y0 + 11.0, *sub[m_key])
    s.line(px0, y0, px0 + pw, y0, stroke=INK, sw=0.7)

    # Signed squared cross-term on its own zero baseline, behind a divider.
    s.vrule(398.0, 30.0, 134.0)
    rx0, rbw, rbg, yz = 414.0, 14.0, 4.0, 38.0
    k_r = 82.0 / 0.215
    for a_idx, (a_name, a_col, _) in enumerate(arm_order):
        v = float(traj[a_name]["all_10_layers"]["E_X"])
        x = rx0 + a_idx * (rbw + rbg)
        s.rect(x, yz, rbw, -v * k_r, fill=a_col)
        s.line(x, yz + 0.1 * k_r, x + rbw, yz + 0.1 * k_r, stroke=WHITE, sw=0.7) if v < -0.1 else None
        s.text(x + rbw / 2.0, yz - v * k_r + 9.0, f"{v:.2f}".replace("-0", "−"), anchor="middle")
    s.line(rx0 - 5.0, yz, rx0 + 3 * rbw + 2 * rbg + 5.0, yz, stroke=INK, sw=0.7)
    s.text(rx0 - 8.0, yz + 2.8, "0", anchor="end", cls="slate")
    _sub_label(s, rx0 + (3 * rbw + 2 * rbg) / 2.0, y0 + 11.0, "Cross E", "X")

    # Legend and Layer 0 cascade in one aligned table.
    base = traj["CF-Count-Realloc"]
    cols = [
        ("L0 recip. del.", 316.0, lambda a: a["l0_production_hook_audit"]["reciprocal_pairs_both_deleted"], False),
        ("L0 L2", 358.0, lambda a: a["layer_0"]["out_rel_l2"], True),
        ("9 other layers", 413.0, lambda a: a["other_9_layers"]["out_rel_l2"], True),
        ("All 10 layers", 468.0, lambda a: a["all_10_layers"]["out_rel_l2"], True),
    ]
    yh = 147.5
    for head, xr, _, _ in cols:
        s.text(xr, yh, head, anchor="end", cls="slate")
    s.line(bx, yh + 4.8, W, yh + 4.8, stroke=HAIR2, sw=0.6)
    for r_idx, (a_name, a_col, short) in enumerate(arm_order):
        y = yh + 15.5 + 12.0 * r_idx
        hero = a_name == "CF-Witness"
        s.rect(bx, y - 6.6, 7.0, 7.0, fill=a_col)
        s.text(bx + 11.0, y, short, cls="b" if hero else "")
        for _, xr, get, is_l2 in cols:
            v = get(traj[a_name])
            if not is_l2:
                txt = f"{int(v):,}"
            elif a_name == "CF-Count-Realloc":
                txt = f"{float(v):.3f}"
            else:
                txt = f"{(float(v) / float(get(base)) - 1.0) * 100.0:+.2f}%".replace("-", "−")
            cls = "slate" if a_name == "CF-Count-Realloc" else ("b teal" if hero else "teal")
            s.text(xr, y, txt, anchor="end", cls=cls)

    return s.render()


def _sub_label(s: Svg, cx: float, y: float, stem: str, sub: str) -> None:
    """Bold axis label with a dropped full-size subscript letter, centred on cx."""
    w_stem, w_sub = tw(stem, bold=True), tw(sub)
    x = cx - (w_stem + w_sub) / 2.0
    s.text(x, y, stem, cls="b")
    s.text(x + w_stem, y + 2.0, sub)


def build_fig4_memory_reuse(ev: dict) -> str:
    W, H = 468.0, 176.0
    ad = ev["audit_d_prefix_reuse"]
    ft = ad["four_tier_4k_mib"]
    s = Svg(W, H, "Non-Additive Four-Tier Memory Accounting and Matched-Workload Prefix Reuse")

    # ---------- (a) four tiers on two clearly separated scales ----------
    s.text(0, 9, "(a) Four-Tier Memory (Non-Additive, 4K)", size=9, cls="b")
    s.text(0, 20, "Qwen2.5-3B · RTX 3060 · two separate scales", cls="slate")

    x_lab, x_bar, bar_max = 87.0, 91.0, 86.0
    s.text(0, 34.5, "Retained & Scratch Tiers (MiB)", cls="b")
    full_kv = float(ft["tier4_full_kv_4k_retained"])
    retained = float(ft["tier1_retained_realloc"])
    tiers = [
        ("Ref: Full KV (4K BF16)", full_kv, HAIR2, "144.4 MiB", "slate"),
        ("T1: Retained KV+Log", retained, COBALT, "21.6 MiB", "b"),
        ("T1: Router+Static", float(ft["tier1_router_static"]) + float(ft["tier1_process_static_method"]), REF, "0.97 MiB", ""),
        ("T2: Active+Snapshot", float(ft["tier2_snapshot_plus_active"]), REF, "43.2 MiB", ""),
        ("T3: Compaction Scratch", float(ft["tier3_distance_scratch"]), REF, "29.2 MiB", ""),
    ]
    for i, (lbl, v, col, txt, cls) in enumerate(tiers):
        y = 40.0 + 12.2 * i
        ln = v / 150.0 * bar_max
        assert txt == (f"{v:.2f} MiB" if v < 1.0 else f"{v:.1f} MiB"), (lbl, v)
        s.text(x_lab, y + 6.9, lbl, anchor="end", cls="b" if i == 1 else ("slate" if i == 0 else ""))
        s.rect(x_bar, y, ln, 8.0, fill=col)
        wv = s.text(x_bar + ln + 4.0, y + 6.9, txt, cls=cls)
        if i == 1:
            assert f"{full_kv / retained:.1f}" == "6.7"
            s.text(x_bar + ln + 4.0 + wv + 7.0, y + 6.9, "6.7× smaller", cls="b cobalt")

    s.line(0, 104.5, 222.0, 104.5, stroke=HAIR2, sw=0.7)
    s.text(0, 116.5, "Tier 4: Batch-1 Peak VRAM (GiB, ~96% weights)", cls="b")
    wts = float(ft["weights_allocated"])
    axis_mib = 6.5 * 1024.0
    vram = [
        ("CF-Count-Realloc", float(ft["tier4_prefill_peak_vram_realloc"]), COBALT, "6,179 MiB"),
        ("Full KV (ref)", float(ft["tier4_full_kv_peak_vram"]), REF_DK, "6,199 MiB"),
        ("CF-Phase", float(ft["tier4_prefill_peak_vram_phase"]), AMBER, "6,246 MiB"),
    ]
    for i, (lbl, v, col, txt) in enumerate(vram):
        y = 122.0 + 11.4 * i
        assert f"{v:,.0f} MiB" == txt
        w_wt, w_ov = wts / axis_mib * bar_max, (v - wts) / axis_mib * bar_max
        s.text(x_lab, y + 6.9, lbl, anchor="end", cls="slate" if i == 1 else "")
        s.rect(x_bar, y, w_wt, 8.0, fill=HAIR2)
        s.rect(x_bar + w_wt, y, w_ov, 8.0, fill=col)
        s.text(x_bar + w_wt + w_ov + 4.0, y + 6.9, txt, cls="slate" if i == 1 else "")
    ya = 122.0 + 11.4 * 3 + 0.5
    s.line(x_bar, ya, x_bar + bar_max, ya, stroke=INK, sw=0.6)
    for gv in (0, 2, 4, 6):
        gx = x_bar + gv / 6.5 * bar_max
        s.line(gx, ya, gx, ya + 2.5, stroke=INK, sw=0.6)
        s.text(gx, ya + 11.0, f"{gv}", anchor="middle", cls="slate")
    s.text(x_bar + bar_max + 6.0, ya + 11.0, "GiB", cls="slate")

    s.vrule(233.0, 2.0, 172.0)

    # ---------- (b) matched prefix reuse ----------
    bx = 244.0
    s.text(bx, 9, "(b) Matched Prefix Reuse (RTX 3060)", size=9, cls="b")
    s.text(bx, 20, "Amortized TTFT over K questions · dashed: fresh prefill", cls="slate")

    px0, px1, py0, py1 = 262.0, 388.0, 31.0, 133.0
    ks = [1, 2, 4, 8]
    kx = {1: px0 + 30.0, 2: px0 + 60.0, 4: px0 + 90.0, 8: px0 + 120.0}

    def yt(v: float) -> float:
        return py1 - v / 15.0 * (py1 - py0)

    for gv in (5, 10, 15):
        s.line(px0, yt(gv), px1, yt(gv), stroke=HAIR, sw=0.6)
    for gv in (0, 5, 10, 15):
        s.text(px0 - 4.0, yt(gv) + 2.8, f"{gv} s" if gv == 15 else f"{gv}", anchor="end", cls="slate")
    s.line(px0, py1, px1, py1, stroke=INK, sw=0.7)

    def poly(vals):
        return " ".join(f"{'M' if i == 0 else 'L'} {kx[k]:.2f} {yt(v):.2f}" for i, (k, v) in enumerate(zip(ks, vals)))

    # Full KV reference and matched fresh-prefill cost per K (dashed, no markers).
    fk = [float(ad["full_kv"]["by_k"][f"K={k}"]["ttft_mean_sec"]) for k in ks]
    s.path(poly(fk), stroke=REF, sw=1.0, dash="1.4,1.8")
    series = [("CF-Phase", AMBER, "amber"), ("CF-Count-Realloc", COBALT, "cobalt")]
    for m_key, col, _ in series:
        fresh = [float(ad[m_key]["amortized"][f"K={k}"]["matched_fresh_ttft_sec"]) for k in ks]
        assert abs(fresh[-1] - float(ad[m_key]["fresh_reprefill_ttft_sec"])) < 1e-9
        s.path(poly(fresh), stroke=col, sw=0.9, dash="3,2.2")
    reuse = {}
    for m_key, col, _ in series:
        vals = [float(ad[m_key]["amortized"][f"K={k}"]["amortized_ttft_sec"]) for k in ks]
        reuse[m_key] = vals
        s.path(poly(vals), stroke=col, sw=1.8, join="round", cap="round")
        for k, v in zip(ks, vals):
            s.circle(kx[k], yt(v), 3.0, fill=col, stroke=WHITE, sw=1.0)
    for k in ks:
        s.text(kx[k], py1 + 11.0, f"K={k}", anchor="middle")

    # Direct labels: K=1 values, line names, and a tabular right-hand rail at K=8.
    s.text(kx[1] - 6.0, yt(reuse["CF-Phase"][0]) + 11.0, f'{reuse["CF-Phase"][0]:.2f} s', anchor="end", cls="b amber")
    s.text(kx[1] - 6.0, yt(reuse["CF-Count-Realloc"][0]) + 11.5, f'{reuse["CF-Count-Realloc"][0]:.2f} s', anchor="end", cls="b cobalt")
    s.text(kx[1] + 22.0, yt(11.3) + 2.8, "CF-Phase", cls="b amber")
    s.text(kx[2] - 12.0, yt(3.35) + 2.8, "CF-Count-Realloc", cls="b cobalt")

    x_num = 418.0
    ph8, cr8 = reuse["CF-Phase"][-1], reuse["CF-Count-Realloc"][-1]
    ph_f, cr_f = float(ad["CF-Phase"]["fresh_reprefill_ttft_sec"]), float(ad["CF-Count-Realloc"]["fresh_reprefill_ttft_sec"])
    assert (f"{ph_f / ph8:.2f}", f"{cr_f / cr8:.2f}") == ("2.46", "1.98")
    rail = [
        (yt(ph_f) + 2.8, f"{ph_f:.2f} s", " fresh", "amber", ""),
        (yt(cr_f) + 2.8, f"{cr_f:.2f} s", " fresh", "cobalt", ""),
        (yt(ph8) - 0.6, f"{ph8:.2f} s", " · 2.46×", "amber", "b"),
        (yt(cr8) + 8.6, f"{cr8:.2f} s", " · 1.98×", "cobalt", "b"),
        (yt(fk[-1]) + 2.8, f"{fk[-1]:.2f} s", " Full KV ref", "slate", ""),
    ]
    for y, num, tail, col, b in rail:
        s.text(x_num, y, num, anchor="end", cls=f"{b} {col}".strip())
        s.text(x_num, y, tail, cls=f"{b} {col}".strip())

    restore_ms = sorted(float(ad[m]["restore_mean_sec"]) * 1000.0 for m, _, _ in series)
    exact = [ad[m][k] for m, _, _ in series for k in ("bit_exact_tokens_total", "bit_exact_logits_total")]
    assert (f"{restore_ms[0]:.0f}–{restore_ms[1]:.0f}", exact) == ("18–26", ["16/16"] * 4)
    s.text(bx, 158.0, "K = 8: 1.98×–2.46× faster than fresh prefill", cls="b cobalt")
    s.text(bx, 169.5, "Restore 18–26 ms · 32/32 bit-exact · Full KV still faster", cls="slate")

    return s.render()


def build_fig5_ernie_deployment(ev: dict) -> str:
    W, H = 468.0, 200.0
    er = ev["ernie_live_tp4"]
    bf = er["stock_bf16"]
    cf = er["cf_ernie_pure_cf_ea91082"]
    s = Svg(W, H, "4-Spark TP=4 CF-ERNIE-Unified Capacity, Throughput, and Observed Retrieval")

    # ---------- (a) configured cap vs. free RAM ----------
    s.text(0, 9, "(a) Configured Cap vs. Free RAM", size=9, cls="b")
    s.text(0, 20, "4-Spark TP=4 · Rank-0 Free RAM (↑ more free)", cls="slate")

    # The y-axis runs 0-30 GiB and stops at its top tick, leaving room for the axis title above it.
    px0, px1, py0, py1 = 33.0, 194.0, 41.0, 162.0

    def xm(cap_k: float) -> float:
        return px0 + cap_k / 285.0 * (px1 - px0)

    def ym(gib: float) -> float:
        return py1 - gib / 30.0 * (py1 - py0)

    s.text(0, 33.0, "Free RAM", cls="b slate")
    s.line(px0, py0, px0, py1, stroke=INK, sw=0.7)
    s.line(px0, py1, px1, py1, stroke=INK, sw=0.7)
    for rv in (0, 10, 20, 30):
        s.line(px0 - 2.5, ym(rv), px0, ym(rv), stroke=INK, sw=0.7)
        s.text(px0 - 6.0, ym(rv) + 2.8, "30 GiB" if rv == 30 else f"{rv}", anchor="end", cls="slate")
    for cv in (40, 262):
        s.line(xm(cv), py1, xm(cv), py1 + 2.5, stroke=INK, sw=0.7)
    s.text(xm(40), py1 + 11.0, "40K", anchor="middle", cls="slate")
    s.text(xm(262), py1 + 11.0, "262K", anchor="middle", cls="slate")
    s.text((xm(40) + xm(262)) / 2.0 + 2.0, py1 + 11.0, "configured cap / session", anchor="middle", cls="slate")

    bf16_free = float(bf["arm"]["concurrency"]["15K_C16"]["mem_avail_after_gib"])
    cf_free = float(cf["arm"]["concurrency"]["15K_C16"]["mem_avail_after_gib"])
    cf_lo = min(float(cf["xover"][k]["mem_avail_after_gib"]) for k in ("32K_C4", "64K_C4"))
    s4 = sorted(float(bf["xover"][k]["mem_avail_after_gib"]) for k in ("32K_C4", "64K_C4"))
    assert (f"{cf_free - bf16_free:.2f}", f"{cf_lo:.1f}–{cf_free:.1f}", f"{s4[0]:.1f}–{s4[1]:.1f}") == (
        "4.62", "21.1–21.4", "28.5–29.4")
    assert (bf["short_cfg"], bf["xover_cfg"], cf["cfg"]) == (
        {"sessions": 16, "cap_k": 40}, {"sessions": 4, "cap_k": 64}, {"sessions": 16, "cap_k": 262})
    assert f"{262144 / 40960:.1f}" == "6.4"
    x1, y1 = xm(40), ym(bf16_free)
    x4, y4 = xm(262), ym(cf_free)
    x2 = xm(64)

    # Quiet S=4 reference: hollow, and a quarter of the S=16 marker area.
    s.circle(x2 - 2.6, ym(s4[1]), 2.1, fill=WHITE, stroke=REF_DK, sw=1.0)
    s.circle(x2 + 2.6, ym(s4[0]), 2.1, fill=WHITE, stroke=REF_DK, sw=1.0)
    s.text(x2 + 10.5, ym(s4[1]) - 2.5, [("BF16 S4/64K", "b slate"), (" · 28.5–29.4 GiB", "slate")])
    s.text(x2 + 10.5, ym(s4[1]) + 7.9, "4× fewer sessions (S=4)", cls="slate")

    # Hero trajectory: same 16 sessions, 6.4x deeper configured cap, more RAM left.
    ang = math.atan2(y4 - y1, x4 - x1)
    ux, uy = math.cos(ang), math.sin(ang)
    s.line(x1 + 7.0, y1, x4, y1, stroke=REF, sw=0.7, dash="1.4,1.8")
    s.line(x4, y1, x4, y4 + 6.5, stroke=TEAL, sw=1.3)
    s.arrow([(x1 + 7.0 * ux, y1 + 7.0 * uy), (x4 - 7.0 * ux, y4 - 7.0 * uy)], color=COBALT, sw=1.6, head=5.8)
    s.circle(x1, y1, 4.2, fill=REF_DK, stroke=WHITE, sw=0.9)
    s.circle(x4, y4, 4.2, fill=COBALT, stroke=WHITE, sw=0.9)
    # Callout starts left of the BF16 marker so its longer second line stays clear of the rising arrow.
    s.text(px0 + 5.0, y1 - 29.9, "6.4× deeper S16 cap", size=9, cls="b cobalt")
    s.text(px0 + 5.0, y1 - 18.9, "+4.6 GiB more free RAM", size=9, cls="b teal")

    s.text(x1 - 4.0, y1 + 15.0, "Stock BF16", cls="b slate")
    s.text(x1 - 4.0, y1 + 25.2, "S16/40K", cls="slate")
    s.text(x1 - 4.0, y1 + 35.4, "16.77 GiB free", cls="slate")
    s.text(px1, y1 + 15.0, "CF-ERNIE ea91082", anchor="end", cls="b cobalt")
    s.text(px1, y1 + 25.2, "S16/262K", anchor="end", cls="slate")
    s.text(px1, y1 + 35.4, "21.1–21.4 GiB free", anchor="end", cls="slate")

    s.text(0, 186.0, "Configured cap: 262,144 vs. 40,960 tok · 128K archive", cls="slate")
    s.text(0, 196.5, "v2_calib=0 (separate MLA contract)", cls="slate")

    s.vrule(205.0, 2.0, 198.0)

    # ---------- (b) decode-window and end-to-end throughput ----------
    bx = 216.0
    s.text(bx, 9, "(b) Multi-Session Throughput (tok/s)", size=9, cls="b")
    s.rect(bx, 13.6, 6.6, 6.6, fill=COBALT)
    w1 = s.text(bx + 9.5, 20, "ea91082 vs. ", cls="slate")
    s.rect(bx + 9.5 + w1 + 1.0, 13.6, 6.6, 6.6, fill=REF)
    s.text(bx + 9.5 + w1 + 10.5, 20, "Stock BF16 · Top: paired needles (CF / BF16)", cls="slate")

    gx0, gx1, y0 = 236.0, 468.0, 140.0
    k = (y0 - 56.0) / 74.68

    def yr(v: float) -> float:
        return y0 - v * k

    for gv in (0, 20, 40, 60):
        s.text(gx0 - 4.0, yr(gv) + 2.8, f"{gv}", anchor="end", cls="slate")

    def cell(arm, key):
        d = arm["arm"]["concurrency"][key] if key in arm["arm"]["concurrency"] else arm["xover"][key]
        return float(d["decode_window_tok_s"]), float(d["e2e_tok_s"]), f'{d["pass_content"]}/{d["total"]}', d["completion_tokens"]

    groups = [("15K C=4", "15K_C4"), ("15K C=16", "15K_C16"), ("32K C=4", "32K_C4"), ("64K C=4", "64K_C4")]
    gw = (gx1 - gx0) / len(groups)
    bw_, inner, mid = 9.0, 1.0, 6.0
    for i, (label, key) in enumerate(groups):
        cx = gx0 + gw * (i + 0.5)
        bf_dw, bf_e2e, bf_n, bf_tok = cell(bf, key)
        cf_dw, cf_e2e, cf_n, cf_tok = cell(cf, key)
        unranked = bf_tok != cf_tok and key == "64K_C4"
        xs = [cx - mid / 2 - 2 * bw_ - inner, cx - mid / 2 - bw_, cx + mid / 2, cx + mid / 2 + bw_ + inner]
        for x, v, col in zip(xs, (bf_dw, cf_dw, bf_e2e, cf_e2e), (REF, COBALT, HAIR2, COBALT_LT)):
            s.rect(x, yr(v), bw_, y0 - yr(v), fill=col)
            for gv in (20, 40, 60):  # white gridlines erase through the bars only
                if v > gv:
                    s.line(x, yr(gv), x + bw_, yr(gv), stroke=WHITE, sw=0.7)
        if unranked:
            for x, v in zip(xs[2:], (bf_e2e, cf_e2e)):
                s.hatch(x, yr(v), bw_, y0 - yr(v), color=WHITE, gap=2.6, sw=0.9)
        x_dec, x_e2e = xs[0] + bw_ + inner / 2.0, xs[2] + bw_ + inner / 2.0
        delta = (cf_dw / bf_dw - 1.0) * 100.0
        s.text(
            x_dec, yr(max(bf_dw, cf_dw)) - 4.0, f"{delta:+.0f}%".replace("-", "−"),
            anchor="middle", cls="b teal" if delta > 0 else "b slate",
        )
        s.text(cx, 34.5, [(cf_n, "b cobalt"), (f" · {bf_n}", "slate")], anchor="middle")
        s.text(x_dec, y0 + 10.0, "Dec", anchor="middle", cls="slate")
        s.text(x_e2e, y0 + 10.0, "E2E*" if unranked else "E2E", anchor="middle", cls="slate")
        s.text(cx, y0 + 21.5, label, anchor="middle", cls="b")
    s.line(gx0, y0, gx1, y0, stroke=INK, sw=0.7)

    assert (cell(cf, "64K_C4")[3], cell(bf, "64K_C4")[3]) == (512, 460)
    e2e = [(cell(cf, k_)[1] / cell(bf, k_)[1] - 1.0) * 100.0 for _, k_ in groups[:3]]
    assert (f"{max(e2e):.0f}", f"{min(e2e):.0f}") == ("-4", "-6")
    s.text(bx, 186.0, "1 wave/arm · 15K–32K E2E −4% to −6%", cls="slate")
    s.text(bx, 196.5, "*64K E2E unranked (512 vs. 460 tok)", cls="slate")

    return s.render()


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    ev = json.loads((DATA_DIR / "locked_evidence.json").read_text())
    phase_c = json.loads((DATA_DIR / "phase_c_results.json").read_text())

    outputs = {
        "fig1_architecture.svg": build_fig1_architecture(),
        "fig2_confirmatory_forest.svg": build_fig2_confirmatory_forest(phase_c),
        "fig3_mechanism_cascade.svg": build_fig3_mechanism_cascade(ev),
        "fig4_memory_reuse.svg": build_fig4_memory_reuse(ev),
        "fig5_ernie_deployment.svg": build_fig5_ernie_deployment(ev),
    }
    for name, content in outputs.items():
        path = FIGS_DIR / name
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.name} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
