#!/usr/bin/env python3
"""Build GitHub README assets: social preview card and padded light/dark figures.

Writes, relative to the repository root:

    assets/social-preview.svg               1280 x 640 Open Graph card
    assets/social-preview.png               raster of the card (written only when `typst` is on PATH)
    assets/figs/fig1..5_{light,dark}.svg    padded GitHub Light & Dark variants of paper/figs/fig1..5.svg

Standard library only. Text metrics, the font stack, and the light palette come from
build_figs.py so the card and the paper figures share one typographic grammar.
The 10 README figure variants transform directly from the locked paper/figs/fig1..5.svg
sources with zero geometry drift.

Usage: python3 paper/scripts/build_gh_assets.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from build_figs import COBALT, FONT_SANS, INK, SLATE, esc, tw

REPO = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO / "assets"
PAPER_FIGS_DIR = REPO / "paper" / "figs"
GH_FIGS_DIR = ASSETS_DIR / "figs"

FIG_STEMS = (
    "fig1_architecture",
    "fig2_confirmatory_forest",
    "fig3_mechanism_cascade",
    "fig4_memory_reuse",
    "fig5_ernie_deployment",
)

FIG_PAD_X = 14.0
FIG_PAD_Y = 14.0
FIG_CARD_RX = 8.0

SVG_NS = "http://www.w3.org/2000/svg"
XML_NS = "http://www.w3.org/XML/1998/namespace"
HEX_RE = re.compile(r"#[0-9A-Fa-f]{6}\b")

# GitHub Dark (#0D1117) surface and explicit semantic color maps for all 19 hex
# values present in paper/figs/fig1..5.svg. Any unmapped hex fails closed.
DARK_SURFACE = "#0D1117"
DARK_BORDER = "#30363D"
LIGHT_SURFACE = "#FFFFFF"
LIGHT_BORDER = "#E2E8F0"

DARK_CSS_MAP: dict[str, str] = {
    "#182230": "#E6EDF3",  # Primary text ink (16.0:1 on #0D1117)
    "#5B6778": "#9BA6B5",  # Secondary/muted slate text (7.7:1)
    "#0B5FA5": "#58A6FF",  # Accent cobalt text (7.5:1)
    "#0F766E": "#2DD4BF",  # Positive teal text (10.2:1)
    "#A35A12": "#F59E0B",  # Amber callout text (8.8:1)
    "#B83B2A": "#F87171",  # Warning vermilion text (6.8:1; 5.7:1 on #381B1F)
    "#FFFFFF": "#FFFFFF",  # Crisp white labels inside filled cobalt/teal bars
}

# Attribute-level dark palette keyed by (tag, attr, hex) with fallback to
# (None, attr, hex) and (None, None, hex).
DARK_ATTR_MAP: dict[tuple[str | None, str | None, str], str] = {
    # Canvas knockout & hollow fills/strokes (Fig 2 H5/H6 band halos handled geometrically)
    (None, "fill", "#FFFFFF"): DARK_SURFACE,
    (None, "stroke", "#FFFFFF"): DARK_SURFACE,
    # Primary structural ink (axes, ticks, arrows, Fig 3b doc-dot outlines)
    (None, None, "#182230"): "#D0D7DE",
    # Muted structural slate (zero-line, H1-H3 CI/rings, Reset box, BF16 markers)
    (None, None, "#64748B"): "#8B949E",
    # Mid neutral bars (L0, T1-T3, BF16 Dec) and secondary strokes (CIs, 48 rej., Full KV dashed)
    (None, None, "#94A3B8"): "#7D8B9E",
    # Plain log n baseline bar (Fig 3a)
    ("rect", "fill", "#B4BFCD"): "#6E7D91",
    # Subtle gridlines/rules vs receding neutral bars (Sinks+W, Full KV ref, BF16 E2E)
    (None, "stroke", "#CBD5E1"): "#3B4452",
    ("rect", "fill", "#CBD5E1"): "#434E5E",
    # Panel dividers / y-gridlines vs Fig 1c "416 slots" neutral bar
    (None, "stroke", "#E2E8F0"): "#30363D",
    ("rect", "fill", "#E2E8F0"): "#212833",
    # Primary cobalt: filled bars keep WCAG AA >=4.5:1 with #FFFFFF text; lines/dots/strokes pop
    ("rect", "fill", "#0B5FA5"): "#1F6FEB",
    (None, None, "#0B5FA5"): "#58A6FF",
    # Secondary teal: filled bars keep WCAG AA >=4.5:1 with #FFFFFF text; strokes pop
    ("rect", "fill", "#0F766E"): "#118075",
    (None, None, "#0F766E"): "#2DD4BF",
    # Soft secondary series fills (Fig 3b Witness+Val light teal, Fig 5b CF E2E muted blue)
    ("rect", "fill", "#87BAB6"): "#5CC2B6",
    ("rect", "fill", "#9DBFDB"): "#336299",
    # Amber lines/dots/boxes and warm sand bars (Meta+Log, 4-Band Phase)
    (None, None, "#C26D1A"): "#F59E0B",
    ("rect", "fill", "#E3BE97"): "#D49448",
    # Vermilion warning crosses (Fig 2 H4)
    (None, None, "#B83B2A"): "#F87171",
    # Soft dark tinted surfaces (Fig 1a boxes, Fig 2 H5/H6 band, Fig 1c -96 overflow bar)
    ("rect", "fill", "#EDF4FA"): "#132740",
    ("rect", "fill", "#EAF4F2"): "#102B29",
    ("rect", "fill", "#FAECE9"): "#381B1F",
}

DARK_TINT_RECT_FILLS = frozenset({"#EDF4FA", "#EAF4F2", "#FAECE9"})

TITLE = ("Context Folding", "Compresses KV Caches")
THEME = dict(surface="#FFFFFF", ink=INK, muted=SLATE, cobalt=COBALT, tick="#CBD5E1")
FALLBACK_SLACK = 1.08


class Canvas:
    """Minimal SVG writer: attributes only, no CSS, no external references."""

    def __init__(self, w: float, h: float, label: str, surface: str):
        self.w, self.h, self.label = w, h, label
        self.out = [f'<rect width="{w:g}" height="{h:g}" fill="{surface}"/>']

    def rect(self, x: float, y: float, w: float, h: float, fill: str) -> None:
        self.out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>')

    def text(self, x: float, y: float, spans: list[tuple[str, str, bool]], size: float, max_w: float) -> float:
        """Draw one line of (text, fill, bold) spans; return its width in Liberation Sans."""
        width = sum(tw(t, size, bold) for t, _, bold in spans)
        assert width * FALLBACK_SLACK <= max_w, ("".join(t for t, _, _ in spans), round(width, 1), round(max_w, 1))
        body = "".join(
            f'<tspan fill="{fill}"{" font-weight=" + chr(34) + "700" + chr(34) if bold else ""}>{esc(t)}</tspan>'
            for t, fill, bold in spans
        )
        self.out.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:g}" text-anchor="start" xml:space="preserve">{body}</text>'
        )
        return width

    def fold_motif(
        self, x_right: float, y: float, tick_w: float, tick_h: float, pitch: float, gap: float, label_size: float
    ) -> float:
        """40 cache slots above, the 6 that a 15% cap keeps below. Returns the motif's left edge."""
        n_full, n_kept = 40, 6  # 6 / 40 = 15%, the 4K cap
        x0 = x_right - (n_full - 1) * pitch - tick_w
        for row, (n, fill) in enumerate(((n_full, THEME["tick"]), (n_kept, THEME["cobalt"]))):
            for i in range(n):
                self.rect(x0 + i * pitch, y + row * (tick_h + gap), tick_w, tick_h, fill)
        x_label = x0 + (n_kept + 1.5) * pitch
        self.text(
            x_label,
            y + 1.5 * tick_h + gap + label_size * 0.36,
            [("15% of Full KV", THEME["muted"], False)],
            label_size,
            max_w=x_right - x_label,
        )
        return x0

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w:g} {self.h:g}" '
            f'width="{self.w:g}" height="{self.h:g}" role="img" aria-label="{esc(self.label)}" '
            f"font-family='{FONT_SANS}'>"
        )
        return "\n".join([head, f"<title>{esc(self.label)}</title>", *self.out, "</svg>"]) + "\n"


def build_social() -> str:
    """Minimal 1280 x 640 card: centered title and full-width 15% folded-KV motif."""
    w, h, size = 1280.0, 640.0, 86.0
    title_w = tw(TITLE[1], size, True)
    pad = (w - title_w) / 2.0
    c = Canvas(w, h, " ".join(TITLE), THEME["surface"])
    c.rect(0.0, 0.0, w, 8.0, THEME["cobalt"])

    c.text(pad, 248.0, [(TITLE[0], THEME["cobalt"], True)], size, max_w=w - pad - 48.0)
    c.text(pad, 340.0, [(TITLE[1], THEME["ink"], True)], size, max_w=w - pad - 48.0)

    tick_w, tick_h, gap = 11.5, 32.0, 16.0
    pitch = (title_w - tick_w) / 39.0
    c.fold_motif(pad + title_w, 404.0, tick_w=tick_w, tick_h=tick_h, pitch=pitch, gap=gap, label_size=26.0)
    return c.render()


def rasterize(svg_path: Path, png_path: Path, w: int, h: int) -> bool:
    """Render the card at 1 px per unit with Typst, the same renderer the paper uses."""
    typst = shutil.which("typst")
    if typst is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(svg_path, Path(tmp) / "card.svg")
        (Path(tmp) / "card.typ").write_text(
            f'#set page(width: {w}pt, height: {h}pt, margin: 0pt)\n#image("card.svg", width: 100%)\n'
        )
        subprocess.run(
            [typst, "compile", "--ppi", "72", "--root", tmp, str(Path(tmp) / "card.typ"), str(png_path)], check=True
        )
    return True


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _map_dark_css(css_text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        raw = match.group(0).upper()
        if raw not in DARK_CSS_MAP:
            raise ValueError(f"Unmapped CSS hex color in source SVG: {raw}")
        return DARK_CSS_MAP[raw]

    return HEX_RE.sub(repl, css_text)


def _lookup_dark_attr(tag: str, attr: str, raw_hex: str) -> str:
    h = raw_hex.upper()
    for key in ((tag, attr, h), (None, attr, h), (None, None, h)):
        if key in DARK_ATTR_MAP:
            return DARK_ATTR_MAP[key]
    raise ValueError(f"Unmapped SVG attribute hex color: <{tag} {attr}={h!r}>")


def _circle_band_bg(
    elem: ET.Element, tint_rects: list[tuple[float, float, float, float, str]]
) -> str | None:
    cx = float(elem.attrib["cx"])
    cy = float(elem.attrib["cy"])
    for x, y, w, h, dark_fill in tint_rects:
        if x <= cx <= x + w and y <= cy <= y + h:
            return dark_fill
    return None


def _serialize_elem(elem: ET.Element, indent: str = "  ") -> str:
    tag = _local_tag(elem.tag)
    attrs: list[str] = []
    for k, v in elem.attrib.items():
        if k == f"{{{XML_NS}}}space":
            attr_name = "xml:space"
        elif "}" in k:
            raise ValueError(f"Unexpected namespaced attribute: {k}")
        else:
            attr_name = k
        attrs.append(f'{attr_name}="{esc(v)}"')
    attr_str = (" " + " ".join(attrs)) if attrs else ""

    children = list(elem)
    text = elem.text or ""
    if not children and not text:
        return f"{indent}<{tag}{attr_str}/>"
    if not children:
        if tag == "style":
            return f"{indent}<{tag}{attr_str}>{text}</{tag}>"
        return f"{indent}<{tag}{attr_str}>{esc(text)}</{tag}>"
    # Inline children (e.g. <text><tspan>...</tspan></text>) preserve exact whitespace
    parts = [f"{indent}<{tag}{attr_str}>{esc(text)}"]
    for child in children:
        parts.append(_serialize_elem(child, indent=""))
        if child.tail:
            parts.append(esc(child.tail))
    parts.append(f"</{tag}>")
    return "".join(parts)


def transform_paper_figure(src_svg: Path, mode: str) -> str:
    """Wrap a locked paper figure in a padded GitHub Light or Dark card SVG."""
    if mode not in ("light", "dark"):
        raise ValueError(f"Unsupported mode: {mode}")

    root = ET.fromstring(src_svg.read_text(encoding="utf-8"))
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    if len(vb) != 4 or vb[0] != 0.0 or vb[1] != 0.0:
        raise ValueError(f"Unexpected viewBox in {src_svg.name}: {root.attrib['viewBox']!r}")
    src_w, src_h = vb[2], vb[3]
    out_w = src_w + 2.0 * FIG_PAD_X
    out_h = src_h + 2.0 * FIG_PAD_Y

    title_text = ""
    style_text = ""
    body_elems: list[ET.Element] = []
    skipped_bg = False

    for child in list(root):
        tag = _local_tag(child.tag)
        if tag == "title":
            title_text = (child.text or "").strip()
            continue
        if tag == "style":
            style_text = child.text or ""
            continue
        if (
            not skipped_bg
            and tag == "rect"
            and child.attrib.get("fill", "").upper() == "#FFFFFF"
            and float(child.attrib.get("x", "0")) == 0.0
            and float(child.attrib.get("y", "0")) == 0.0
            and abs(float(child.attrib.get("width", "0")) - src_w) < 1e-6
            and abs(float(child.attrib.get("height", "0")) - src_h) < 1e-6
        ):
            skipped_bg = True
            continue
        body_elems.append(child)

    if not skipped_bg:
        raise ValueError(f"Expected full-canvas white background rect in {src_svg.name}")

    if mode == "dark":
        style_text = _map_dark_css(style_text)
        # Collect tinted background rects (e.g., H5/H6 band) before recoloring so
        # white knockout halos on circles inside a band match the band's dark fill.
        tint_rects: list[tuple[float, float, float, float, str]] = []
        for elem in body_elems:
            if _local_tag(elem.tag) == "rect":
                raw_fill = elem.attrib.get("fill", "").upper()
                if raw_fill in DARK_TINT_RECT_FILLS:
                    tint_rects.append(
                        (
                            float(elem.attrib.get("x", "0")),
                            float(elem.attrib.get("y", "0")),
                            float(elem.attrib.get("width", "0")),
                            float(elem.attrib.get("height", "0")),
                            _lookup_dark_attr("rect", "fill", raw_fill),
                        )
                    )

        for elem in body_elems:
            for node in elem.iter():
                tag = _local_tag(node.tag)
                for attr in ("fill", "stroke"):
                    val = node.attrib.get(attr)
                    if not val or not val.startswith("#"):
                        continue
                    if tag == "circle" and attr == "stroke" and val.upper() == "#FFFFFF":
                        band_bg = _circle_band_bg(node, tint_rects)
                        if band_bg is not None:
                            node.attrib[attr] = band_bg
                            continue
                    node.attrib[attr] = _lookup_dark_attr(tag, attr, val)

    surface = DARK_SURFACE if mode == "dark" else LIGHT_SURFACE
    border = DARK_BORDER if mode == "dark" else LIGHT_BORDER

    lines = [
        (
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 {out_w:g} {out_h:g}" '
            f'width="{out_w:g}" height="{out_h:g}" role="img" aria-label="{esc(title_text)}">'
        ),
        f"  <title>{esc(title_text)}</title>",
        f"  <style>{style_text}</style>",
        f'  <rect width="{out_w:g}" height="{out_h:g}" fill="{surface}"/>',
        (
            f'  <rect x="0.5" y="0.5" width="{out_w - 1.0:g}" height="{out_h - 1.0:g}" '
            f'rx="{FIG_CARD_RX:g}" fill="{surface}" stroke="{border}" stroke-width="1"/>'
        ),
        f'  <g transform="translate({FIG_PAD_X:g}, {FIG_PAD_Y:g})">',
    ]
    for elem in body_elems:
        lines.append(_serialize_elem(elem, indent="    "))
    lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_readme_figs() -> list[Path]:
    """Generate padded light and dark README SVG variants for all 5 paper figures."""
    GH_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for stem in FIG_STEMS:
        src = PAPER_FIGS_DIR / f"{stem}.svg"
        for mode in ("light", "dark"):
            out_path = GH_FIGS_DIR / f"{stem}_{mode}.svg"
            svg = transform_paper_figure(src, mode)
            out_path.write_text(svg, encoding="utf-8")
            written.append(out_path)
    return written


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    svg = build_social()
    (ASSETS_DIR / "social-preview.svg").write_text(svg, encoding="utf-8")
    print(f"Wrote assets/social-preview.svg ({len(svg.encode('utf-8')):,} bytes)")
    if rasterize(ASSETS_DIR / "social-preview.svg", ASSETS_DIR / "social-preview.png", 1280, 640):
        print("Wrote assets/social-preview.png (1280 x 640)")
    else:
        print("typst not found: assets/social-preview.png left unchanged")

    fig_paths = build_readme_figs()
    print(f"Wrote {len(fig_paths)} README figures under assets/figs/")


if __name__ == "__main__":
    main()
