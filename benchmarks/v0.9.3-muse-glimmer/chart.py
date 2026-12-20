#!/usr/bin/env python3
"""Render the BARE Muse Glimmer 1.5 30B NVFP4 benchmark chart in BARE housestyle.

  python3 benchmarks/v0.9.3-muse-glimmer/chart.py [output.png]
"""
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ASSETS = os.path.join(REPO_ROOT, "assets")
SANS = "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf"
MONO = "/usr/share/fonts/truetype/ubuntu/UbuntuSansMono[wght].ttf"
if not os.path.exists(MONO):
    MONO = "/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf"

BG = (13, 16, 19)
CARD = (18, 22, 27)
CARD_LINE = (40, 46, 54)
FG = (244, 244, 241)
DIM = (150, 158, 168)
FAINT = (110, 117, 126)
CYAN = (34, 211, 238)
CYAN_DIM = (14, 116, 144)
GREEN = (52, 211, 153)
GREEN_BG = (16, 48, 40)
TRACK = (34, 39, 46)
W = 2560
M = 125


def font(path, size, weight=400):
    f = ImageFont.truetype(path, size)
    try:
        axes = f.get_variation_axes()
        values = []
        for axis in axes:
            name = axis.get("name", b"")
            name = name.decode() if isinstance(name, bytes) else str(name)
            if "eight" in name.lower():
                values.append(weight)
            else:
                values.append(axis.get("default", 100))
        f.set_variation_by_axes(values)
    except Exception:
        pass
    return f


def raster(svg, height):
    tmp = tempfile.mktemp(suffix=".png")
    subprocess.run(["convert", "-background", "none", "-density", "600", svg, tmp], check=True)
    im = Image.open(tmp).convert("RGBA")
    os.unlink(tmp)
    return im.resize((round(im.width * height / im.height), height), Image.LANCZOS)


def text_w(d, s, f):
    return d.textlength(s, font=f)


def chip(d, x, y, label, f, fg, bg, line, pad=(22, 12), radius=8, dot=None):
    w = text_w(d, label, f) + pad[0] * 2 + (26 if dot else 0)
    h = f.size + pad[1] * 2
    d.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=bg, outline=line, width=2)
    tx = x + pad[0]
    if dot:
        d.ellipse([tx, y + h / 2 - 5, tx + 10, y + h / 2 + 5], fill=dot)
        tx += 26
    d.text((tx, y + h / 2), label, font=f, fill=fg, anchor="lm")
    return x + w


def header(img, d, title, subtitle_parts, tags, status):
    icon = raster(os.path.join(ASSETS, "bare-icon-dark.svg"), 520)
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cx, cy = W - 330, 330
    gd.ellipse([cx - 260, cy - 200, cx + 260, cy + 260], fill=(34, 211, 238, 70))
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    img.alpha_composite(glow)
    faint = icon.copy()
    faint.putalpha(faint.getchannel("A").point(lambda a: a * 0.07))
    img.alpha_composite(faint, (W - 600, 70))

    wm = raster(os.path.join(ASSETS, "bare-wordmark-dark.svg"), 92)
    img.alpha_composite(wm, (M - 14, 96))
    mono_s = font(MONO, 30, 500)
    chip(
        d,
        M + wm.width + 20,
        116,
        "sm_121a · ~23.3 MB Rust",
        mono_s,
        CYAN,
        (14, 34, 42),
        CYAN_DIM,
        pad=(20, 12),
        radius=6,
    )
    right = "spark-01 · GB10"
    rf = font(MONO, 34, 400)
    rw = text_w(d, right, rf)
    d.text((W - M - rw, 142), right, font=rf, fill=DIM, anchor="lm")
    d.ellipse([W - M - rw - 34, 136, W - M - rw - 22, 148], fill=CYAN)

    d.text((M, 255), title, font=font(SANS, 114, 700), fill=FG)
    x = M
    sf = font(SANS, 41, 400)
    sbf = font(SANS, 41, 500)
    for text, strong in subtitle_parts:
        f = sbf if strong else sf
        d.text((x, 420), text, font=f, fill=FG if strong else DIM)
        x += text_w(d, text, f)

    x = M
    tf = font(SANS, 33, 500)
    for label, kind in tags:
        if kind == "cyan":
            x = chip(d, x, 505, label, tf, CYAN, (14, 34, 42), CYAN_DIM, dot=CYAN) + 20
        elif kind == "green":
            x = chip(d, x, 505, label, tf, GREEN, GREEN_BG, (30, 90, 70), dot=GREEN) + 20
        else:
            x = chip(d, x, 505, label, tf, FG, (22, 26, 31), CARD_LINE, dot=DIM) + 20

    pf = font(MONO, 30, 700)
    end = chip(d, M, 612, "COMPLETED", pf, GREEN, GREEN_BG, (30, 90, 70), pad=(30, 14), radius=40)
    d.text((end + 30, 612 + 29), status, font=font(SANS, 38, 400), fill=FG, anchor="lm")


def section_label(d, y, title, meta):
    tf = font(MONO, 30, 700)
    mf = font(SANS, 32, 400)
    d.text((M, y), title, font=tf, fill=CYAN, anchor="lm")
    tw = text_w(d, title, tf)
    d.text((M + tw + 24, y), meta, font=mf, fill=DIM, anchor="lm")


def table_card(d, top, rows, cols, h_row, mid_offset=460, label_min_w=240, bar_color=CYAN):
    card_bottom = top + 96 + h_row * len(rows) + 14
    d.rounded_rectangle([M - 10, top, W - M + 10, card_bottom], radius=26, fill=CARD, outline=CARD_LINE, width=2)
    hf = font(MONO, 28, 600)
    left, mid, right = cols
    d.text((M + 58, top + 50), left, font=hf, fill=DIM, anchor="lm")
    d.text((W - M - mid_offset, top + 50), mid, font=hf, fill=DIM, anchor="rm")
    d.text((W - M - 58, top + 50), right, font=hf, fill=DIM, anchor="rm")
    d.line([(M - 10, top + 96), (W - M + 10, top + 96)], fill=CARD_LINE, width=2)

    y = top + 96
    lf = font(MONO, 32, 700)
    df = font(SANS, 34, 400)
    dbf = font(SANS, 34, 600)
    vf = font(SANS, 76, 700)
    uf = font(SANS, 36, 400)
    rf = font(SANS, 56, 700)
    ruf = font(MONO, 30, 500)

    for i, row in enumerate(rows):
        cy = y + 72
        lw = max(label_min_w, text_w(d, row["label"], lf) + 52)
        lh = lf.size + 32
        d.rounded_rectangle([M + 58, cy - lh / 2, M + 58 + lw, cy + lh / 2], radius=10, fill=(24, 29, 35), outline=CARD_LINE, width=2)
        d.text((M + 58 + lw / 2, cy), row["label"], font=lf, fill=FG, anchor="mm")

        x = M + 58 + lw + 32
        for text, strong in row["desc"]:
            f = dbf if strong else df
            d.text((x, cy), text, font=f, fill=FG if strong else DIM, anchor="lm")
            x += text_w(d, text, f)

        unit_w = text_w(d, row["unit"], uf)
        vx = W - M - mid_offset - unit_w - 10
        d.text((vx, cy + 23), row["value"], font=vf, fill=bar_color, anchor="rs")
        d.text((W - M - mid_offset, cy + 23), row["unit"], font=uf, fill=DIM, anchor="rs")

        ru = row.get("right_unit", "")
        ru_font = ruf if row.get("right_mono") else uf
        ru_color = row.get("right_unit_color", DIM)
        ruw = text_w(d, ru, ru_font) + (12 if ru else 0)
        d.text((W - M - 58 - ruw, cy + 23), row["right"], font=rf, fill=FG, anchor="rs")
        if ru:
            d.text((W - M - 58, cy + 23), ru, font=ru_font, fill=ru_color, anchor="rs")

        by = y + h_row - 44
        d.rounded_rectangle([M + 58, by, W - M - 58, by + 9], radius=5, fill=TRACK)
        fx = M + 58 + (W - 2 * M - 116) * max(0.0, min(1.0, row["frac"]))
        d.rounded_rectangle([M + 58, by, fx, by + 9], radius=5, fill=bar_color)

        if row.get("marker_frac") is not None:
            mx = M + 58 + (W - 2 * M - 116) * max(0.0, min(1.0, row["marker_frac"]))
            d.rectangle([mx - 2, by - 6, mx + 2, by + 15], fill=FG)

        y += h_row
        if i + 1 < len(rows):
            d.line([(M - 10, y), (W - M + 10, y)], fill=(30, 35, 42), width=2)
    return card_bottom


def serving_strip(d, top):
    h = 92
    d.rounded_rectangle([M - 10, top, W - M + 10, top + h], radius=20, fill=CARD, outline=CARD_LINE, width=2)
    cf = font(MONO, 28, 700)
    end = chip(d, M + 26, top + 20, "SERVING", cf, CYAN, (14, 34, 42), CYAN_DIM, pad=(22, 12), radius=8)
    parts = [
        ("2.2K TTFT: ", False),
        ("980 ms cold", True),
        ("ARROW", None),
        ("143 ms L1", True),
        (" / ", False),
        ("174 ms cold .bssd", True),
        ("   ·   ATEM tools ", False),
        ("78.4 tok/s", True),
        ("   ·   JSON schema ", False),
        ("69.7 tok/s", True),
        ("   ·   lazy ViT-G/14", False),
    ]
    x = end + 32
    sf = font(SANS, 33, 400)
    sbf = font(SANS, 33, 600)
    cy = top + h / 2
    for text, strong in parts:
        if text == "ARROW":
            x += 12
            d.line([(x, cy + 1), (x + 24, cy + 1)], fill=CYAN, width=3)
            d.polygon([(x + 20, cy - 6), (x + 30, cy + 1), (x + 20, cy + 8)], fill=CYAN)
            x += 42
            continue
        f = sbf if strong else sf
        d.text((x, cy), text, font=f, fill=FG if strong else DIM, anchor="lm")
        x += text_w(d, text, f)
    return top + h


def footer(d, lines, H):
    y = H - 222
    ff = font(SANS, 32, 400)
    for line in lines:
        d.text((M, y), line, font=ff, fill=DIM)
        y += 44
    mf = font(MONO, 34, 400)
    d.text((M, H - 96), "github.com/thefullctx/bare-engine", font=mf, fill=FG)
    right = "1× NVIDIA DGX Spark · 128 GB Unified"
    d.text((W - M - text_w(d, right, mf), H - 96), right, font=mf, fill=DIM)


def render(out_path):
    H = 2880
    img = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(img)

    header(
        img,
        d,
        "Muse Glimmer 1.5 30B",
        [
            ("meta-models/", False),
            ("Muse-Glimmer-1.5-30B-NVFP4", True),
            (" · 52L NVFP4 + B=16 DFlash-2 · v0.9.3", False),
        ],
        [
            ("BARE Native CUDA", "cyan"),
            ("NVFP4 + B=16 DFlash-2", "plain"),
            ("Zero Python · PyTorch · Docker", "plain"),
            ("EXACT Bit-Identical · FAST Opt-In", "green"),
        ],
        "1× GB10 · interleaved A B C C B A · 256 tok decode & cold prefill",
    )

    y = 735
    section_label(d, y, "DECODE", "256 tokens · chat template · B=16 DFlash-2 tree + 128K shortlist")
    decode_rows = [
        {
            "label": "COPY / EDIT",
            "desc": [("DFlash-2 + lookup · ", False), ("51.3 W", True), (" (1.35 tok/J) · base 35.7", False)],
            "value": "69.2",
            "unit": "tok/s",
            "right": "58.2",
            "right_unit": "EXACT",
            "frac": 69.15 / 69.15,
            "marker_frac": 58.19 / 69.15,
        },
        {
            "label": "CODE (RUST)",
            "desc": [("B=16 tree · 128K shortlist · ", False), ("51.2 W", True), (" (1.10 tok/J) · base 34.4", False)],
            "value": "56.7",
            "unit": "tok/s",
            "right": "56.6",
            "right_unit": "EXACT",
            "frac": 56.72 / 69.15,
            "marker_frac": 56.59 / 69.15,
        },
        {
            "label": "PROSE",
            "desc": [("B=16 tree · 128K shortlist · ", False), ("50.8 W", True), (" (1.02 tok/J) · base 33.2", False)],
            "value": "51.5",
            "unit": "tok/s",
            "right": "48.2",
            "right_unit": "EXACT",
            "frac": 51.53 / 69.15,
            "marker_frac": 48.17 / 69.15,
        },
        {
            "label": "SAMPLED T=1",
            "desc": [("Exact target dist · seed 42 · Rust / Prose ", False), ("41.9", True), (" · base 12.9", False)],
            "value": "46.0",
            "unit": "tok/s",
            "right": "43.8",
            "right_unit": "EXACT",
            "frac": 46.02 / 69.15,
            "marker_frac": 43.84 / 69.15,
        },
        {
            "label": "PLAIN M=1",
            "desc": [("No drafter · 14.9 GB/step NVFP4 weights · FAST 13.2", False)],
            "value": "13.5",
            "unit": "tok/s",
            "right": "1.00×",
            "right_unit": "base",
            "frac": 13.52 / 69.15,
        },
    ]
    bottom = table_card(
        d,
        y + 38,
        decode_rows,
        ("WORKLOAD", "FAST", "EXACT / GAIN"),
        h_row=168,
        mid_offset=460,
        label_min_w=278,
    )

    y = bottom + 68
    section_label(d, y, "COLD PREFILL", "uncached · wide TMA/NVFP4 · m16n8k64 mxf4nvf4 + Flash (FAST)")
    prefill_rows = [
        {
            "label": "2K",
            "desc": [("2,048 tok · EXACT ", False), ("511.8 tok/s", True), (" (4.01 s) · base 185.0", False)],
            "value": "2,536.1",
            "unit": "tok/s",
            "right": "0.81s",
            "right_unit": "(13.7×)",
            "right_mono": True,
            "right_unit_color": GREEN,
            "frac": 2536.1 / 2536.1,
            "marker_frac": 511.8 / 2536.1,
        },
        {
            "label": "8K",
            "desc": [("8,192 tok · EXACT ", False), ("469.8 tok/s", True), (" (17.44 s) · base 156.9", False)],
            "value": "2,348.0",
            "unit": "tok/s",
            "right": "3.49s",
            "right_unit": "(15.0×)",
            "right_mono": True,
            "right_unit_color": GREEN,
            "frac": 2348.0 / 2536.1,
            "marker_frac": 469.8 / 2536.1,
        },
        {
            "label": "32K",
            "desc": [("32,768 tok · EXACT ", False), ("379.2 tok/s", True), (" (86.41 s) · base 113.4", False)],
            "value": "2,010.6",
            "unit": "tok/s",
            "right": "16.30s",
            "right_unit": "(17.7×)",
            "right_mono": True,
            "right_unit_color": GREEN,
            "frac": 2010.6 / 2536.1,
            "marker_frac": 379.2 / 2536.1,
        },
    ]
    bottom = table_card(
        d,
        y + 38,
        prefill_rows,
        ("CONTEXT", "FAST", "TTFT · GAIN"),
        h_row=168,
        mid_offset=545,
        label_min_w=138,
    )

    strip_bottom = serving_strip(d, bottom + 48)
    assert strip_bottom < H - 250, f"Strip overlaps footer: {strip_bottom} vs {H - 250}"

    footer(
        d,
        [
            "Median of 2 interleaved pairs (1 pair at 32K prefill) vs 98ca674 baseline, base model, no LoRA. White bar tick = EXACT; power is NVML snapshot.",
            "EXACT hashes match 98ca674 (3e6fceddff6aade1 @ 32, b564c84f2ab56665 @ 512). FAST is opt-in (plain == DFlash-2 parity across all pins).",
        ],
        H,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.convert("RGB").save(out_path, optimize=True)
    print(out_path, img.size)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "benchmarks", "bare-muse-glimmer-1.5-benchmark.png")
    render(out)
