#!/usr/bin/env python3
"""Render the BARE v0.10.0 Muse Glimmer 1.5 30B NVFP4 peak benchmark chart.

  python3 benchmarks/v0.10.0-muse-glimmer/chart.py [output.png]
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
        "sm_121a · ~23.5 MB Rust",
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


def table_card(d, top, rows, cols, h_row=184, label_min_w=310, bar_color=CYAN):
    card_bottom = top + 96 + h_row * len(rows) + 18
    d.rounded_rectangle([M - 10, top, W - M + 10, card_bottom], radius=26, fill=CARD, outline=CARD_LINE, width=2)
    hf = font(MONO, 28, 600)
    left, right = cols
    d.text((M + 58, top + 50), left, font=hf, fill=DIM, anchor="lm")
    d.text((W - M - 58, top + 50), right, font=hf, fill=DIM, anchor="rm")
    d.line([(M - 10, top + 96), (W - M + 10, top + 96)], fill=CARD_LINE, width=2)

    y = top + 96
    lf = font(MONO, 32, 700)
    df = font(SANS, 36, 400)
    vf = font(SANS, 84, 700)
    uf = font(SANS, 38, 400)

    for i, row in enumerate(rows):
        cy = y + 78
        lw = max(label_min_w, text_w(d, row["label"], lf) + 52)
        lh = lf.size + 34
        d.rounded_rectangle(
            [M + 58, cy - lh / 2, M + 58 + lw, cy + lh / 2],
            radius=10,
            fill=(24, 29, 35),
            outline=CARD_LINE,
            width=2,
        )
        d.text((M + 58 + lw / 2, cy), row["label"], font=lf, fill=FG, anchor="mm")

        x = M + 58 + lw + 36
        d.text((x, cy), row["desc"], font=df, fill=DIM, anchor="lm")
        x_desc_end = x + text_w(d, row["desc"], df)

        unit_w = text_w(d, row["unit"], uf)
        val_w = text_w(d, row["value"], vf)
        vx = W - M - 58 - unit_w - 14
        val_left = vx - val_w
        assert x_desc_end < val_left - 60, (
            f"Description overlaps value for {row['label']}: {x_desc_end:.1f} vs {val_left:.1f}"
        )
        d.text((vx, cy + 25), row["value"], font=vf, fill=bar_color, anchor="rs")
        d.text((W - M - 58, cy + 25), row["unit"], font=uf, fill=DIM, anchor="rs")

        by = y + h_row - 46
        d.rounded_rectangle([M + 58, by, W - M - 58, by + 10], radius=5, fill=TRACK)
        fx = M + 58 + (W - 2 * M - 116) * max(0.0, min(1.0, row["frac"]))
        d.rounded_rectangle([M + 58, by, fx, by + 10], radius=5, fill=bar_color)

        y += h_row
        if i + 1 < len(rows):
            d.line([(M - 10, y), (W - M + 10, y)], fill=(30, 35, 42), width=2)
    return card_bottom


def highlights_strip(d, top):
    h = 92
    d.rounded_rectangle([M - 10, top, W - M + 10, top + h], radius=20, fill=CARD, outline=CARD_LINE, width=2)
    cf = font(MONO, 28, 700)
    end = chip(d, M + 26, top + 20, "v0.10.0", cf, CYAN, (14, 34, 42), CYAN_DIM, pad=(22, 12), radius=8)
    parts = [
        ("flash_tree attn ", True),
        ("(-81% @ 32K)", False),
        ("   ·   TMA M=64 / M=32 wide verify", False),
        ("   ·   39.7× parallel workspace index ", False),
        ("(0.22 s)", True),
        ("   ·   fresh-thread .bssd fix", False),
    ]
    x = end + 32
    sf = font(SANS, 32, 400)
    sbf = font(SANS, 32, 600)
    cy = top + h / 2
    for text, strong in parts:
        f = sbf if strong else sf
        d.text((x, cy), text, font=f, fill=FG if strong else DIM, anchor="lm")
        x += text_w(d, text, f)
    assert x < W - M - 20, f"Highlights strip overflows card: {x:.1f} vs {W - M - 20}"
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
    H = 2360
    img = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(img)

    header(
        img,
        d,
        "Muse Glimmer 1.5 30B",
        [
            ("meta-models/", False),
            ("Muse-Glimmer-1.5-30B-NVFP4", True),
            (" · 52L NVFP4 + M=64 Wide-Tree DFlash-2 · v0.10.0", False),
        ],
        [
            ("BARE Native CUDA", "cyan"),
            ("flash_tree + TMA M=64", "plain"),
            ("Zero Python · PyTorch · Docker", "plain"),
            ("0 Token Drift · FAST Mode", "green"),
        ],
        "1× GB10 · highest measured tok/s · DFlash-2 wide-tree verify & cold prefill",
    )

    y = 755
    section_label(d, y, "DECODE", "highest measured tok/s · FAST mode · DFlash-2 · 0 token drift")
    decode_rows = [
        {
            "label": "DECODE (PEAK)",
            "desc": "Copy / edit · M=64 wide-tree · BF16 KV · 384 tok",
            "value": "272.0",
            "unit": "tok/s",
            "frac": 272.0 / 272.0,
        },
        {
            "label": "CODE (RUST)",
            "desc": "Multi-turn agentic Rust debug · M=32 · NVFP4 KV · sampled",
            "value": "91.2",
            "unit": "tok/s",
            "frac": 91.2 / 272.0,
        },
        {
            "label": "PROSE",
            "desc": "Frozen Prose (128 tok) · M=64 wide-tree · BF16 KV · greedy",
            "value": "71.3",
            "unit": "tok/s",
            "frac": 71.3 / 272.0,
        },
    ]
    bottom = table_card(
        d,
        y + 42,
        decode_rows,
        ("WORKLOAD", "PEAK"),
        h_row=184,
        label_min_w=326,
    )

    y = bottom + 86
    section_label(d, y, "COLD PREFILL", "highest measured tok/s · uncached · 1,024-row TMA/NVFP4 + Flash")
    prefill_rows = [
        {
            "label": "PREFILL (2K)",
            "desc": "2,048 tok · 0.72 s TTFT · m16n8k64 mxf4nvf4 + Flash (FAST)",
            "value": "2,839",
            "unit": "tok/s",
            "frac": 1.0,
        },
    ]
    bottom = table_card(
        d,
        y + 42,
        prefill_rows,
        ("CONTEXT", "PEAK"),
        h_row=184,
        label_min_w=326,
    )

    strip_bottom = highlights_strip(d, bottom + 64)
    assert strip_bottom < H - 250, f"Strip overlaps footer: {strip_bottom} vs {H - 250}"

    footer(
        d,
        [
            "Peak measured throughput on NVIDIA DGX Spark (GB10, sm_121a) · Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 · default FAST settings (co-drafter off).",
            "0 differing tokens/logits across M=1, 16, 32, 48, 64 (greedy & seeded). EXACT reference hashes unchanged (3e6fceddff6aade1 @ 32, b564c84f2ab56665 @ 512).",
        ],
        H,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.convert("RGB").save(out_path, optimize=True)
    print(out_path, img.size)


if __name__ == "__main__":
    out = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(REPO_ROOT, "benchmarks", "bare-v0.10.0-muse-glimmer-benchmark.png")
    )
    render(out)
