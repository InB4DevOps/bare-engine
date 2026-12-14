#!/usr/bin/env python3
"""Render the BARE decode and prefill benchmark charts from results.json.

  chart.py results.json ..   (writes the two PNGs next to benchmarks/)
"""
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets")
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


def header(img, d, title, subtitle_parts, tags, status, H):
    # watermark: the b icon, faint, with a cyan glow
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
    chip(d, M + wm.width + 20, 116, "sm_121a · ~16 MB Rust", mono_s, CYAN, (14, 34, 42), CYAN_DIM, pad=(20, 12), radius=6)
    right = "spark-01 · GB10"
    rf = font(MONO, 34, 400)
    rw = text_w(d, right, rf)
    d.text((W - M - rw, 142), right, font=rf, fill=DIM, anchor="lm")
    d.ellipse([W - M - rw - 34, 136, W - M - rw - 22, 148], fill=CYAN)

    d.text((M, 255), title, font=font(SANS, 116, 700), fill=FG)
    x = M
    sf = font(SANS, 42, 400)
    for text, strong in subtitle_parts:
        d.text((x, 420), text, font=font(SANS, 42, 500) if strong else sf, fill=FG if strong else DIM)
        x += text_w(d, text, font(SANS, 42, 500) if strong else sf)

    x = M
    tf = font(SANS, 34, 500)
    for label, kind in tags:
        if kind == "cyan":
            x = chip(d, x, 505, label, tf, CYAN, (14, 34, 42), CYAN_DIM, dot=CYAN) + 22
        elif kind == "green":
            x = chip(d, x, 505, label, tf, GREEN, GREEN_BG, (30, 90, 70), dot=GREEN) + 22
        else:
            x = chip(d, x, 505, label, tf, FG, (22, 26, 31), CARD_LINE, dot=DIM) + 22

    pf = font(MONO, 30, 700)
    end = chip(d, M, 612, "COMPLETED", pf, GREEN, GREEN_BG, (30, 90, 70), pad=(30, 14), radius=40)
    d.text((end + 30, 612 + 29), status, font=font(SANS, 38, 400), fill=FG, anchor="lm")


def footer(d, lines, H):
    y = H - 230
    ff = font(SANS, 34, 400)
    for line in lines:
        d.text((M, y), line, font=ff, fill=DIM)
        y += 46
    mf = font(MONO, 34, 400)
    d.text((M, H - 100), "github.com/thefullctx/bare-engine", font=mf, fill=FG)
    right = "1× NVIDIA DGX Spark · 128 GB Unified"
    d.text((W - M - text_w(d, right, mf), H - 100), right, font=mf, fill=DIM)


def table(d, top, rows, cols, H_row, value_max):
    """rows: list of dict(label, desc_parts, value, unit, right, right_unit, frac)."""
    card_bottom = top + 110 + H_row * len(rows) + 20
    d.rounded_rectangle([M - 10, top, W - M + 10, card_bottom], radius=26, fill=CARD, outline=CARD_LINE, width=2)
    hf = font(MONO, 30, 600)
    left, mid, right = cols
    d.text((M + 60, top + 58), left, font=hf, fill=DIM, anchor="lm")
    d.text((W - M - 420, top + 58), mid, font=hf, fill=DIM, anchor="rm")
    d.text((W - M - 60, top + 58), right, font=hf, fill=DIM, anchor="rm")
    d.line([(M - 10, top + 110), (W - M + 10, top + 110)], fill=CARD_LINE, width=2)
    y = top + 110
    lf = font(MONO, 34, 700)
    df = font(SANS, 38, 400)
    dbf = font(SANS, 38, 700)
    vf = font(SANS, 84, 700)
    uf = font(SANS, 40, 400)
    rf = font(SANS, 64, 700)
    for i, row in enumerate(rows):
        cy = y + 82
        w = chip(d, M + 60, cy - 36, row["label"], lf, FG, (24, 29, 35), CARD_LINE, pad=(30, 19), radius=10)
        x = w + 34
        for text, strong in row["desc"]:
            f = dbf if strong else df
            d.text((x, cy), text, font=f, fill=FG if strong else DIM, anchor="lm")
            x += text_w(d, text, f)
        # value + unit, right-aligned at the middle column
        unit_w = text_w(d, row["unit"], uf)
        vx = W - M - 420 - unit_w - 10
        d.text((vx, cy + 26), row["value"], font=vf, fill=CYAN, anchor="rs")
        d.text((W - M - 420, cy + 26), row["unit"], font=uf, fill=DIM, anchor="rs")
        ru = row.get("right_unit", "")
        ruw = text_w(d, ru, uf) + (10 if ru else 0)
        d.text((W - M - 60 - ruw, cy + 26), row["right"], font=rf, fill=FG, anchor="rs")
        if ru:
            d.text((W - M - 60, cy + 26), ru, font=uf, fill=DIM, anchor="rs")
        by = y + H_row - 58
        d.rounded_rectangle([M + 60, by, W - M - 60, by + 9], radius=5, fill=TRACK)
        fx = M + 60 + (W - 2 * M - 120) * max(0.0, min(1.0, row["frac"]))
        d.rounded_rectangle([M + 60, by, fx, by + 9], radius=5, fill=CYAN)
        y += H_row
        if i + 1 < len(rows):
            d.line([(M - 10, y), (W - M + 10, y)], fill=(30, 35, 42), width=2)
    return card_bottom


def decode_chart(res, out):
    rows = res["decode"]
    H = 900 + 200 * len(rows) + 380
    img = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(img)
    header(img, d, "Decode benchmark",
           [("Port 8080 · ", False), (res["model"], True), (" · DFlash2 (64K FP8 shortlist) + Top-8 W4A4 · v" + res["version"], False)],
           [("BARE Native CUDA", "cyan"), ("NVFP4 + FP8 + DFlash2", "plain"), ("Zero Python · PyTorch · Docker", "plain"), ("100% Lossless Verify", "green")],
           res["decode_status"], H)
    top = 730
    peak = max(r["tok_s"] for r in rows)
    table_rows = []
    for r in rows:
        desc = [(r["desc"], False)]
        if r.get("tok_step"):
            desc += [(" · ", False), (f'{r["tok_step"]:.2f}', True), (f' tok/step ({r["speedup"]:.2f}×)', False)]
        table_rows.append({
            "label": r["label"], "desc": desc, "value": f'{r["tok_s"]:.1f}', "unit": "tok/s",
            "right": r["right"], "right_unit": r["right_unit"], "frac": r["tok_s"] / peak,
        })
    table(d, top, table_rows, ("WORKLOAD", "THROUGHPUT", "ACCEPT / MODE"), 200, peak)
    footer(d, res["decode_footer"], H)
    img.convert("RGB").save(out, optimize=True)
    print(out, img.size)


def prefill_chart(res, out):
    rows = res["prefill"]
    H = 900 + 190 * len(rows) + 380
    img = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(img)
    header(img, d, "Prefill benchmark",
           [("Port 8080 · ", False), (res["model"], True), (" · 35B MoE (30 DeltaNet + 10 QSA · A3B) · v" + res["version"], False)],
           [("BARE Native CUDA", "cyan"), ("NVFP4 + FP8 + DFlash2", "plain"), ("Zero Python · PyTorch · Docker", "plain"), ("100% Lossless Verify", "green")],
           res["prefill_status"], H)
    top = 730
    peak = max(r["tok_s"] for r in rows)
    table_rows = [{
        "label": r["label"], "desc": [("TTFT ", False), (f'{r["ttft_s"]:.2f}s', True), (f' · {r["tokens"]:,} tokens', False)],
        "value": f'{r["tok_s"]:,.1f}', "unit": "tok/s", "right": f'{r["ttft_s"]:.2f}s', "right_unit": "",
        "frac": r["tok_s"] / peak,
    } for r in rows]
    table(d, top, table_rows, ("CONTEXT", "PREFILL", "TTFT"), 190, peak)
    footer(d, res["prefill_footer"], H)
    img.convert("RGB").save(out, optimize=True)
    print(out, img.size)


if __name__ == "__main__":
    res = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    decode_chart(res, os.path.join(out, "bare-qwen4-decode-benchmark.png"))
    prefill_chart(res, os.path.join(out, "bare-qwen4-prefill-benchmark.png"))
