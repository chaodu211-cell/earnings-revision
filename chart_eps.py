#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读 FactSet 周报图里的历年 EPS（「Bottom-Up EPS Estimates: Current & Historical」那页上面的柱状图）→ factset_cy_eps.csv

周报正文的远期市盈率只有一位小数，明年增速到年中才写；图上直接标着今年、明年的 EPS，精确到分，全年都有。
纯修正 2016-12 起由它算（realtime.py、analyze.py 共用 chain）。

读图：文字识别（RapidOCR，离线）后按横坐标把数字和「CY2026」配对。三道核对，任何一道不过都不采用这一期（那周退回正文口径，不猜）：
  1. 两种放大倍数读出的数完全一致；
  2. 年份连续，最后一个在周报年份到周报年份 + 2 之间（通常是明年，2017 年底画到后年）；
  3. 数字标签的高度和数值成一条直线（标签贴在柱顶），读错整数位会偏离。
CSV 里有三期是人工补的，数取自同一期 CY 折线图末端的标注：
  2018-10-19  柱状图整体印高（164.04 / 180.62，前后两周都是 161.6 / 178.1），折线图是 161.67 / 178.02
  2025-01-03  没有柱状图那一页，折线图是 239.33 / 274.05（2024、2025 年）
  2025-09-26  那一页贴错了图，没有柱状图，折线图是 267.65 / 303.82
用法：python3 chart_eps.py            # 解析 txt/*.chart.png 里还没进 CSV 的
依赖：rapidocr-onnxruntime（只在有新图要读时才加载；没装就退回正文口径，不影响页面生成）
"""
import csv, glob, os, re, sys
from datetime import date

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "factset_cy_eps.csv")
PAGE = re.compile(r"Bottom-up EPS Estimates: Current", re.I)
WIDTHS = (1840, 1500, 2200)     # 前两种一致就用；不一致再读第三种，三取二
# FactSet 自己也会印错（见上面 2018-10-19）：图单周变动 > 1.25% 而正文不到 0.5% → 这周不信图，当周就能判。
# 按印刷值跑，2016-12 以来只命中这一次，结果和人工订正差不到 0.01%
ODD_CHART, ODD_TEXT = 0.0125, 0.005
_ocr = None


def chart_png(doc):
    """从打开的周报 PDF 里取出历年 EPS 那张图（页面上靠上的大图），没有返回 None。"""
    import fitz
    for p in doc:
        if not PAGE.search(p.get_text()):
            continue
        ims = []
        for x in p.get_images(full=True):
            r = p.get_image_rects(x[0])
            if x[2] > 400 and x[3] > 300 and r:
                ims.append((r[0].y0, x[0]))
        if ims:
            q = fitz.Pixmap(doc, min(ims)[1])
            return (fitz.Pixmap(fitz.csRGB, q) if q.n != 3 else q).tobytes("png")
    return None


def _read(im, width):
    """一种放大倍数读一遍，返回 {年份: (数值, 标签中心高度)}。"""
    global _ocr
    from PIL import Image
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    a = np.array(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS))
    found, _ = _ocr(a)
    years, nums = {}, []
    for box, text, _score in found or []:
        t = text.replace(" ", "")
        x, y = float(np.mean([p[0] for p in box])), float(np.mean([p[1] for p in box]))
        m = re.fullmatch(r"CY(20\d\d)", t, re.I)
        if m:
            years[int(m.group(1))] = x
        elif re.fullmatch(r"\d{2,3}\.\d\d", t):
            nums.append((x, y, float(t)))
    if len(years) < 5:
        return {}
    xs = sorted(years.values())
    half = np.median(np.diff(xs)) / 3
    out = {}
    for cy, x in years.items():
        near = [(y, v) for nx, y, v in nums if abs(nx - x) < half]
        if len(near) == 1:
            out[cy] = (near[0][1], near[0][0] / width)
    return out


def check(vals, day):
    """年份连续、最后一年合理、标签高度与数值成直线。返回 None = 通过，否则是原因。"""
    ys = sorted(vals)
    if len(ys) < 8 or ys[-1] - ys[0] + 1 != len(ys):
        return f"年份不全 {ys}"
    if not day.year <= ys[-1] <= day.year + 2:
        return f"最后一年是 {ys[-1]}"
    v, h = np.array([vals[y][0] for y in ys]), np.array([vals[y][1] for y in ys])
    for _ in range(2):          # 稳健直线：先全体拟合，再去掉偏得最远的一个重拟合
        k = np.arange(len(v)) if _ == 0 else np.delete(np.arange(len(v)), bad)
        b, a = np.polyfit(h[k], v[k], 1)
        bad = int(np.argmax(np.abs(v - (a + b * h))))
    off = np.abs(v - (a + b * h)).max() / v.max()
    return None if b < 0 and off < 0.012 else f"数字和柱高对不上（{ys[bad]}：{v[bad]}，差 {100 * off:.1f}%）"


def read_chart(path, day):
    """返回 ({年份: EPS}, None) 或 (None, 原因)。"""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    good, why = [], "没读到"
    for w in WIDTHS:
        r = _read(im, w)
        e = check(r, day)
        if e:
            why = e
            continue
        v = {y: x[0] for y, x in r.items()}
        if any(v == g for g in good):
            return v, None
        good.append(v)
    return None, why if not good else "几种放大倍数读数不一致"


def load(path=OUT):
    """{周报日期: {年份: EPS}}"""
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            out.setdefault(r["date"], {})[int(r["cy"])] = float(r["eps"])
    return out


def save(d, path=OUT):
    """只存上一年起的几年：更早的是历史实际值，算修正用不到。"""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["date", "cy", "eps"])
        for day in sorted(d):
            for cy in sorted(d[day]):
                if cy >= int(day[:4]) - 1:
                    w.writerow([day, cy, f"{d[day][cy]:.2f}"])


def by_friday(charts=None):
    """{周五 Timestamp: {年份: EPS}}，落款日对到当周五（同 factset_weekly 的口径）。"""
    import pandas as pd
    out = {}
    for day, v in sorted((load() if charts is None else charts).items()):
        t = pd.Timestamp(day)
        out[t + pd.Timedelta(days=(4 - t.weekday()) % 7)] = v
    return out


def growth(charts=None):
    """{周五: 明年 EPS ÷ 今年 EPS − 1}；图上还没有明年那根柱子的周（1 月初）不给。"""
    return {t: v[t.year + 1] / v[t.year] - 1 for t, v in by_friday(charts).items() if t.year in v and t.year + 1 in v}


def step(t, now, then):
    """两期之间的纯修正（对数）：同样的年份、同样的权重（t 那天今明两年各剩多少），只有预测变了。"""
    rem = min(max((date(t.year, 12, 31) - t.date()).days / 365.0, 0.0), 1.0)
    w = {t.year: rem, t.year + 1: 1 - rem}
    ys = [y for y in w if y in now and y in then]
    a, b = sum(w[y] * now[y] for y in ys), sum(w[y] * then[y] for y in ys)
    return float(np.log(a / b)) if ys and a > 0 and b > 0 else None


def chain(text, roll, charts=None):
    """远期 EPS 序列：第一张图以前原样用正文口径（text），之后改由图上的 EPS 一期接一期往下推。
    每期 = 上一期 × exp(纯修正 + 时间滚动 roll)，所以减去同一个 roll 之后剩下的正好是图上算出的纯修正，没有市盈率四舍五入的误差。
    没有图、只有正文的周：按正文相对最近一周正文的变化接；下一张图仍从上一张图往下推，正文误差不累积。"""
    import pandas as pd
    c = by_friday(charts)
    grid = text.index if not c else pd.date_range(text.index.min(), max(text.index.max(), max(c)), freq="W-FRI")
    text, cum = text.reindex(grid), roll.reindex(grid).fillna(0).cumsum()
    out, prev, last_text = text.copy(), None, None      # prev = 最近一张图的周；last_text = 最近一周有正文的周
    for t in grid:
        if t in c:
            s = step(t, c[t], c[prev]) if prev is not None else None
            u = (np.log(text[t] / text[last_text]) - (cum[t] - cum[last_text])
                 if last_text is not None and pd.notna(text[t]) else None)
            if s is not None and u is not None and abs(s) > ODD_CHART and abs(u) < ODD_TEXT and last_text == prev:
                out[t] = out[prev] * text[t] / text[prev]       # 图上的数可疑：这周用正文，下一张图仍从 prev 接
            else:
                if s is not None:
                    out[t] = out[prev] * np.exp(s + cum[t] - cum[prev])
                if pd.notna(out[t]):        # 第一张图落在没有正文的周：等下一张再接
                    prev = t
        elif prev is not None and pd.notna(text[t]) and last_text is not None:
            out[t] = out[last_text] * text[t] / text[last_text]
        if pd.notna(text[t]) and pd.notna(out[t]):
            last_text = t
    return out


def main():
    d, n, bad = load(), 0, 0
    for p in sorted(glob.glob(os.path.join(BASE, "txt", "*.chart.png"))):
        day = os.path.basename(p)[:10]
        if day in d:
            continue
        try:
            v, why = read_chart(p, date.fromisoformat(day))
        except Exception as e:      # 识别库装不上、图坏了：这周退回正文口径，不挡页面
            v, why = None, f"{type(e).__name__}: {e}"
        if v:
            d[day] = v
            n += 1
        else:
            bad += 1
            print(f"CHART_FALLBACK {day} 读图没通过，这周用正文口径：{why}", file=sys.stderr)
    if n:
        save(d)
    print(f"读图：新增 {n} 期，未通过 {bad} 期，共 {len(d)} 期")


if __name__ == "__main__":
    main()
