#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
两盏灯（2026-12-26）：实时口径、二阶导固定 8 周，读数和页面一样先取两位小数再判断。

  加速灯  纯修正 > 0 且二阶导 > 0。strategy- 的可选规则：亮灯时把常态 3 倍加到 4 倍（那边按同一规则自己算；Exeter、Exeter-River 2026-12-27 起不用）
  见顶灯  纯修正 > 0、二阶导 ≤ −0.5，且纳指100 收盘离一年高点不到 5%。只提示，不交易

每个交易日用落款日早于当天的最近一期周报（周五的周报，下一个交易日起生效）；
那周没有新读数时沿用上一次的，最多往回 5 周，周报停更更久两盏灯都熄（和 strategy- 的 REVISION_ACCEL_CARRY 一致）。
"""
import numpy as np
import pandas as pd

CARRY, TOP_A8, NEAR = 5, -0.5, 0.05


def readings(days, weekly):
    """每个交易日能看到的 (x13, a8, 周报日)。weekly：[(周五, x13, a8)]，百分数、两位小数、可空，按日期升序。"""
    x = pd.DataFrame(weekly, columns=["w", "x13", "a8"]).set_index("w").astype(float)
    last = x.index[-1]
    x = x.reindex(x.index.union(pd.date_range(last, max(last, days[-1]), freq="W-FRI"))).ffill(limit=CARRY)     # 最新一期之后没有周报的周也算进 5 周
    k = x.index.searchsorted(days, side="left") - 1         # 严格早于当天
    out = x.iloc[np.maximum(k, 0)].set_axis(days)
    w = x.index[np.maximum(k, 0)]
    out["report"] = w.where(w <= last, last)
    out.loc[k < 0, ["x13", "a8"]] = np.nan
    return out


def judge(d):
    """d 要有 x13、a8、off_high（离一年高点，0 = 就在高点）。空值一律不亮。"""
    d["accel"] = (d.x13 > 0) & (d.a8 > 0)
    d["top"] = (d.x13 > 0) & (d.a8 <= TOP_A8) & (d.off_high > -NEAR)
    return d


def states(px, weekly):
    d = readings(px.index, weekly)
    d["off_high"] = px / px.rolling(252, min_periods=200).max() - 1
    return judge(d)


def segments(s):
    """连续亮灯的交易日区间 [[起, 止], ...]。"""
    out = []
    for i, (t, v) in enumerate(s.items()):
        if v and i and s.iloc[i - 1]:
            out[-1][1] = t
        elif v:
            out.append([t, t])
    return [[f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"] for a, b in out]


def page_data(px, weekly):
    """页面用。now：按最新一期周报和最新收盘判断，也就是下一个交易日的状态；accel / top：历史亮灯区间；
    stat：亮灯日的纳指100 年化（当天收盘到下一个收盘），加速灯对比其余日子，见顶灯对比其他离高点不到 5% 的日子。"""
    px = px.dropna()
    d = states(px[px.index > weekly[0][0] - pd.Timedelta(days=400)], weekly)
    d = d[d.index > weekly[0][0]]
    nxt = np.log(px).diff().shift(-1).reindex(d.index)
    seen = d.x13.notna() & d.a8.notna() & nxt.notna()

    def ann(m):
        m = m & seen
        return round(100 * float(np.exp(nxt[m].mean() * 252) - 1)) if m.any() else None
    near = d.off_high > -NEAR
    cur = readings(pd.DatetimeIndex([max(d.index[-1], weekly[-1][0]) + pd.Timedelta(days=1)]), weekly)
    cur["off_high"] = d.off_high.iloc[-1]
    cur = judge(cur).iloc[0]
    num = lambda v, k: None if pd.isna(v) else round(float(v), k)
    return {"now": {"close": f"{d.index[-1]:%Y-%m-%d}", "report": f"{cur.report:%Y-%m-%d}", "x13": num(cur.x13, 2), "a8": num(cur.a8, 2),
                    "off_high": num(100 * cur.off_high, 1), "accel": bool(cur.accel), "top": bool(cur.top)},
            "rule": {"top_a8": TOP_A8, "near": round(100 * NEAR)},
            "accel": segments(d.accel), "top": segments(d.top),
            "stat": {"accel": {"days": int((d.accel & seen).sum()), "ann": ann(d.accel), "vs": ann(~d.accel)},
                     "top": {"days": int((d.top & seen).sum()), "ann": ann(d.top), "vs": ann(near & ~d.top)}}}
