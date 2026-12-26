#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
财报季灯（2026-12-26）：按月的顶底预警。每个月亮或灭，每个财报月一结束就能定下后面三个月。

财报月 = 1、4、7、10 月（多数公司在这几个月公布上一季财报）。依据是两条已发表的规律，方向写死，不看纳指回测：
  财报公布溢价  财报月大盘的平均收益更高
  财报季外推    投资者把最近几个财报季的好坏外推到下一个。过去四个财报月涨得越多，下一个财报月越容易落空（反转）；
                其余月份则顺着走（延续）。Guo, Earnings Extrapolation and Predictable Stock Market Returns, RFS 38(6), 2025

算法（只用标普500 月末收盘 sp500_monthly.csv，1927-12 起，不含分红）：
  x     最近四个已结束的财报月，标普当月涨跌幅之和
  z     （x − 到上月为止的历史均值）÷ 到上月为止的历史标准差
  预测  财报月 = a + b·z（b < 0），其他月 = a + b·z（b > 0）。四个系数只用标普 1932-01～2006-12 回归一次，之后写死
  亮灯  预测高于那 75 年的平均月收益；否则灭灯。换算成门槛：财报月 z < 0.40 亮，其他月 z > 0.16 亮

x 只在财报月结束时变，所以 1、4、7、10 月底一过，后面三个月（含下一个财报月）的灯就定了，之后不会再改。
strategy- 有同名的可选规则，默认不响应：策略已经空仓、当月灯又是灭的，就把空仓换成做空纳指；灯亮或本来有仓位时不动。

用法：python3 season.py         重新拟合一遍系数、打印两段样本的亮灭对比和近几个月的灯
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
NEWSY, LAGS, MIN = (1, 4, 7, 10), 4, 24
FIT = ("1932-01", "2006-12")
# fit() 的结果，写死：{是不是财报月: (截距, 每 1 个标准差)}，月收益；MEAN 是同期平均月收益
COEF = {True: (0.011787, -0.011526), False: (0.004868, 0.013905)}
MEAN = 0.007121


def closes(daily=None):
    """标普月末收盘：仓库里的历史 + daily（日收盘）里更晚的、已经结束的月份。
    最后一个收盘日的下一个工作日已在下个月，才算这个月结束（月底最后一天休市的，晚一个交易日才认）。"""
    s = pd.read_csv(os.path.join(BASE, "sp500_monthly.csv"), index_col=0)["close"]
    s.index = pd.PeriodIndex(s.index, freq="M")
    if daily is None or not len(daily):
        return s
    d = daily.dropna()
    ends = (d.index[-1] + pd.offsets.BDay(1)).to_period("M")       # 这个月以前的都结束了
    for p, v in d.groupby(d.index.to_period("M")).last().round(2).items():
        if p == s.index[-1] + 1 and p < ends:                       # 一个月接一个月，中间缺了就停
            s.loc[p] = v
    return s


def features(close):
    """逐月 newsy（财报月）、r（当月涨跌）、x、z。z 只用到上月为止的数据；往后多排到下一个财报月，因为到那时 x 都不变。"""
    r = close.pct_change().dropna()
    x = r[r.index.month.isin(NEWSY)].rolling(LAGS).sum()
    end = r.index[-1] + 1
    while end.month not in NEWSY:
        end += 1
    months = pd.period_range(r.index[0], end, freq="M")
    x = x.reindex(months).ffill()
    z = (x - x.expanding(MIN).mean()) / x.expanding(MIN).std()
    return pd.DataFrame({"newsy": months.month.isin(NEWSY), "r": r.reindex(months), "x": x.shift(1), "z": z.shift(1)}, index=months)


def fit(f, start=FIT[0], end=FIT[1]):
    d = f.loc[start:end].dropna()
    coef = {}
    for k, g in d.groupby("newsy"):
        X = np.column_stack([np.ones(len(g)), g.z])
        coef[bool(k)] = tuple(np.linalg.lstsq(X, g.r.to_numpy(float), rcond=None)[0])
    return coef, float(d.r.mean())


def judge(f, coef=None, mean=None):
    coef, mean = coef or COEF, MEAN if mean is None else mean
    a = np.where(f.newsy, coef[True][0], coef[False][0])
    b = np.where(f.newsy, coef[True][1], coef[False][1])
    f["forecast"] = a + b * f.z
    f["on"] = (f.forecast > mean).where(f.z.notna())
    return f


def table(daily=None):
    """逐月读数，最后一行是已经能定下来的最远一个月。"""
    return judge(features(closes(daily)))


def ann(r, m):
    """日对数收益 r 里属于 m 的那些天，折成年化（%，取整）。"""
    v = r[m.reindex(r.index).fillna(False).astype(bool)]
    return round(100 * float(np.exp(v.mean() * 252) - 1)) if len(v) else None


def page_data(daily, px=None, start="2005-01", since="2007-01"):
    """页面和 strategy- 用。rows：[月份, 亮 1 / 灭 0, 预测月收益 %, 最近四个财报月合计 %, z]，一直到已经定下来的最远一个月。
    now：最新收盘的下一个交易日在哪个月（灯按月看）；stat：since 以来（系数没见过的年份）亮灯月、灭灯月里 px 的年化。"""
    f = table(daily).loc[start:]
    rows = [[str(m), int(bool(r.on)), round(100 * r.forecast, 2), round(100 * r.x, 1), round(r.z, 2)] for m, r in f.iterrows()]
    out = {"rows": rows, "now": f"{daily.dropna().index[-1] + pd.offsets.BDay(1):%Y-%m}", "mean": round(100 * MEAN, 2)}
    if px is not None:
        r = np.log(px.dropna()).diff().dropna()
        r = r[r.index >= pd.Period(since, "M").start_time]
        on = pd.Series(f.on.astype(bool).reindex(r.index.to_period("M")).to_numpy(), r.index)
        out["stat"] = {"since": f"{r.index[0]:%Y-%m}", "on": ann(r, on == True), "off": ann(r, on == False),   # noqa: E712（没有灯的月份两边都不算）
                       "days_on": int((on == True).sum()), "days_off": int((on == False).sum())}               # noqa: E712
    return out


if __name__ == "__main__":
    f = features(closes())
    coef, mean = fit(f)
    print("重新拟合（标普 1932-01～2006-12）", {("财报月" if k else "其他月"): tuple(round(v, 6) for v in c) for k, c in coef.items()}, "平均月收益", round(mean, 6))
    f = judge(f)
    d = f.dropna(subset=["r", "on"])
    for a, b, tag in (("1932-01", "2006-12", "拟合用过"), ("2007-01", "2099-12", "没见过")):
        g = d.loc[a:b]
        on, off = g.r[g.on.astype(bool)], g.r[~g.on.astype(bool)]
        print(f"标普 {g.index[0]}～{g.index[-1]}（{tag}）  亮 {len(on)} 个月，平均 {100 * on.mean():+.2f}%；灭 {len(off)} 个月，平均 {100 * off.mean():+.2f}%")
    for m, r in f.iloc[-6:].iterrows():
        print(m, "亮" if r.on else "灭", f"预测 {100 * r.forecast:+.2f}%  四个财报月合计 {100 * r.x:+.1f}%  z {r.z:+.2f}")
