#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
上修广度：近 90 天的盈利预期上修是集中在大市值公司，还是全市场都在上修（Yahoo 成分股快照，yahoo/YYYY-MM-DD.csv）。

口径和页面中图的纯修正一致：个股远期 EPS = 本财年 × w + 下一财年 × (1 − w)，w 按快照当天定、回看时不变，所以不含时间滚动。
  回看点（2026-12-25 起）：N 天前的 EPS 优先取仓库自己 N 天前那份快照里的「当前」预期（History），不用 Yahoo 的 NdaysAgo 字段——
  那些字段逐只冻结、常比名义天数旧（NVDA 的「90 天前」12-10 还停在 8 月财报前，12-11 才更新，全指数 90 天修正一天从 4.5% 掉到 2.9%）。
  没有合适快照、其间换了财年、或那天没这只股票的，才退回 Yahoo 字段。拆股自动换算。
  盈利额 = 股本 × 远期 EPS；修正 = Σ盈利额(今天) / Σ盈利额(N 天前) − 1
  双重股权合并成一家公司（GOOG→GOOGL、FOX→FOXA、NWS→NWSA）；Yahoo 两个代码给的市值都是全公司的，所以市值用 股本 × 股价
  「前 10 大」按市值；「上修前 5」按贡献的上修金额（股本 × 远期 EPS 的 N 天变化）
  行业排名、上修前 5 和按市值分组各算近 30 / 60 / 90 天三套（by），页面上切换；顶层同名字段 = 90 天那套

广度走势：每个点 = 截至那天的近 30 天（前 10 大 / 其余公司的修正、全部公司的净广度）。最早那份快照还能算出 60、30 天前那两段，
  之后每份快照添一个点（当天往前 30 天）。净广度 = 修正 > +0.5% 的公司占比 − < −0.5% 的占比（百分点）。
make_chart.py 调 breadth_data() 内嵌进页面；先采集再生成，合并 GitHub 历史与本地补抓。
单独跑：python3 breadth.py  → 打印最新一份的摘要
"""
import json, os
from datetime import date

import numpy as np
import pandas as pd
from snapshot_store import snapshot_paths

BASE = os.path.dirname(os.path.abspath(__file__))
SECTORS = os.environ.get("REV_SECTORS") or os.path.join(os.path.dirname(BASE), "sectors.json")
CO = {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA"}
LAGS = ("current", "30daysAgo", "60daysAgo", "90daysAgo")
SIZE = [(1, 10, "前 10"), (11, 50, "11–50"), (51, 100, "51–100"), (101, 250, "101–250"), (251, 9999, "251 以后")]
MAG7 = ("AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA")   # 按市值分组前另列一行，和「前 10」重叠


LAG_TOL = {7: 2, 30: 3, 60: 3, 90: 3}   # 自有快照离「N 天前」最多差几天
EPS = [f"{p}_{x}" for p in ("0y", "+1y") for x in ("current", "7daysAgo", "30daysAgo", "60daysAgo", "90daysAgo")]
SPLITS = [1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50]
SPLITS += [1 / k for k in SPLITS]


class History:
    """按日期顺序喂快照，用自己存的旧快照代替 Yahoo 的 7 / 30 / 60 / 90 天前字段。"""

    def __init__(self):
        self.ends = {}      # 每只股票见过的最晚本财年结束日
        self.snaps = []     # [(日期, 每只的 0y / +1y 当前 EPS 和财年结束日)]，EPS 随拆股换算到最新口径
        self.prev = None    # 上一份快照的 EPS 各字段和股本
        self.lagging = {}   # 已拆股、股本字段还没跟上的：{股票: (拆股倍数, 拆股前股本)}
        self.source = {}    # 最近一份：{N: 用自有快照的股票占比}

    def _split(self, cur):
        """两份快照之间 EPS 全部字段同比例缩放、比例又是常见拆股倍数 → 拆股。返回 {股票: 倍数}。"""
        out = {}
        if self.prev is None:
            return out
        q = (self.prev[EPS].reindex(cur.index) / cur[EPS]).replace([np.inf, -np.inf], np.nan)
        q = q[self.prev.end.reindex(cur.index) == cur.end]
        med = q.median(axis=1)
        for t in q.index[(med > 1.4) | (med < 0.7)]:
            v = q.loc[t].dropna()
            k = min(SPLITS, key=lambda x: abs(np.log(x / med[t])) if med[t] > 0 else np.inf)
            if len(v) >= 8 and abs(med[t] / k - 1) < 0.02 and ((v / k - 1).abs() < 0.03).mean() >= 0.8:
                out[t] = k
        return out

    def apply(self, day, d, end):
        """把 d 里的 NdaysAgo 列换成自有快照的值，并记下这份快照。d 会被改写。"""
        cur = d.set_index("ticker")[EPS + ["shares"]].astype(float)
        cur["end"] = end.dt.strftime("%Y-%m-%d").values
        cur = cur[~cur.index.duplicated()]
        for t, k in self._split(cur).items():
            for _, s in self.snaps:
                if t in s.index:
                    s.loc[t, ["0y_current", "+1y_current"]] /= k
            self.lagging[t] = (k, self.prev.shares[t])
        for t, (k, old) in list(self.lagging.items()):   # EPS 先调、股本晚一天调（SNDK 2026-11-20）
            now = cur.shares.get(t, np.nan)
            if pd.notna(now) and abs(np.log(now / old)) < abs(np.log(now / (old * k))):
                m = d.ticker == t
                d["shares"] = d.shares.astype(float)
                d.loc[m, "shares"] *= k
                d["price"] = d.price.astype(float)
                d.loc[m, "price"] /= k
            else:
                del self.lagging[t]
        self.source = {}
        for n, tol in LAG_TOL.items():
            near = [(abs((day - x).days - n), x, s) for x, s in self.snaps if abs((day - x).days - n) <= tol]
            if not near:
                d[f"own{n}"] = 0.0
                self.source[n] = 0.0
                continue
            s = min(near, key=lambda r: r[:2])[2].reindex(d.ticker)
            ok = (s.end.values == end.dt.strftime("%Y-%m-%d").values) & s["0y_current"].notna().values & s["+1y_current"].notna().values
            for p in ("0y", "+1y"):
                d[f"{p}_{n}daysAgo"] = np.where(ok, s[f"{p}_current"].values, d[f"{p}_{n}daysAgo"])
            d[f"own{n}"] = ok.astype(float)
            self.source[n] = float(ok.mean())
        self.snaps.append((day, cur[["0y_current", "+1y_current", "end"]].copy()))
        self.prev = cur


def _load(path, hist=None, own=True):
    """读一份快照，过滤掉非美元的，算每只股票本财年的剩余权重 w。
    hist：History，按日期顺序喂；传进来就纠正倒退的「本财年结束日」标签、把回看列换成自有快照的值，并记下这一份。
    （Yahoo 偶尔把本财年结束日标回上一年、数值却已是新财年的：MU 10-02 标 2027-08-31，10-03 标 2026-08-31、EPS 不变，
      按旧标签算权重 = 0，远期 EPS 一天跳 14%。结束日只会往后走，所以取见过的最晚那个。）"""
    day = date.fromisoformat(os.path.basename(path)[:10])
    d = pd.read_csv(path)
    d = d[(d.currency == "USD") & (d.eps_ccy.isna() | (d.eps_ccy == "USD")) & d.shares.notna() & d.price.notna()].copy()
    end = pd.to_datetime(d["0y_end"])
    if hist is not None:
        prev = pd.to_datetime(d.ticker.map(hist.ends))
        end = end.where(prev.isna() | (end >= prev), prev)
        if not own:
            return day, d, ((end - pd.Timestamp(day)).dt.days / 365).clip(0, 1)
        hist.ends.update({t: str(e)[:10] for t, e in zip(d.ticker, end) if pd.notna(e)})
        for p in ("0y", "+1y"):
            for lag in ("7daysAgo", "30daysAgo", "60daysAgo", "90daysAgo"):
                d[f"{p}_{lag}"] = d[f"{p}_{lag}"].astype(float)
        hist.apply(day, d, end)
    w = ((end - pd.Timestamp(day)).dt.days / 365).clip(0, 1)
    return day, d, w


def index_7d():
    """每份快照的全指数 7 天纯修正（对数，Σ股本×远期EPS 今天 vs 7 天前，权重固定）：{快照日 Timestamp: 值}。
    realtime.guard 用它当场判断 FactSet 单周大幅变动是真是假。"""
    hist, out = History(), {}
    for path in snapshot_paths(BASE):
        try:
            day, d, w = _load(path, hist)
        except Exception:
            continue
        e1 = d.shares * (w * d["0y_current"] + (1 - w) * d["+1y_current"])
        e0 = d.shares * (w * d["0y_7daysAgo"] + (1 - w) * d["+1y_7daysAgo"])
        m = e1.notna() & e0.notna()
        if m.sum() >= 400 and e0[m].sum() > 0:
            out[pd.Timestamp(day)] = float(np.log(e1[m].sum() / e0[m].sum()))
    return out


def companies(path, hist=None, own=True):
    """一份快照 → 每家公司一行：市值、各回看点的盈利额、行业、市值排名（财年标签纠正、回看点来源见 _load / History）。"""
    day, d, w = _load(path, hist, own)   # own=False：对照用，回看点保留 Yahoo 原字段，不记入 hist
    cols = []
    for lag in LAGS:
        d[f"E_{lag}"] = d.shares * (w * d[f"0y_{lag}"] + (1 - w) * d[f"+1y_{lag}"])
        cols.append(f"E_{lag}")
    d = d.dropna(subset=cols)
    d["cap"] = d.shares * d.price
    d["co"] = d.ticker.replace(CO)
    g = d.groupby("co")[["cap"] + cols].sum().reset_index()
    for c in ("own30", "own90"):   # 回看点来自自有快照（1）还是 Yahoo 字段（0）
        if c in d:
            g[c] = g.co.map(d.groupby("co")[c].min())
    sec = json.load(open(SECTORS)) if os.path.exists(SECTORS) else {}
    g["sector"] = g.co.map(sec).fillna("")
    g = g.sort_values("cap", ascending=False).reset_index(drop=True)
    g["rank"] = np.arange(1, len(g) + 1)
    g["dE"] = g.E_current - g.E_90daysAgo
    g["rev"] = np.where(g.E_90daysAgo > 0, g.E_current / g.E_90daysAgo - 1, np.nan)
    return day, g


def _rev(g, m, a="E_90daysAgo", b="E_current"):
    base = g.loc[m, a].sum()
    return float((g.loc[m, b].sum() - base) / base) if base > 0 else None


def _p(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(100 * float(v), 2)


def horizon(g, n):
    """近 n 天（n = 30 / 60 / 90）：行业排名、上修前 5（净下修时列下修前 5）、按市值分组。权重、修正都以 n 天前的盈利额为基。"""
    p, a = _p, f"E_{n}daysAgo"
    dE = g.E_current - g[a]
    rev = pd.Series(np.where(g[a] > 0, g.E_current / g[a] - 1, np.nan), index=g.index)
    tot = dE.sum()
    up = tot > 0
    lead = dE.sort_values(ascending=not up).head(5).index
    out = {"lead_dir": "上修" if up else "下修",
           "lead": [{"co": g.co[i], "rank": int(g["rank"][i]), "sector": g.sector[i], "rev": p(rev[i]), "share": p(dE[i] / tot) if tot else None}
                    for i in lead],
           "lead5_share": p(dE[lead].sum() / tot) if tot else None, "size": []}
    groups = [("Mag 7", g.co.isin(MAG7))] + [(name, g["rank"].between(lo, hi)) for lo, hi, name in SIZE]
    for name, m in groups:
        rr = rev[m].dropna()
        out["size"].append({"name": name, "w": p(g.loc[m, a].sum() / g[a].sum()), "rev": p(_rev(g, m, a)),
                            "med": p(rr.median()), "up": p((rr > 0.01).mean()), "share": p(dE[m].sum() / tot) if tot else None,
                            **({"n": int(m.sum())} if name == "Mag 7" else {})})
    sectors = [{"name": name, "n": len(members), "rev": _rev(g, members, a)}
               for name, members in g.groupby("sector").groups.items() if name]
    sectors.sort(key=lambda row: row["rev"] if row["rev"] is not None else -np.inf, reverse=True)
    for row in sectors:
        row["rev"] = p(row["rev"])
    out["sectors"] = sectors
    return out


def summarize(day, g):
    p = _p
    tot, top = g.dE.sum(), g["rank"] <= 10
    r = g.rev.dropna()
    out = {"date": str(day), "n": int(len(g)),
           "all": p(_rev(g, g["rank"] > 0)), "top10": p(_rev(g, top)), "rest": p(_rev(g, ~top)),
           "w10": p(g.loc[top, "E_90daysAgo"].sum() / g.E_90daysAgo.sum()),
           "share10": p(g.loc[top, "dE"].sum() / tot) if tot > 0 else None,
           "up": p((r > 0.01).mean()), "dn": p((r < -0.01).mean()), "med": p(r.median()),
           "top10_names": list(g.loc[top, "co"])}
    out["by"] = {str(n): horizon(g, n) for n in (30, 60, 90)}
    out.update(out["by"]["90"])   # 顶层沿用 90 天口径，给读页面数据的每日任务用
    out["win"] = []
    for a, b, name in (("E_90daysAgo", "E_60daysAgo", "90→60 天前"), ("E_60daysAgo", "E_30daysAgo", "60→30 天前"),
                       ("E_30daysAgo", "E_current", "近 30 天")):
        rr = (g[b] / g[a] - 1)[~top & (g[a] > 0)]
        out["win"].append({"name": name, "all": p(_rev(g, g["rank"] > 0, a, b)), "top10": p(_rev(g, top, a, b)),
                           "rest": p(_rev(g, ~top, a, b)), "net": p((rr > 0.005).mean() - (rr < -0.005).mean())})
    return out


def window(day, g, a, b, back):
    """一段 30 天：从 a 到 b 两个回看点。back = b 离快照日几天，点的日期 = 快照日 − back。"""
    p = lambda v: None if v is None else round(100 * float(v), 2)
    top = g["rank"] <= 10
    rr = (g[b] / g[a] - 1)[g[a] > 0]
    return {"date": str(pd.Timestamp(day) - pd.Timedelta(days=back))[:10],
            "top10": p(_rev(g, top, a, b)), "rest": p(_rev(g, ~top, a, b)),
            "net": p((rr > 0.005).mean() - (rr < -0.005).mean())}


def breadth_data():
    """全部快照 → {"trend": 广度走势各点, "daily": 每天的全指数 90 天纯修正, "latest": 最新一份的明细}；没有快照返回 None。"""
    paths = snapshot_paths(BASE)
    trend, daily, latest, hist = [], [], None, History()
    for path in paths:
        try:
            day, g = companies(path, hist)
            s = summarize(day, g)
            s["own"] = {str(n): _p(v) for n, v in hist.source.items()}   # 各回看点用自有快照的股票占比（%）
        except Exception as e:  # 个别快照坏了不影响页面
            print(f"breadth: 跳过 {os.path.basename(path)}：{e}")
            continue
        if not trend:  # 最早那份：补上 90→60、60→30 天前两段
            trend += [window(day, g, "E_90daysAgo", "E_60daysAgo", 60), window(day, g, "E_60daysAgo", "E_30daysAgo", 30)]
        trend.append(window(day, g, "E_30daysAgo", "E_current", 0))
        daily.append({"date": s["date"], "rev90": s["all"]})
        latest = s
    # daily：每份快照的全指数 90 天（≈13 周）纯修正——FactSet 周报停刊（每年 8 月中下旬两周、感恩节、年末等）或待核实时页面用它补
    return {"trend": trend, "daily": daily, "latest": latest} if latest else None


if __name__ == "__main__":
    b = breadth_data()
    print(json.dumps(b["latest"], ensure_ascii=False, indent=1))
