#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
盈利预期修正周期 × 标普500 表现（FactSet 周报，2011-04 起）

信号（每周，周报周五发布、数据截至周四收盘；按周五收盘进出）：
  r13   远期 12 个月 EPS 13 周对数变化（含「时间往前滚」的机械增长）。2016-12 起由周报图上的今明两年 EPS 推（chart_eps.chain），
        之前是正文的 收盘价 ÷ 远期市盈率；eps 列始终是正文口径，只作显示
  x13   纯修正（2026-10-04 起页面主线）：r13 减去「预测一个数都不改时，远期 EPS 随时间往前滚自然涨的部分」（time_roll），
        用周报里截至当周已记录的明年 EPS 预期增速估计（next_growth），不向历史回填；当前记录的13周纯修正从2016-12起。
        有图的周，两边用的是同一个 time_roll，减完剩下的就是「同样年份、同样权重，只有预测变了」的幅度（chart_eps.step）
  x13_excess  原来的「超额修正」：r13 减去它此前 3 年（156 周）的均值（baseline），2013-07 起（不回填）；
        这个均值里除了时间滚动还混着过去 3 年的平均修正，上修多的年份会把它抬高（2026-09 达 4%），留作对照
  r4    4 周变化，同理 x4（纯修正）
对照：p13 = 标普 13 周价格动量

输出：_analysis.json（数字），终端打印摘要
用法：python3 analyze.py
"""
import json, os, sys, time
import numpy as np
import pandas as pd

import chart_eps

BASE = os.path.dirname(os.path.abspath(__file__))


def drop_partial(df):
    """美股收盘（美东 16:15）前，Yahoo 会把当天盘中价当一根日线给出来——不用它。"""
    now = pd.Timestamp.now(tz="America/New_York")
    if now.hour * 60 + now.minute < 16 * 60 + 15:
        df = df[df.index < now.normalize().tz_localize(None)]
    return df


def spx():
    path = os.path.join(BASE, "_spx.csv")
    # 缓存 3 小时内有效（按文件修改时间的秒数比，避免时区换算出错）。
    # REV_FORCE_FETCH=1（GitHub Actions）时不看缓存新旧、每次重下；下载失败才退回缓存。
    fresh = (os.path.exists(path) and time.time() - os.path.getmtime(path) < 3 * 3600
             and not os.environ.get("REV_FORCE_FETCH"))
    if not fresh:
        try:
            import yfinance as yf
            h = yf.Ticker("^GSPC").history(start="2008-01-01", auto_adjust=False)
            if len(h) < 2000:  # 被限流时 yfinance 常返回空表而不报错，不能拿它覆盖缓存
                raise RuntimeError(f"只拿到 {len(h)} 行")
            h["Close"].tz_localize(None).rename("close").to_csv(path)
        except Exception as e:
            if not os.path.exists(path):
                raise
            print(f"PRICE_FALLBACK ^GSPC 下载失败，改用缓存 _spx.csv：{e}", file=sys.stderr)
    s = pd.read_csv(path, index_col=0, parse_dates=True)["close"]
    return drop_partial(s)


def nw_t(y, X, lag):
    """OLS + Newey-West t 值（重叠收益要用）。"""
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1)
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))


def baseline(r):
    """r 此前 3 年（156 周，至少 104 周）的均值，不含当周；攒不够 104 周时留空。
    2026-12-15 取消向 2011-07 ~ 2013-07 回填第一个均值（那是事后值，当时并不知道），超额修正从 2013-07 起。"""
    return r.rolling(156, min_periods=104).mean().shift(1)


G_START = pd.Timestamp("2016-01-01")  # 不沿用2011—2014零星旧值跨越2015缺失期；2016首条记录以前留空


def next_growth(index):
    """截至当周已记录的明年全年EPS预期增速；周报映射到当周五后可用。
    2026-12-26 起，有图以后（2016-12-16 起）用图上今明两年 EPS 之比，全年都有；没有图的周沿用上一张。之前用正文。

    2026-10-19取消向年初回填，避免历史计算包含当时尚未记录到的信息。
    缺报及跨年只沿用最近已有记录；首条合格记录之前留空。跨年沿用仍是
    时间滚动扣除的近似，不代表预测目标年度未变。返回(g, 回填标志)，后者
    保留兼容接口、恒为False；实时和清洗口径共同遵守这条增长率规则。
    """
    d = pd.read_csv(os.path.join(BASE, "factset_weekly.csv"), parse_dates=["date"])[["date", "g_next"]].dropna()
    d = d.loc[d.date.ge(G_START)].sort_values("date", kind="stable")
    d["date"] = d.date + pd.to_timedelta((4 - d.date.dt.weekday) % 7, unit="D")  # 周四出的算到当周五
    s = d.drop_duplicates("date", keep="last").set_index("date").g_next / 100
    c = pd.Series(chart_eps.growth(), dtype=float)
    if len(c):      # 有图之后不再混用正文的增速（口径是盈利总额，不是每股），否则缺图的周会来回跳
        s = pd.concat([s[s.index < c.index.min()], c])
    # 并集保留查询索引未覆盖的已有记录；只向后续日期传播，不使用bfill。
    g = s.reindex(s.index.union(index)).ffill().reindex(index)
    g.name = None
    g[index < G_START] = np.nan
    return g, pd.Series(False, index=index, dtype=bool)


def time_roll(index, g):
    """预测不动时，远期 EPS 每周随时间自然涨多少（对数）。
    远期 12 个月 EPS ≈ 今年 × 今年剩余比例 + 明年 × (1 − 剩余比例) = 今年 × (1 + (1 − 剩余比例) × g)，g = 明年增速；
    时间往后走一周，权重从今年挪一点到明年。跨年那周：旧年走到年底（= 旧的明年），新年从头开始。
    （FactSet 按每家公司自己的财年加权，这里用日历年近似；拿周报季末「全年 EPS 改了多少」核对，误差 ≤ 0.5 个百分点）"""
    rem = pd.Series((pd.to_datetime(index.year.astype(str) + "-12-31") - index).days / 365.0, index).clip(0, 1).values
    gv, yr = g.values, index.year.values
    out = np.full(len(index), np.nan)
    for k in range(1, len(index)):
        if yr[k] == yr[k - 1]:
            out[k] = np.log1p((1 - rem[k]) * gv[k]) - np.log1p((1 - rem[k - 1]) * gv[k])
        else:
            out[k] = np.log1p(gv[k - 1]) - np.log1p((1 - rem[k - 1]) * gv[k - 1]) + np.log1p((1 - rem[k]) * gv[k])
    return pd.Series(out, index)


def load():
    d = pd.read_csv(os.path.join(BASE, "factset_weekly.csv"), parse_dates=["date"]).set_index("date")
    d = d[d.fwd_eps_clean.notna()]
    # 周频网格（周五），缺的周（节假日没出周报）最多线性补 3 周
    grid = pd.date_range(d.index.min() - pd.Timedelta(days=d.index.min().weekday() - 4), max([d.index.max(), *chart_eps.by_friday()]), freq="W-FRI")
    eps = d.fwd_eps_clean.copy()
    eps.index = eps.index + pd.to_timedelta((4 - eps.index.weekday) % 7, unit="D")  # 周四出的算到当周五
    eps = eps[~eps.index.duplicated(keep="last")].reindex(grid)
    chained = chart_eps.chain(eps, time_roll(grid, next_growth(grid)[0])).interpolate(limit=3, limit_area="inside")   # 2016-12 起由图上的 EPS 推
    eps = eps.reindex(grid).interpolate(limit=3, limit_area="inside")                # 正文口径，只作显示
    px = spx().reindex(pd.date_range("2008-01-01", grid.max() + pd.Timedelta(days=200))).ffill()
    w = pd.DataFrame({"eps": eps, "px": px.reindex(grid)})
    w["guide_pos_share"] = (d.guide_pos / (d.guide_pos + d.guide_neg)).reindex(w.index, method="ffill", limit=2)
    le, lp = np.log(chained), np.log(w.px)
    w["r4"], w["r13"] = le.diff(4), le.diff(13)
    w["g_next"], w["g_next_la"] = next_growth(w.index)
    roll = time_roll(w.index, w.g_next)
    w["roll13"], w["roll4"] = roll.rolling(13).sum(), roll.rolling(4).sum()
    w["x13"] = w.r13 - w.roll13            # 纯修正
    w["x4"] = w.r4 - w.roll4
    w["x13_excess"] = w.r13 - baseline(w.r13)   # 原来的超额修正，留作对照
    w["p13"] = lp.diff(13)
    pxf = px.reindex(grid)
    for h in (4, 13, 26):
        fut = px.reindex(grid + pd.Timedelta(weeks=h)).values
        w[f"f{h}"] = np.log(fut / pxf.values)
    w.loc[w.index + pd.Timedelta(weeks=26) > px.dropna().index.max(), "f26"] = np.nan
    w.loc[w.index + pd.Timedelta(weeks=13) > px.dropna().index.max(), "f13"] = np.nan
    w.loc[w.index + pd.Timedelta(weeks=4) > px.dropna().index.max(), "f4"] = np.nan
    return w


def main():
    w = load()
    res = {"span": [str(w.index.min().date()), str(w.index.max().date())], "weeks": int(w.eps.notna().sum())}

    # 1) 预测回归：未来 h 周收益 ~ 信号（单变量 / 加价格动量）
    reg = {}
    for sig in ("r4", "r13", "x4", "x13", "p13", "guide_pos_share"):
        for h in (4, 13, 26):
            s = w[[sig, f"f{h}"]].dropna()
            if len(s) < 100:
                continue
            z = (s[sig] - s[sig].mean()) / s[sig].std()
            b, t = nw_t(s[f"f{h}"].values, z.values, h)
            reg[f"{sig}->f{h}"] = {"n": len(s), "beta_per_sd_pct": round(100 * b[1], 2), "t": round(t[1], 2),
                                   "corr": round(float(np.corrcoef(s[sig], s[f"f{h}"])[0, 1]), 3)}
    for h in (4, 13, 26):
        s = w[["x13", "p13", f"f{h}"]].dropna()
        Z = ((s[["x13", "p13"]] - s[["x13", "p13"]].mean()) / s[["x13", "p13"]].std()).values
        b, t = nw_t(s[f"f{h}"].values, Z, h)
        reg[f"x13+p13->f{h}"] = {"n": len(s), "beta_x13": round(100 * b[1], 2), "t_x13": round(t[1], 2),
                                  "beta_p13": round(100 * b[2], 2), "t_p13": round(t[2], 2)}
    # 分前后两段看是否稳定（2011-04~2018 / 2019~今）
    for sig in ("r13", "x13", "guide_pos_share"):
        for lo, hi in (("2011", "2018"), ("2019", "2026")):
            s = w.loc[lo:hi, [sig, "f13"]].dropna()
            if len(s) < 60:
                continue
            z = (s[sig] - s[sig].mean()) / s[sig].std()
            b, t = nw_t(s.f13.values, z.values, 13)
            reg[f"{sig}->f13 [{lo}-{hi}]"] = {"n": len(s), "beta_per_sd_pct": round(100 * b[1], 2), "t": round(t[1], 2)}
    res["regress"] = reg

    # 2) 价格领先还是修正领先：corr(13 周 EPS 修正 在 t, 13 周价格变化 在 t+k)
    ll = {}
    for k in range(-26, 27, 2):
        a = w.r13
        b = np.log(w.px).diff(13).shift(-k)
        ok = a.notna() & b.notna()
        ll[k] = round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3)
    res["leadlag_r13_vs_p13_shift"] = ll

    # 3) 状态：超额修正为正 / 为负 时的未来收益
    st = {}
    for sig in ("x13", "r13"):
        for h in (4, 13, 26):
            s = w[[sig, f"f{h}"]].dropna()
            up, dn = s[s[sig] > 0][f"f{h}"], s[s[sig] <= 0][f"f{h}"]
            st[f"{sig}>0 f{h}"] = {"share_time": round(len(up) / len(s), 3),
                                   "mean_up_pct": round(100 * up.mean(), 2), "mean_dn_pct": round(100 * dn.mean(), 2),
                                   "hit_up": round(float((up > 0).mean()), 3), "hit_dn": round(float((dn > 0).mean()), 3)}
    # 按五分位
    s = w[["x13", "f13"]].dropna()
    q = pd.qcut(s.x13, 5, labels=False)
    st["x13_quintile_f13_mean_pct"] = [round(100 * v, 2) for v in s.groupby(q).f13.mean()]
    res["state"] = st

    # 4) 简单择时：x13>0 持有标普、否则空仓（下周五收盘执行，不计利息和成本）
    px = w.px
    wk = np.log(px).diff().shift(-1)  # 本周五 → 下周五
    tim = {}
    for sig in ("x13", "r13", "p13"):
        s = pd.DataFrame({"pos": (w[sig] > 0).astype(float).where(w[sig].notna()), "ret": wk}).dropna()
        s["pos"] = s.pos.shift(1).fillna(0)  # 信号周五晚上才拿到 → 下一周才生效，保守
        for name, r in (("strategy", s.pos * s.ret), ("buyhold", s.ret)):
            eq = np.exp(r.cumsum())
            yrs = len(r) / 52.18
            tim[f"{sig}:{name}"] = {"cagr_pct": round(100 * (eq.iloc[-1] ** (1 / yrs) - 1), 2),
                                    "maxdd_pct": round(100 * (eq / eq.cummax() - 1).min(), 1),
                                    "in_market": round(float(s.pos.mean()), 3) if name == "strategy" else 1.0}
    res["timing"] = tim

    # 5) 上修周期清单：x13 由负转正、且持续 ≥ 4 周
    ep = []
    sgn = (w.x13 > 0).astype(int).where(w.x13.notna())
    start = None
    for dt, v in sgn.items():
        if v == 1 and start is None:
            start = dt
        elif v == 0 and start is not None:
            if (dt - start).days >= 28:
                ep.append((start, dt))
            start = None
    if start is not None:
        ep.append((start, None))
    rows = []
    for a, b in ep:
        r = {"start": str(a.date()), "end": str(b.date()) if b is not None else "进行中",
             "weeks": int(((b or w.index.max()) - a).days / 7),
             "px_chg_during_pct": round(100 * (w.px.get(b, w.px.iloc[-1]) / w.px[a] - 1), 1),
             "px_chg_prior13w_pct": round(100 * w.p13[a], 1) if pd.notna(w.p13[a]) else None,
             "f13_from_start_pct": round(100 * w.f13[a], 1) if pd.notna(w.f13[a]) else None}
        rows.append(r)
    res["upcycles"] = rows

    # 5b) 大跌之后：修正转正时，指数已经从底部涨了多少（跌幅 >15% 的几次底）
    pxd_all = spx()
    tp = []
    for trough in ("2011-10-03", "2016-02-11", "2018-12-24", "2020-03-23", "2022-10-12", "2025-04-08"):
        t0 = pd.Timestamp(trough)
        after = w.loc[t0:]
        row = {"trough": trough}
        lowk = w.r13.loc[t0 - pd.Timedelta(weeks=26):t0 + pd.Timedelta(weeks=52)]
        if lowk.notna().any():
            row["r13_low"] = str(lowk.idxmin().date())
            row["r13_low_weeks_after_px_low"] = int((lowk.idxmin() - t0).days / 7)
        for sig in ("r13", "x13"):
            hit = after[after[sig] > 0]
            first_neg = w.loc[t0 - pd.Timedelta(weeks=26):t0, sig]
            if len(hit) and first_neg.notna().any() and (first_neg < 0).any():
                d1 = hit.index[0]
                row[f"{sig}_turns_up"] = str(d1.date())
                row[f"{sig}_weeks"] = int((d1 - t0).days / 7)
                row[f"{sig}_px_from_low_pct"] = round(100 * (pxd_all[:d1].iloc[-1] / pxd_all[t0] - 1), 1)
        tp.append(row)
    res["troughs"] = tp

    # 6) 季度口径（固定季度，不含滚动增长）：季内自下而上 EPS 修正 vs 当季 / 下季指数涨跌
    d = pd.read_csv(os.path.join(BASE, "factset_weekly.csv"), parse_dates=["date"])
    d = d[d.q.notna()]
    d["qcal"] = d.date.dt.year.astype(str) + "Q" + d.date.dt.quarter.astype(str)
    d = d[d.q == d.qcal]  # 只要「进行中的季度」那句
    qq = d.sort_values("date").groupby("q").last()
    qq = qq[pd.to_datetime(qq.date).dt.month.isin([3, 6, 9, 12])]  # 季末那个月的读数才算「季内修正」终值
    pxd = spx()
    out = []
    for q, r in qq.iterrows():
        y, n = int(q[:4]), int(q[-1])
        q0 = pd.Timestamp(y, 3 * n - 2, 1) - pd.Timedelta(days=1)
        q1 = pd.Timestamp(y, 3 * n, 1) + pd.offsets.MonthEnd(0)
        q2 = q1 + pd.offsets.QuarterEnd(1)
        p = lambda t: pxd[:t].iloc[-1]
        out.append({"q": q, "q_rev_pct": round(100 * r.q_rev, 2),
                    "px_same_q_pct": round(100 * (p(q1) / p(q0) - 1), 2),
                    "px_next_q_pct": round(100 * (p(q2) / p(q1) - 1), 2) if q2 <= pxd.index.max() else None})
    qdf = pd.DataFrame(out)
    ok = qdf.dropna()
    res["quarterly"] = {"n": len(qdf), "rows": out,
                        "corr_same_q": round(float(qdf.q_rev_pct.corr(qdf.px_same_q_pct)), 3),
                        "corr_next_q": round(float(ok.q_rev_pct.corr(ok.px_next_q_pct)), 3),
                        "next_q_when_rev_above_median": round(float(ok[ok.q_rev_pct > ok.q_rev_pct.median()].px_next_q_pct.mean()), 2),
                        "next_q_when_rev_below_median": round(float(ok[ok.q_rev_pct <= ok.q_rev_pct.median()].px_next_q_pct.mean()), 2)}

    last = w.dropna(subset=["eps"]).iloc[-1]
    res["latest"] = {"date": str(w.dropna(subset=["eps"]).index[-1].date()), "fwd_eps": round(last.eps, 2),
                     "r4_pct": round(100 * last.r4, 2), "r13_pct": round(100 * last.r13, 2),
                     "x13_pct": round(100 * last.x13, 2) if pd.notna(last.x13) else None,
                     "x13_pctile": round(float((w.x13.dropna() < last.x13).mean()), 3) if pd.notna(last.x13) else None,
                     "guide_pos_share": round(last.guide_pos_share, 3) if pd.notna(last.guide_pos_share) else None}
    w.to_csv(os.path.join(BASE, "_weekly_signals.csv"))
    with open(os.path.join(BASE, "_analysis.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
