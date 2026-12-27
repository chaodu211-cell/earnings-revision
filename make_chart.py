#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 修正速度与纳指.html：
  最上：三盏灯——加速灯、见顶灯（lights.py）现在亮不亮、差哪个条件，财报季灯（season.py）这个月和后面几个月亮不亮；历史亮灯区间画在行情图下面三行。
  上半：纳指（综合 / 纳斯达克100）+ 纯修正（速度）+ 纯修正的二阶导（加速度），三图共用时间轴、缩放、十字线联动；
        纯修正 = 远期 EPS 13 周变化 − 预测不动时随时间自然涨的部分（analyze.time_roll），当前2016-12起，由周报图上的今明两年 EPS 算（chart_eps.py）；
        2016-12 以前接超额修正（13 周变化 − 此前 3 年均值，2013-07 起、不回填，浅色柱），大波段两段各自起算、不跨接缝（2026-10-23）；
        纳指上标出速度见顶的红蓝三角（点击看详情）；最下面一张把标普500 13 周涨跌拆成 盈利（远期 EPS）+ 估值（远期市盈率），
        右上角写当前是盈利抬升还是估值抬升。
  再下：上修初期名单（early.py）——近 30 天刚开始上修、分析师一致上调的公司，按股价分「双确认 / 股价未动」两组，每天记录、分组跟踪。
  图下：上修广度（breadth.py，Yahoo 成分股快照）——行业排名、上修前 5 的公司、按市值分组（近 30 / 60 / 90 天切换）、每 30 天前 10 大 vs 其余；快照满 5 天后加每日走势。阶段 / 确认点 / 事后高低点取自 speed.py，两种口径 × 窗口 N × 去噪阈值 h 全部内嵌，页面上切换。
        （原来的下半部分「速度拐点 × 纳指」收益率分析 2026-10-04 按用户要求删了；统计结论仍在 说明.md、speed.py。）
单文件、离线可开（ECharts 5.6.0 内嵌，vendor/echarts.min.js，Apache-2.0；对数轴自定义刻度要 ≥5.6）。

二阶导 = 纯修正本周值 − N 周前的值（N = 4 / 8 / 13，页面上切换）。纯修正本身已是远期 EPS 的变化率（一阶），
它的变化就是 EPS 的加速度：正 = 上修在加快（或下修在变缓），负 = 上修在减速（或下修在加剧）。

先跑 analyze.py（生成 _weekly_signals.csv、_analysis.json），再跑本脚本：
    python3 make_chart.py            # 纳指缓存超过 3 小时会重新拉 Yahoo；启动脚本每次强制刷新
"""
import json, os, sys, time
import numpy as np
import pandas as pd

from analyze import drop_partial, spx
import breadth
import chart_eps
import early
import lights
import season
import speed

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "修正速度与纳指.html")
NS = (4, 8, 13)
NASDAQ_STATUS = {}


def nasdaq(force=False):
    path = os.path.join(BASE, "_nasdaq.csv")
    # 缓存 3 小时内有效；REV_FORCE_FETCH=1（GitHub Actions）时每次重下，下载失败才退回缓存
    fresh = (os.path.exists(path) and time.time() - os.path.getmtime(path) < 3 * 3600
             and not force and not os.environ.get("REV_FORCE_FETCH"))
    NASDAQ_STATUS.clear()
    NASDAQ_STATUS["state"] = "cached" if fresh else "downloaded"
    if fresh and os.environ.get("REV_NASDAQ_FALLBACK") == "1":
        NASDAQ_STATUS["state"] = "fallback"  # 启动脚本前一步强制刷新失败，不能被缓存命中掩盖
    if not fresh:
        if not os.environ.get("CI"):  # 本地走 Veee；GitHub Actions 上直连
            os.environ.setdefault("https_proxy", "http://127.0.0.1:15236")
        try:
            import yfinance as yf
            cols = {}
            old = (drop_partial(pd.read_csv(path, index_col=0, parse_dates=True))
                   if os.path.exists(path) else None)
            for s in ("^IXIC", "^NDX"):
                for attempt in range(2):
                    try:
                        h = yf.Ticker(s).history(start="2011-01-01", auto_adjust=False, timeout=15)["Close"].dropna()
                        h.index = h.index.tz_localize(None).normalize()
                        h = drop_partial(h)
                        if len(h) < 2000:  # 被限流时常返回空表，不能拿它覆盖缓存
                            raise RuntimeError(f"{s} 只拿到 {len(h)} 行")
                        if old is not None and s in old and h.index.max() < old[s].dropna().index.max():
                            raise RuntimeError(f"{s} 下载的数据比缓存更旧")
                        break
                    except Exception:
                        if attempt == 1:
                            raise
                        print(f"PRICE_RETRY {s} 下载失败，重试一次", file=sys.stderr)
                        time.sleep(1)
                cols[s] = h
            # 两只都成功才原子替换；失败不破坏已有缓存。
            pd.DataFrame(cols).to_csv(path + ".tmp")
            os.replace(path + ".tmp", path)
        except Exception as e:
            if os.path.exists(path + ".tmp"):
                os.remove(path + ".tmp")
            if not os.path.exists(path):
                raise
            NASDAQ_STATUS.update(state="fallback", error=str(e))
            print(f"PRICE_FALLBACK 纳指下载失败，改用缓存 _nasdaq.csv：{e}", file=sys.stderr)
    nq = drop_partial(pd.read_csv(path, index_col=0, parse_dates=True))
    dates = "；".join(f"{s} 截至 {nq[s].dropna().index.max():%Y-%m-%d}" for s in ("^IXIC", "^NDX"))
    print(f"PRICE_STATUS {NASDAQ_STATUS['state']} {dates}")
    return nq


# 「净下调但纳指上涨」的五类原因（2026-10-24 用户要求放到页面上）。
# 区间 = 2013-07 以来修正（2016-12 以前超额修正、之后纯修正，清洗口径）连续 ≥ 6 周为负的 9 段；纳指 8 段涨、1 段跌。
# 2026-12-15 超额修正取消基准回填后，2011-07 ~ 2013-07 没有读数，原先那段里的 3 段（2011-09~2012-03、2012-09~11、2013-01~03）随之删除。
# 主因 / 次因是按当时公开背景归纳的，没有用模型检验；概率 = (主因次数 + 1) ÷ (8 + 5)，8 段样本太少，只当大致排序。
CAUSES = [
    ("val", "估值扩张（利率、流动性）",
     "盈利预期在下调，但利率下行或央行转鸽，市盈率抬升的幅度超过了盈利下调。"),
    ("mild", "轻度负值本身就是常态",
     "分析师通常年初偏乐观、边走边调低（逐步下调）；读数在 −1% 左右、远期 EPS 照样上涨的时期，算不上利空。"),
    ("lead", "价格先见底，下调后结束",
     "股价先见底，分析师之后还要再下调 1~2 个月才见底，下调期的后半段往往已经处在反弹里——修正落后于价格。"),
    ("policy", "政策预期先被定价，分析师等落地",
     "政策没落地之前分析师的预测里不含它，股价却已经提前在涨；落地后才出现集中上修。"),
    ("sector", "下调集中在纳指权重很小的行业",
     "下调来自能源等在纳指里占比很小的行业，标普整体被拖累，纳指受影响小。"),
]
DOWNGRADE_EPISODES = [   # (起, 止, 主因, 次因, 背景)
    ("2014-10-24", "2015-05-01", "sector", ["val"], "油价腰斩，下调集中在能源；利率下行"),
    ("2017-01-27", "2017-06-02", "policy", ["mild"], "市场先定价特朗普减税，分析师等法案通过（2017-12）"),
    ("2017-10-27", "2017-12-15", "mild", ["policy"], "减税法案还没落地"),
    ("2018-11-09", "2019-05-17", "val", ["lead"], "减税高基数 + 贸易战；2019-01 美联储转鸽，利率大降"),
    ("2019-07-26", "2020-08-07", "val", ["lead"], "2019 降息，2020 疫情后零利率 + QE；纳指 03-23 见底，下调到 05-22"),
    ("2022-07-22", "2023-05-19", "lead", [], "通胀见顶、押注转向；纳指 2022-10 见底早于下调谷底（11-18）；ChatGPT 后 AI 行情"),
    ("2023-11-10", "2024-04-19", "val", ["mild"], "2023-12 美联储释放降息信号；AI"),
    ("2024-08-02", "2025-08-01", "mild", ["lead", "val"], "2024-09 起降息；2025-04 关税冲击，纳指 04-08 先见底"),
    ("2015-10-09", "2016-05-13", None, [], "油价、强美元；2016 年初大跌后反弹（纳指下跌）"),
]


def causes_data(nq, fw):
    """五类原因：概率与每个区间的纳指涨跌、远期 EPS、市盈率（区间数字按数据现算，归属是写死的判断）。"""
    fw = fw.set_index("date").sort_index()
    eps, pe, ix = fw.fwd_eps_clean.interpolate(limit_area="inside"), fw.fpe, nq["^IXIC"].dropna()
    eps_ = []
    for a, b, main, sub, note in DOWNGRADE_EPISODES:
        A, B = pd.Timestamp(a) - pd.Timedelta(days=1), pd.Timestamp(b)
        eps_.append({"a": a, "b": b, "main": main, "sub": sub, "note": note,
                     "nq": round(100 * (ix.asof(B) / ix.asof(A) - 1), 1), "eps": round(100 * (eps.asof(B) / eps.asof(A) - 1), 1),
                     "pe0": round(float(pe.asof(A)), 1), "pe1": round(float(pe.asof(B)), 1)})
    up = [e for e in eps_ if e["main"]]
    cats = []
    for k, name, text in CAUSES:
        n_main = sum(e["main"] == k for e in up)
        n_any = sum(e["main"] == k or k in e["sub"] for e in up)
        cats.append({"k": k, "name": name, "text": text, "n_main": n_main, "n_any": n_any, "n": len(up),
                     "p": round(100 * (n_main + 1) / (len(up) + len(CAUSES)))})
    return {"cats": cats, "episodes": eps_}


HS = (0.0, 0.5, 1.0, 1.5, 2.0)  # 0 = 不去噪：状态翻转就是二阶导穿过 0 的那一周
CODE = {"上修加速": "A", "上修减速": "B", "下修加速": "C", "下修放缓": "D"}


def speed_data(weeks):
    """两种口径 × 每组 (N, h) 跑一遍 speed.run：阶段串（对齐 weekly 行）、阶段表、拐点事件。
    页面现在只用 phase / current / ex 的日期和纯修正（字段名仍叫 x13）；阶段表、事件和 summary 照旧内嵌，给读这份页面数据的每日任务用
    （「盈利修正-每日更新」）。拐点前后的逐周路径（mean / each）只给已删的事件走势图用，不再内嵌。"""
    out = {}
    for src in ("rt", "clean"):
      for n in NS:
        for h in HS:
            r = speed.run(n, h, verbose=(src == "clean" and n == 8 and h == 1.0), src=src)
            w, _ = speed.load(n, h, src)
            ph = w.phase.reindex(weeks)
            out[f"{src}|{n}|{h}"] = {
                "phase": "".join(CODE.get(v, "-") if isinstance(v, str) else "-" for v in ph),
                "phases": r["phases"], "current": r["current"], "flips": r["flips_per_year"],
                "rt": {k: {"events": v["events"], "summary": v["summary"]} for k, v in r["realtime"].items()},
                "ex": {k: {"events": v["events"], "summary": v["summary"]} for k, v in r["expost"].items()},
            }
    return out


def main():
    w = pd.read_csv(os.path.join(BASE, "_weekly_signals.csv"), index_col=0, parse_dates=True)
    nq = nasdaq()
    # 拼接（2026-10-23）：纯修正要用「明年全年 EPS 增速」，2016 年以前的周报几乎不写，只能从 2016-12 算起；
    # 在那之前接超额修正（13 周变化 − 此前 3 年均值，攒够 104 周才有，2013-07 起；2026-12-15 起不再往 2011-07 回填事后基准）。
    # 大波段在拼起来的整条序列上连续算；二阶导两段各自差分，不跨接缝。spliced 列标出接上去的周，页面画浅色。
    p0 = w.x13.first_valid_index()
    cut = w.index < p0
    a_pure = {n: w.x13.diff(n) for n in NS}  # 在完整周网格上差分，缺周处自然是空值
    a_ex = {n: w.x13_excess.diff(n) for n in NS}
    w["spliced"] = cut & w.x13_excess.notna()
    w.loc[cut, "x13"] = w.loc[cut, "x13_excess"]
    for n in NS:
        w[f"a{n}"] = a_ex[n].where(cut, a_pure[n])

    wk = w[w.x13.notna()]
    fw = pd.read_csv(os.path.join(BASE, "factset_weekly.csv"), parse_dates=["date"])
    issued = set(fw.date + pd.to_timedelta((4 - fw.date.dt.weekday) % 7, unit="D"))   # 周报落款日对到周五网格
    pct = lambda v: None if pd.isna(v) else round(100 * float(v), 2)
    rt = pd.read_csv(os.path.join(BASE, "_weekly_rt.csv"), index_col=0, parse_dates=True)
    cr = rt.index < p0                              # 实时口径同样接上超额修正（realtime.py 的 x13_ex / x13_ex_final）
    a_rt = {n: rt.x13_ex - rt.x13_ex_final.shift(n) for n in NS}
    rt.loc[cr, "x13"], rt.loc[cr, "x13_final"] = rt.loc[cr, "x13_ex"], rt.loc[cr, "x13_ex_final"]
    for n in NS:
        rt.loc[cr, f"a{n}"] = a_rt[n][cr]
    rt = rt.reindex(wk.index)
    # 每行：日期, x13（纯修正）, r13, eps, a4, a8, a13（清洗口径） | x13, a4, a8, a13（实时口径）, 待核实提示
    #       | 扣掉的时间滚动 roll13, 截至当周已记录的明年增速, 历史回填兼容位（现恒为0）
    #       | 标普500 13 周涨跌（对数，周五收盘）, 实时口径的远期 EPS 13 周变化 —— 涨跌拆成 盈利 + 估值 用
    #       | 实时口径的事后值 x13_final（笔误作废、停刊周插值后）, FactSet 这周有没有周报 —— 实时口径没有读数的周画空心柱用
    #       | 这周是不是接上去的超额修正（2016-12 以前）
    weekly = [[d.strftime("%Y-%m-%d"), pct(r.x13), pct(r.r13), None if pd.isna(r.eps) else round(r.eps, 2)] + [pct(r[f"a{n}"]) for n in NS]
              + [pct(rt.x13[d])] + [pct(rt[f"a{n}"][d]) for n in NS]
              + [rt.flag[d] if isinstance(rt.flag[d], str) else None]
              + [pct(r.roll13), pct(r.g_next), 1 if r.g_next_la else 0]
              + [pct(r.p13), pct(rt.r13[d])]
              + [pct(rt.x13_final[d]), 1 if d in issued else 0]
              + [1 if r.spliced else 0]
              for d, r in wk.iterrows()]

    px = {k: [[d.strftime("%Y-%m-%d"), round(float(v), 2)] for d, v in nq[k].dropna().items()]
          for k in ("^IXIC", "^NDX")}
    last = wk.iloc[-1]
    data = {"weekly": weekly, "px": px,
            "latest": {"date": wk.index[-1].strftime("%Y-%m-%d"), "x13": pct(last.x13),
                       "pctile": round(100 * float((wk.x13[~wk.spliced] < last.x13).mean())), "r13": pct(last.r13),
                       "eps": None if pd.isna(last.eps) else round(float(last.eps), 2), **{f"a{n}": pct(last[f"a{n}"]) for n in NS}}}

    # 两盏灯：固定用实时口径、8 周二阶导（weekly 的第 7、9 列），和页面上的切换无关
    data["lights"] = lights.page_data(nq["^NDX"], [(pd.Timestamp(r[0]), r[7], r[9]) for r in weekly])
    data["season"] = season.page_data(spx(), nq["^NDX"])     # 按月，只看标普月末收盘；strategy- 从页面里读 rows
    data["speed"] = speed_data(wk.index)
    data["breadth"] = breadth.breadth_data()   # 上修广度（Yahoo 成分股快照）
    data["early"] = early.page_data()          # 上修初期名单 + 前瞻跟踪（GitHub Actions 上顺带记录）
    fw = pd.read_csv(os.path.join(BASE, "factset_weekly.csv"), parse_dates=["date"])
    data["fresh"] = {"generated": pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
                     "factset": fw.date.max().strftime("%Y-%m-%d"),
                     "factset_chart": max(chart_eps.load(), default=None),   # 读出历年 EPS 图的最新一期；早于 factset = 那期用正文口径
                     "nasdaq": nq["^IXIC"].dropna().index.max().strftime("%Y-%m-%d"),
                     "nasdaq_fetch": NASDAQ_STATUS["state"],
                     "yahoo": data["breadth"]["latest"]["date"] if data["breadth"] else None,
                     "yahoo_fetch": os.environ.get("REV_YAHOO_FETCH", "not_requested")}
    data["causes"] = causes_data(nq, fw)
    data["method"] = {"growth_history": "recorded_asof_forward_only",
                      "growth_backfill": False, "changed": "2026-12-26"}

    echarts = open(os.path.join(BASE, "vendor", "echarts.min.js")).read()
    html = TEMPLATE.replace("/*ECHARTS*/", echarts).replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    open(OUT, "w").write(html)
    print(OUT, f"{len(html) / 1e6:.1f} MB, weekly {len(weekly)}")


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>修正速度与纳指</title>
<style>
:root {
  color-scheme: light;
  --bg: #f3f5f9; --surface: #ffffff; --surface-2: #f1f4f8; --border: #e2e7ee; --grid: #edf0f5;
  --ink: #0f172a; --ink-2: #475569; --ink-3: #8a96a8;
  --pos: #2563eb; --neg: #ef6327; --price: #1e293b; --band: rgba(37,99,235,0.10);
  --earn: #0e9f77; --val: #8b5cf6; --warn: #d97706; --growth: #dc2626;
  --shadow: 0 1px 2px rgba(15,23,42,0.04), 0 6px 20px rgba(15,23,42,0.05);
  --glow: rgba(37,99,235,0.07);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #0a0f1c; --surface: #111827; --surface-2: #1a2334; --border: #243047; --grid: #1b2537;
    --ink: #f1f5f9; --ink-2: #b4c0d3; --ink-3: #7a879d;
    --pos: #4b8df8; --neg: #f5793f; --price: #e2e8f0; --band: rgba(75,141,248,0.18);
    --earn: #2fcf9c; --val: #a78bfa; --warn: #f5a524; --growth: #f87171;
    --shadow: 0 1px 2px rgba(0,0,0,0.35), 0 8px 24px rgba(0,0,0,0.25);
    --glow: rgba(75,141,248,0.10);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0a0f1c; --surface: #111827; --surface-2: #1a2334; --border: #243047; --grid: #1b2537;
  --ink: #f1f5f9; --ink-2: #b4c0d3; --ink-3: #7a879d;
  --pos: #4b8df8; --neg: #f5793f; --price: #e2e8f0; --band: rgba(75,141,248,0.18);
  --earn: #2fcf9c; --val: #a78bfa; --warn: #f5a524; --growth: #f87171;
  --shadow: 0 1px 2px rgba(0,0,0,0.35), 0 8px 24px rgba(0,0,0,0.25);
  --glow: rgba(75,141,248,0.10);
}
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--bg);
  background-image: radial-gradient(1100px 420px at 12% -120px, var(--glow), transparent 70%);
  background-repeat: no-repeat;
  font: 14px/1.55 -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  -webkit-font-smoothing: antialiased; }
.wrap { max-width: 1200px; margin: 0 auto; padding: 26px 20px 40px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; box-shadow: var(--shadow); padding: 16px 18px; margin-bottom: 16px; }
.head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; margin-bottom: 16px; }
h1 { font-size: 22px; font-weight: 700; letter-spacing: 0.01em; margin: 0; display: flex; align-items: center; gap: 10px; }
h1::before { content: ""; width: 10px; height: 22px; border-radius: 4px; background: linear-gradient(180deg, var(--pos), var(--val)); }
.sub { color: var(--ink-2); font-size: 13px; margin: 0 0 14px; }
.fresh { color: var(--ink-3); font-size: 12px; margin: -8px 0 12px; }
#fresh { margin: 0; display: inline-block; padding: 4px 12px; border-radius: 999px;
  background: var(--surface); border: 1px solid var(--border); color: var(--ink-2); }
#fresh::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--earn); margin-right: 7px; vertical-align: 1px; }
#fresh.stale { color: var(--ink); background: rgba(217,119,6,0.10); border-color: rgba(217,119,6,0.35); border-radius: 10px; padding: 6px 12px; }
#fresh.stale::before { background: var(--warn); }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; box-shadow: var(--shadow); padding: 13px 15px 12px; position: relative; overflow: hidden; }
.tile::before { content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px; background: var(--border); }
.tile.up::before { background: var(--pos); } .tile.dn::before { background: var(--neg); }
.tile.earn::before { background: var(--earn); } .tile.val::before { background: var(--val); }
.tile .k { color: var(--ink-2); font-size: 12px; font-weight: 500; }
.tile .v { font-size: 26px; font-weight: 700; line-height: 1.25; margin: 4px 0 3px; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.tile.warn::before { background: var(--warn); }
.tile.up .v { color: var(--pos); } .tile.dn .v { color: var(--neg); } .tile.warn .v { color: var(--warn); }
.tile .v small { font-size: 14px; font-weight: 600; margin-left: 8px; letter-spacing: 0; }
.tile .n { color: var(--ink-3); font-size: 12px; line-height: 1.45; }
.tile .reading-change { display: block; margin-top: 3px; }
.tile .reading-change b { font-weight: 600; white-space: nowrap; }
.tile .reading-change .up { color: var(--pos); } .tile .reading-change .dn { color: var(--neg); }
.tile .reading-source { display: block; margin-top: 8px; }
.lights { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; margin-bottom: 12px; }
.light { --c: var(--earn); display: flex; gap: 13px; background: var(--surface); border: 1px solid var(--border); border-radius: 14px; box-shadow: var(--shadow); padding: 13px 16px 12px; }
.light.top { --c: var(--warn); }
.light .lamp { flex: none; width: 18px; height: 18px; margin-top: 3px; border-radius: 50%; border: 2px solid var(--ink-3); }
.light.on .lamp { background: var(--c); border-color: var(--c); box-shadow: 0 0 0 4px var(--surface), 0 0 0 6px var(--c); }
.light .st { font-size: 16px; font-weight: 700; } .light .st small { font-size: 12px; font-weight: 400; color: var(--ink-3); margin-left: 8px; }
.light.on .st b { color: var(--c); }
.light .cond { display: flex; flex-wrap: wrap; gap: 2px 14px; margin: 4px 0; font-size: 13px; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.light .cond .no { color: var(--ink-3); }
.light p { margin: 0; font-size: 12px; line-height: 1.5; color: var(--ink-3); }
.bar { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; margin-bottom: 10px; }
.grp { display: inline-flex; align-items: center; gap: 8px; color: var(--ink-3); font-size: 12px; }
.seg { display: inline-flex; gap: 2px; padding: 3px; background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; }
.seg button { background: transparent; color: var(--ink-2); border: 0; border-radius: 7px; padding: 4px 11px; font: inherit; font-size: 13px; cursor: pointer; white-space: nowrap; transition: background .15s, color .15s; }
.seg button:hover { color: var(--ink); }
.grp { flex-wrap: wrap; }
.seg button[aria-pressed="true"] { background: var(--surface); color: var(--pos); font-weight: 600; box-shadow: 0 1px 3px rgba(15,23,42,0.12), 0 0 0 1px var(--border); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px; color: var(--ink-2); margin: 12px 0 0; padding-top: 12px; border-top: 1px dashed var(--border); min-height: 18px; }
.legend i { display: inline-block; width: 14px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
.legend .mk { font-style: normal; font-size: 11px; margin-right: 4px; }
#chart { width: 100%; height: 1000px; margin-top: 6px; }
.muted { color: var(--ink-3); }
.up { color: var(--pos); } .dn { color: var(--neg); }
h2 { font-size: 17px; font-weight: 700; margin: 0 0 10px; display: flex; align-items: center; gap: 9px; }
h2::before { content: ""; width: 4px; height: 16px; border-radius: 2px; background: var(--pos); }
#early h2::before { background: var(--earn); }
h3 { font-size: 13px; font-weight: 600; margin: 0 0 8px; color: var(--ink); }
.br-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px 24px; margin-top: 12px; }
.br-grid > div { min-width: 0; }
.br-grid > div:first-child, .br-grid > div:last-child { grid-column: 1 / -1; }
@media (max-width: 860px) { .br-grid { grid-template-columns: minmax(0, 1fr); } }
.tbl-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 10px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
th { color: var(--ink-2); font-weight: 500; font-size: 12px; background: var(--surface-2); border-bottom: 1px solid var(--border); }
tr:hover td { background: var(--surface-2); }
tr.sep td { border-bottom: 2px solid var(--border); }
th:first-child, td:first-child { text-align: left; }
#br-sector th:first-child { width: 3em; }
#br-sector th:nth-child(2), #br-sector td:nth-child(2) { text-align: left; }
.tag { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; line-height: 1.6; }
#brchart { width: 100%; height: 250px; }
.cause { padding: 12px 0; border-top: 1px solid var(--grid); }
.cause:first-of-type { border-top: 0; }
.cause .hd { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.cause .p { font-size: 20px; font-weight: 700; color: var(--pos); font-variant-numeric: tabular-nums; min-width: 52px; }
.cause .nm { font-weight: 600; color: var(--ink); }
.cause .ct { color: var(--ink-3); font-size: 12px; }
.cause .tx { color: var(--ink-2); font-size: 13px; margin: 4px 0 8px; }
.eps-btns { display: flex; flex-wrap: wrap; gap: 6px; }
.ep { font: inherit; font-size: 12px; padding: 3px 10px; border-radius: 999px; cursor: pointer; white-space: nowrap;
      background: var(--pos); color: #fff; border: 1px solid var(--pos); }
.ep.sub { background: transparent; color: var(--pos); }
.ep.neg { background: transparent; color: var(--ink-2); border-color: var(--border); }
.ep:hover { filter: brightness(1.08); box-shadow: 0 1px 4px rgba(15,23,42,0.18); }
.note { color: var(--ink-2); font-size: 13px; background: var(--surface-2); border: 1px solid var(--border); border-left: 3px solid var(--pos); border-radius: 10px; padding: 10px 14px; margin: 10px 0; }
.note b { color: var(--ink); }
#ea-sum { border-left-color: var(--earn); }
.note p { margin: 4px 0; }
@media (max-width: 640px) {
  .wrap { padding: 18px 12px 28px; }
  .card { padding: 12px 12px; border-radius: 12px; }
  #chart { height: 880px; }
  .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .tile { padding: 11px 12px 10px; } .tile .v { font-size: 20px; } .tile .n { font-size: 11px; }
}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h1>修正速度与纳指</h1>
    <p class="fresh" id="fresh"></p>
  </div>
  <div class="lights" id="lights"></div>
  <div class="tiles" id="tiles"></div>

  <div class="card">
  <div class="bar">
    <span class="grp">数据口径
      <span class="seg" id="src">
        <button data-v="rt" aria-pressed="true">实时（当时可知）</button><button data-v="clean" aria-pressed="false">清洗（研究用）</button>
      </span>
    </span>
    <span class="seg" id="idx">
      <button data-v="^IXIC" aria-pressed="true">纳斯达克综合</button>
      <button data-v="^NDX" aria-pressed="false">纳斯达克100</button>
    </span>
    <span class="seg" id="scale">
      <button data-v="log" aria-pressed="true">对数</button>
      <button data-v="value" aria-pressed="false">线性</button>
    </span>
    <span class="grp">二阶导窗口
      <span class="seg" id="win">
        <button data-v="4" aria-pressed="false">4周</button><button data-v="8" aria-pressed="true">8周</button><button data-v="13" aria-pressed="false">13周</button>
      </span>
    </span>
    <span class="grp">去噪阈值（0 = 不去噪）
      <span class="seg" id="hys">
        <button data-v="0" aria-pressed="false">0</button><button data-v="0.5" aria-pressed="false">0.5</button><button data-v="1" aria-pressed="true">1</button><button data-v="1.5" aria-pressed="false">1.5</button><button data-v="2" aria-pressed="false">2</button>
      </span>
    </span>
  </div>
  <div class="bar">
    <span class="grp">速度见顶标记
      <span class="seg" id="marks">
        <button data-v="swing" aria-pressed="true">大波段</button><button data-v="zero" aria-pressed="false">零点</button><button data-v="conf" aria-pressed="false">确认点</button><button data-v="ex" aria-pressed="false">事后真实点</button><button data-v="none" aria-pressed="false">无</button>
      </span>
    </span>
    <span class="seg" id="range">
      <button data-v="1">1年</button><button data-v="3">3年</button><button data-v="5">5年</button>
      <button data-v="10">10年</button><button data-v="0" aria-pressed="true">全部</button>
    </span>
  </div>
  <div class="legend" id="legend"></div>
  <div class="note" id="readme">
    <p>本模型的预警点（▼ / ▲）标的是分析师上调（下调）盈利预期的速度见顶，即分析师追加乐观（悲观）的力度达到了最大。此时预期仍在继续上调（下调），并不说明基本面已经转差（好转）。因此 ▼ 之后股价仍可能因估值扩张或盈利预期继续温和上调而上涨；▲ 之后也可能继续下跌。</p>
    <p>此外，预警点存在滞后。修正本身落后于价格：消息和情绪即时反映在股价上，而分析师的预测调整是分散、分批完成的，更新时间不同，夹着尚未更新的旧预测逐渐过渡到一致预期，周报也是每周发布一次。</p>
  </div>
  <div class="note" id="markinfo" style="display:none"></div>

  <div id="chart"></div>
  </div>

  <section class="card" id="breadth" style="display:none">
    <h2>上修广度：集中在大公司还是全市场</h2>
    <div class="note" id="br-verdict"></div>
    <p class="fresh" id="br-sub" style="margin:4px 0 0"></p>
    <div class="bar" style="margin:14px 0 0">
      <span class="grp">下面三张表的时间窗
        <span class="seg" id="brwin">
          <button data-v="30" aria-pressed="false">近 30 天</button><button data-v="60" aria-pressed="false">近 60 天</button><button data-v="90" aria-pressed="true">近 90 天</button>
        </span>
      </span>
    </div>
    <div class="br-grid">
      <div><h3 id="br-sector-h">行业排名</h3><div class="tbl-wrap"><table id="br-sector" aria-labelledby="br-sector-h"></table></div>
        <p class="fresh" id="br-sector-note" style="margin:6px 0 0" hidden></p></div>
      <div><h3 id="br-top-h">上修前 5 的公司（按贡献的上修金额）</h3><div class="tbl-wrap"><table id="br-top"></table></div></div>
      <div><h3 id="br-size-h">按市值分组（近 90 天）</h3><div class="tbl-wrap"><table id="br-size"></table></div>
        <p class="fresh" id="br-size-note" style="margin:6px 0 0"></p></div>
      <div><h3>上修广度走势（每个点 = 截至那天的近 30 天）</h3><div id="brchart"></div>
        <p class="fresh" id="br-trendnote" style="margin:4px 0 0"></p></div>
    </div>
  </section>

  <section class="card" id="causes">
    <h2>净下调但纳指上涨：五类原因</h2>
    <div class="note" id="cs-intro"></div>
    <div id="cs-list"></div>
    <p class="fresh" id="cs-foot" style="margin:8px 0 0"></p>
  </section>

  <section class="card" id="early" style="display:none">
    <h2>上修初期名单（前瞻跟踪）</h2>
    <div class="note" id="ea-sum"></div>
    <p class="fresh" id="ea-rule" style="margin:4px 0 10px"></p>
    <h3 id="ea-list-h">今天的名单</h3>
    <div class="tbl-wrap"><table id="ea-list"></table></div>
    <h3 style="margin-top:16px">跟踪记录：入选后 vs 标普500</h3>
    <div class="tbl-wrap"><table id="ea-track"></table></div>
  </section>

</div>

<script>/*ECHARTS*/</script>
<script>
const D = /*DATA*/;
const $ = s => document.querySelector(s);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = (v, d = 1) => v == null ? "—" : (v > 0 ? "+" : "") + Number(v).toFixed(d) + "%";
const tone = v => v == null ? "" : v > 0 ? "up" : v < 0 ? "dn" : "";
const sfmt = (v, d = 1) => `<span class="${tone(v == null ? v : +Number(v).toFixed(d))}">${fmt(v, d)}</span>`;   // 带正负色的百分数（表格用）
const alpha = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${n >> 8 & 255},${n & 255},${a})`; };
const TIP = "border-radius:10px;padding:9px 12px;box-shadow:0 8px 24px rgba(15,23,42,0.14);";
const day = t => new Date(t).toISOString().slice(0, 10);
const state = { src: "rt", idx: "^IXIC", scale: "log", win: 8, h: 1, marks: "swing", ticks: [], brn: "90", hl: null };
const NAME = { "^IXIC": "纳斯达克综合", "^NDX": "纳斯达克100" };
// weekly 行里的列：清洗口径 x13 在 1、二阶导在 4/5/6；实时口径 x13 在 7、二阶导在 8/9/10；待核实提示在 11
const COL = { clean: { x: 1, a: { 4: 4, 8: 5, 13: 6 } }, rt: { x: 7, a: { 4: 8, 8: 9, 13: 10 } } }, FLAG = 11;
const XI = () => COL[state.src].x, AC = () => COL[state.src].a[state.win];
const G_NEXT = 13, GROWTH_NAME = "预期明年 EPS 增速";
// 标普 13 周涨跌在 15；远期 EPS 13 周变化：清洗口径在 2、实时口径在 16。涨跌 = 盈利 + 估值
const EI = () => state.src === "rt" ? 16 : 2;
function decomp(r) {
  const p = r[15], e = r[EI()];
  if (p == null || e == null) return null;
  const v = p - e;
  const kind = p >= 0 ? (e >= v ? "盈利抬升" : "估值抬升") : (e <= v ? "盈利下修拖累" : "估值收缩拖累");
  return { p, e, v, kind, earn: kind.startsWith("盈利") };
}
function lastDecomp() {
  for (let i = WK.length - 1; i >= 0; i--) { const d = decomp(WK[i]); if (d) return { ...d, t: WK[i][0], i }; }
  return null;
}
const PH = { A: "上修加速", B: "上修减速", C: "下修加速", D: "下修放缓" };
const key = () => `${state.src}|${state.win}|${state.h.toFixed(1)}`;
const S = () => D.speed[key()];

const tsOf = s => Date.parse(s + "T00:00:00Z");
const WK = D.weekly.map(r => [tsOf(r[0]), ...r.slice(1)]);
const GROWTH = WK.map(r => [r[0], r[G_NEXT]]);
// Yahoo 成分股快照算的全指数 90 天纯修正，每个交易日一点（FactSet 周报停刊 / 待核实时看它）
const YD = (D.breadth && D.breadth.daily || []).filter(d => d.rev90 != null).map(d => [tsOf(d.date), d.rev90]);
const ydAt = t => { let b = null; for (const p of YD) if (Math.abs(p[0] - t) <= 3.5 * 864e5 && (!b || Math.abs(p[0] - t) < Math.abs(b[0] - t))) b = p; return b; };
const X0 = WK[0][0] - 7 * 864e5;
const PX = {}; for (const k in D.px) PX[k] = D.px[k].map(r => [tsOf(r[0]), r[1]]).filter(r => r[0] >= X0);
const X1 = Math.max(WK[WK.length - 1][0], ...Object.values(PX).map(a => a[a.length - 1][0])) + 3 * 864e5;
function before(arr, t) {
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (arr[m][0] <= t) { ans = m; lo = m + 1; } else hi = m - 1; }
  return ans;
}
const pxAt = t => { const i = before(PX[state.idx], t); return i >= 0 ? PX[state.idx][i][1] : null; };

// 上修结构（Yahoo 成分股快照）：集中在头部还是扩散——卡片和「上修广度」结论共用
// 程度：前 10 大贡献的上修金额占比 ÷ 盈利占比（近 90 天）；方向：其余公司近 30 天修正比之前两个 30 天的均值低 / 高 0.3 个百分点以上
function brView() {
  const B = D.breadth;
  if (!B || !B.latest) return null;
  const L = B.latest, W = L.win, d = W[2].rest - (W[0].rest + W[1].rest) / 2;
  const ratio = L.share10 == null ? null : L.share10 / L.w10;
  return { L, W, ratio, level: ratio == null ? "down" : ratio >= 1.5 ? "top" : ratio <= 0.67 ? "small" : "even",
           trend: d <= -0.3 ? "narrow" : d >= 0.3 ? "wide" : "flat" };
}
function brTile() {
  const V = brView();
  if (!V) return null;
  const { L, W } = V, f = v => fmt(v, 1), pc = v => Math.round(v) + "%";
  const head = { top: "集中头部", even: "大小同步", small: "扩散", down: "整体下修" }[V.level];
  const tr = { narrow: ["收窄中", "--warn"], wide: ["在扩散", "--earn"], flat: ["持平", "--ink-3"] }[V.trend];
  const n = V.level === "down" ? `近 90 天全指数 ${f(L.all)}，前 10 大 ${f(L.top10)}、其余 ${f(L.rest)}`
    : `前 10 大占盈利 ${pc(L.w10)}、贡献 ${pc(L.share10)} 上修（${V.ratio.toFixed(1)} 倍）`;
  return [`上修结构：扩散还是集中头部`, `${head}<small style="color:${css(tr[1])}">${tr[0]}</small>`,
          `${n}；其余公司每 30 天 ${W.map(w => f(w.rest)).join(" → ")}（Yahoo ${L.date.slice(5)}）`,
          { top: "warn", even: "up", small: "earn", down: "dn" }[V.level]];
}

function readingChange(current, previous) {
  if (!previous) return `<span class="reading-change">暂无上次有效读数</span>`;
  const delta = Number((current[1] - previous[1]).toFixed(2));
  return `<span class="reading-change">较上次（${day(previous[0]).slice(5)}）<b class="${tone(delta)}">${delta > 0 ? "+" : ""}${delta.toFixed(2)} 个百分点</b></span>`;
}

function tiles() {
  const cur = S().current;
  let li = WK.length - 1; while (li > 0 && WK[li][XI()] == null) li--;
  const lx = WK[li][XI()], a = WK[li][AC()], xs = PURE.map(r => r[XI()]).filter(v => v != null);
  const pct = Math.round(100 * xs.filter(v => v < lx).length / xs.length);
  const pend = state.src === "rt" && WK[WK.length - 1][FLAG] && !WK[WK.length - 1][FLAG].includes("；");
  // 上次读数按当前所选口径查找；停刊插值和空读数不作为实际周报读数。
  const previous = WK.slice(0, li).reverse().find(r => r[XI()] != null && r[18] !== 0);
  const weeklyChange = readingChange([WK[li][0], lx], previous ? [previous[0], previous[XI()]] : null);
  const yahoo = YD.length ? YD[YD.length - 1] : null;
  const yahooChange = yahoo ? readingChange(yahoo, YD.length > 1 ? YD[YD.length - 2] : null) : "";
  const t = [
    ["纯修正（速度）", fmt(lx), `${day(WK[li][0])} 周报，${PURE[0][0] ? day(PURE[0][0]).slice(0, 4) : ""} 年以来 ${pct}% 分位` + (pend ? `；最新一周待核实` : "")
      + weeklyChange + (yahoo ? `<span class="reading-source">Yahoo 日度 ${day(yahoo[0]).slice(5)}：${fmt(yahoo[1])}</span>${yahooChange}` : ""), tone(lx)],
    [`二阶导（${state.win} 周，加速度）`, fmt(a), a == null ? "" : a > 0 ? "上修在加快" : "上修在放慢（或下修加剧）", tone(a)],
    [`当前阶段（${state.src === "rt" ? "实时" : "清洗"}口径${state.h > 0 ? "、去噪后" : "、不去噪"}）`, cur.phase, `自 ${cur.since} 起`,
      cur.phase.startsWith("上修") ? "up" : cur.phase.startsWith("下修") ? "dn" : ""],
  ];
  const bt = brTile();
  if (bt) t.push(bt);
  const dc = lastDecomp();
  if (dc) t.push([`标普500 13 周涨跌拆分（${day(dc.t)} 周报）`, `<span style="color:${css(dc.earn ? "--earn" : "--val")}">${dc.kind}</span>`,
                  `涨跌 ${fmt(dc.p)} = 盈利 ${fmt(dc.e)} + 估值 ${fmt(dc.v)}`, dc.earn ? "earn" : "val"]);
  $("#tiles").innerHTML = t.map(([k, v, n, c]) => `<div class="tile ${c}"><div class="k">${k}</div><div class="v">${v}</div><div class="n">${n}</div></div>`).join("");
}

// 三盏灯：lights.py、season.py 判好，页面只显示。历史区间画在行情图下面的三行里
const LG = D.lights, LANES = ["见顶灯", "加速灯", "财报季灯"];
const SN = D.season, SEASON = new Map(SN.rows.map(r => [r[0], r]));      // 月份 → [月份, 亮, 预测月收益, 最近四个财报月合计, z]
const litOn = (k, d) => LG[k].some(([a, b]) => a <= d && d <= b);
const LANE_CELLS = (() => {      // 每个亮灯交易日一格（到下一个交易日为止）；按格子画，缩放时不会整段消失
  const P = PX["^NDX"], out = [];
  for (const [lane, k] of [[1, "accel"], [0, "top"]]) for (const [a, b] of LG[k])
    for (let i = Math.max(before(P, tsOf(a)), 0); i < P.length && P[i][0] <= tsOf(b); i++) out.push([P[i][0], i + 1 < P.length ? P[i + 1][0] : P[i][0] + 864e5, lane]);
  P.forEach(([t], i) => { if ((SEASON.get(day(t).slice(0, 7)) || [])[1]) out.push([t, i + 1 < P.length ? P[i + 1][0] : t + 864e5, 2]); });
  return out;
})();
// 财报季灯按月：灭 = 顶部预警。每个财报月一结束，后面三个月就定了
function seasonCard() {
  const r = SEASON.get(SN.now), T = SN.stat;
  if (!r) return "";
  const [m, on, fc, x] = r, i = SN.rows.indexOf(r), mon = m => `${+m.slice(5)} 月`, newsy = [1, 4, 7, 10].includes(+m.slice(5));
  const next = SN.rows.slice(i + 1).map(r => `${mon(r[0])}${r[1] ? "亮" : "灭"}`).join("、");
  return `<div class="light season${on ? " on" : ""}"><span class="lamp" role="img" aria-label="财报季灯${on ? "亮" : "灭"}"></span><div>`
    + `<div class="st">财报季灯：<b>${on ? "亮" : "灭"}</b><small>${m.slice(0, 4)} 年 ${mon(m)}${next ? `；${next}` : ""}</small></div>`
    + `<div class="cond"><span>${on ? "✓" : "✗"} 预测月收益 ${fmt(fc, 2)}，长期平均 ${fmt(SN.mean, 2)}</span></div>`
    + `<p>灭 = 顶部预警。最近四个财报月（1、4、7、10 月）标普合计 ${fmt(x, 1)}；${mon(m)}${newsy ? "是财报月，反着看：涨多了容易落空" : "不是财报月，顺着看"}。</p>`
    + `<p>strategy- 有同名的可选规则：灯灭、当天又已经空仓时，做空纳指。Exeter-River 2026-12-27 起用它的改版“受伤做空”：红点清出来的空仓不做空。Exeter 不用。</p>`
    + `<p>${T.since.slice(0, 4)} 年以来亮灯 ${T.days_on} 个交易日，纳指100 年化 ${fmt(T.on, 0)}；灭灯 ${T.days_off} 个，${fmt(T.off, 0)}。</p></div></div>`;
}
function lightCards() {
  const N = LG.now, R = LG.rule, f2 = v => fmt(v, 2);
  const card = (k, name, conds, texts) => {
    const segs = LG[k], last = segs[segs.length - 1], on = N[k], held = last && last[1] === N.close;
    const when = on ? (held ? `自 ${last[0]} 起` : "下一个交易日起") : last ? `上次 ${last[0]}${last[1] === last[0] ? "" : " ~ " + last[1]}` : "";
    return `<div class="light ${k}${on ? " on" : ""}"><span class="lamp" role="img" aria-label="${name}${on ? "亮" : "灭"}"></span><div>`
      + `<div class="st">${name}：<b>${on ? "亮" : "灭"}</b><small>${when}</small></div>`
      + `<div class="cond">${conds.map(([ok, t]) => `<span class="${ok ? "" : "no"}">${ok ? "✓" : "✗"} ${t}</span>`).join("")}</div>`
      + texts.map(t => `<p>${t}</p>`).join("") + `</div></div>`;
  };
  const A = LG.stat.accel, T = LG.stat.top;
  $("#lights").innerHTML =
    card("accel", "加速灯", [[N.x13 > 0, `纯修正 > 0（${f2(N.x13)}）`], [N.a8 > 0, `8 周二阶导 > 0（${f2(N.a8)}）`]],
      ["strategy- 的可选规则，Exeter 和 Exeter-River 2026-12-27 起不用：亮灯时把常态 3 倍加到 4 倍；熊市闸门照常缩减；除 CCC 顶以外，清仓、减仓信号都优先。",
       `历史亮灯 ${A.days} 个交易日，纳指100 年化 ${fmt(A.ann, 0)}，其余日子 ${fmt(A.vs, 0)}。`])
    + card("top", "见顶灯", [[N.x13 > 0, `纯修正 > 0（${f2(N.x13)}）`], [N.a8 != null && N.a8 <= R.top_a8, `8 周二阶导 ≤ ${String(R.top_a8).replace("-", "−")}（${f2(N.a8)}）`],
        [N.off_high > -R.near, `纳指100 离一年高点不到 ${R.near}%（${N.off_high > -0.05 ? "就在高点" : fmt(N.off_high)}）`]],
      ["只提示，不进策略。", `历史亮灯 ${T.days} 个交易日，纳指100 年化 ${fmt(T.ann, 0)}，其他离高点不到 ${R.near}% 的日子 ${fmt(T.vs, 0)}。`])
    + seasonCard();
}

function legend() {
  const sw = c => `<i style="background:${css(c)}"></i>`;
  let h = "";
  if (state.marks !== "none") { const [a, b] = MARK_TXT[state.marks];
    h += `<span><b class="mk" style="color:${css("--pos")}">▼</b>${a}</span><span><b class="mk" style="color:${css("--neg")}">▲</b>${b}</span>`; }
  if (state.marks === "zero" && state.h > 0) h += `<span class="muted">（零点固定按不去噪算，和去噪阈值无关）</span>`;
  if (state.marks === "swing") h += `<span class="muted">中图圆圈 = 这一段真正的顶 / 底；只看纯修正，和二阶导窗口、去噪阈值无关</span>`;
  if (state.marks !== "none") h += `<span class="muted">点三角看确认日期和实际见顶 / 见底日期</span>`;
  if (YD.length) h += `<span><b class="mk" style="color:${css("--ink")}">●—</b>Yahoo 日度（中图，${day(YD[0][0])} 起每个交易日一点；FactSet 周报每年停刊 5~8 周，停刊 / 待核实时看它）</span>`;
  if (state.src === "rt") h += `<span><b class="mk" style="color:${css("--ink-2")}">▯</b>空心柱 = 当时没有新读数的周（FactSet 停刊 / 待核实），画事后补的值，不进信号</span>`;
  if (state.src === "rt") h += `<span><b class="mk" style="color:${css("--ink")}">◇</b>待核实周（中图；远期 EPS 单周变动 > 2%：有当周 Yahoo 快照就当场判真假，判不了才等下一期）</span>`;
  h += `<span class="muted">两种口径的增长率均只沿用截至当周已有的记录，不向历史回填</span>`;
  h += `<span class="muted">行情图下面三行 = 三盏灯的历史（加速灯、见顶灯固定用实时口径、8 周二阶导，周报落款日之后第一个交易日起生效；财报季灯按月）</span>`;
  if (SPL_END) h += `<span class="muted">2016-12 以前的浅色柱是超额修正，明年增速记录不足以计算纯修正；大波段在接缝处重新起算</span>`;
  $("#legend").innerHTML = h;
  swingNote();
}

// 大波段进度：上一个确认点 → 之后的极值 → 最新读数 → 还差多少确认下一个拐点
function swingNote() {
  const el = $("#swingnote");
  if (!el) return;
  if (state.marks !== "swing") { el.style.display = "none"; return; }
  const Z = swings(), p = Z.all[Z.all.length - 1], f = v => v.toFixed(2) + "%";
  if (!p || !Z.now) { el.style.display = "none"; return; }
  const top = p.type === "top", marked = top ? Z.tops.includes(p) : Z.bots.includes(p);
  const what = top ? "速度见顶" : "速度见底";
  const lead = `上一个确认：${marked ? (top ? "▼ 上修速度见顶" : "▲ 下修速度见顶") : what + "（不够大波段条件，没标箭头）"}，`
    + `${top ? "顶" : "底"}在 ${day(p.p.t)}（${f(p.p.v)}），${day(p.c.t)} 确认。`;
  let rest;
  if (Z.mode === "down") {
    const need = Z.ext.v + SW.R, up = Z.now.v - Z.ext.v;
    const willMark = Z.ext.v <= -SW.L && (Z.last - Z.ext.v) >= SW.A;
    rest = `之后最低 ${f(Z.ext.v)}（${day(Z.ext.t)}），最新 ${f(Z.now.v)}（${day(Z.now.t)}）`
      + (Z.now.t > Z.ext.t ? `，已从低点回升 ${up.toFixed(2)} 个百分点` : "，仍在创新低")
      + `；回升到 ${f(need)} 就确认这一段回落见底`
      + (willMark ? "，会标 ▲ 下修速度见顶。" : `（底在 −${SW.L}% 以上${(Z.last - Z.ext.v) < SW.A ? "、跌幅不足 " + SW.A + " 个百分点" : ""}，不标箭头）。`);
  } else {
    const need = Z.ext.v - SW.R, dn = Z.ext.v - Z.now.v;
    const willMark = Z.ext.v >= SW.L && (Z.ext.v - Z.last) >= SW.A;
    rest = `之后最高 ${f(Z.ext.v)}（${day(Z.ext.t)}），最新 ${f(Z.now.v)}（${day(Z.now.t)}）`
      + (Z.now.t > Z.ext.t ? `，已从高点回落 ${dn.toFixed(2)} 个百分点` : "，仍在创新高")
      + `；回落到 ${f(need)} 就确认这一段见顶`
      + (willMark ? "，会标 ▼ 上修速度见顶。" : `（顶在 +${SW.L}% 以下${(Z.ext.v - Z.last) < SW.A ? "、涨幅不足 " + SW.A + " 个百分点" : ""}，不标箭头）。`);
  }
  el.style.display = "";
  el.textContent = "大波段进度（" + (state.src === "rt" ? "实时口径" : "清洗口径") + "）：" + lead + rest;
}

// 只标「速度见顶」——按修正的猛烈程度理解：
//   上修速度见顶 = 纯修正为正、二阶导由正转负（上修最快的时候过去了）→ 蓝色 ▼，标在价格上方
//   下修速度见顶 = 纯修正为负、二阶导由负转正（下修最猛的时候过去了，即纯修正的谷底）→ 橙色 ▲，标在价格下方
// 不标「速度见底」：上修中重新加快、下修中重新加剧。
// 三种口径：零点 = 二阶导穿过 0（不去噪）；确认点 = 去噪后状态翻转；事后 = 纯修正真正的局部高点（正）/ 低点（负）
// 图上每一次都标出来
// 大波段（折返）：纯修正从最近一个低点涨了 ≥ A、且顶部 ≥ +L% 之后，从顶部回落满 R → 确认「上修速度见顶」；
// 跌了 ≥ A、且谷底 ≤ −L% 之后，从谷底反弹满 R → 确认「下修速度见顶」（下修最猛的时候过去了）。
// R 取 2：略高于单周噪声的 95% 分位（1.5 个百分点）；A 取 4：约一个标准差（4.4）。按噪声定，不按收益挑。
// 只用当时已有的读数（待核实 / 缺周跳过）；确认那周就知道顶 / 底在哪周（回落前的极值）。
const SW = { R: 2, A: 4, L: 2 };
// 接缝处重新起算（2026-10-23）：2016-12 以前的超额修正和之后的纯修正各跑一遍折返，状态不跨接缝——
// 两种口径在接缝处差 1.5 个百分点，连着算会凭空多出一个 2017-05-12 ▲。纯修正段的标记与拼接之前完全相同。
function swings() {
  const segs = [WK.filter(r => r[SPL]), PURE].filter(s => s.length);
  let Z = null;
  const out = [];
  for (const rows of segs) { Z = zigzag(rows); out.push(...Z.out); }
  return { tops: out.filter(e => e.type === "top" && e.p.v >= SW.L && e.amp >= SW.A),
           bots: out.filter(e => e.type === "bot" && e.p.v <= -SW.L && e.amp >= SW.A),
           all: out, mode: Z.mode, ext: Z.ext, last: Z.last, now: Z.now };
}
function zigzag(rows) {
  const col = XI(), out = [];
  let mode = null, ext = null, last = null, hi = null, lo = null, now = null;
  for (let i = 0; i < rows.length; i++) {
    const v = rows[i][col], t = rows[i][0];
    if (v == null) continue;
    const cur = { t, v };
    now = cur;
    if (mode === null) {
      if (!hi || v > hi.v) hi = cur;
      if (!lo || v < lo.v) lo = cur;
      if (v <= hi.v - SW.R) { out.push({ type: "top", p: hi, c: cur, amp: NaN }); last = hi.v; mode = "down"; ext = cur; }
      else if (v >= lo.v + SW.R) { out.push({ type: "bot", p: lo, c: cur, amp: NaN }); last = lo.v; mode = "up"; ext = cur; }
      continue;
    }
    if (mode === "up") {
      if (v > ext.v) ext = cur;
      else if (v <= ext.v - SW.R) { out.push({ type: "top", p: ext, c: cur, amp: ext.v - last }); last = ext.v; mode = "down"; ext = cur; }
    } else {
      if (v < ext.v) ext = cur;
      else if (v >= ext.v + SW.R) { out.push({ type: "bot", p: ext, c: cur, amp: last - ext.v }); last = ext.v; mode = "up"; ext = cur; }
    }
  }
  return { out, mode, ext, last, now };
}

function markSets() {
  if (state.marks === "none") return null;
  const pt = (t, x13) => ({ t, px: pxAt(t), x13, date: day(t) });
  let up = [], dn = [];
  if (state.marks === "swing") {
    const Z = swings();
    const det = e => ({ ...pt(e.c.t, e.c.v), piv: day(e.p.t), pv: e.p.v, amp: e.amp, lag: Math.round((e.c.t - e.p.t) / (7 * 864e5)) });
    return { up: Z.tops.map(det).filter(p => p.px != null),
             dn: Z.bots.map(det).filter(p => p.px != null),
             piv: [...Z.tops, ...Z.bots].map(e => [e.p.t, e.p.v]) };
  }
  if (state.marks === "ex") {
    up = S().ex["修正速度高点"].events.filter(e => e.x13 > 0).map(e => pt(tsOf(e.date), e.x13));
    dn = S().ex["修正速度低点"].events.filter(e => e.x13 < 0).map(e => pt(tsOf(e.date), e.x13));
  } else {
    const sign = state.marks === "zero"
      ? i => { const v = WK[i][AC()]; return v == null ? 0 : Math.sign(v); }
      : i => { const c = S().phase[i]; return c === "A" || c === "D" ? 1 : c === "B" || c === "C" ? -1 : 0; };
    let prev = 0;
    for (let i = 0; i < WK.length; i++) {
      const s = sign(i), x = WK[i][XI()];
      if (s < 0 && prev > 0 && x > 0) up.push(pt(WK[i][0], x));
      if (s > 0 && prev < 0 && x < 0) dn.push(pt(WK[i][0], x));
      if (s !== 0) prev = s;
    }
  }
  return { up: up.filter(p => p.px != null), dn: dn.filter(p => p.px != null) };
}
const MARK_TXT = {
  swing: ["上修速度见顶确认（大波段：涨 ≥ 4 个百分点、顶 ≥ +2% 后回落 2 个百分点）", "下修速度见顶确认（大波段：跌 ≥ 4 个百分点、底 ≤ −2% 后反弹 2 个百分点）"],
  zero: ["上修速度见顶（纯修正 > 0，二阶导由正转负）", "下修速度见顶（纯修正 < 0，二阶导由负转正）"],
  conf: ["上修速度见顶确认（纯修正 > 0，二阶导跌破 −阈值）", "下修速度见顶确认（纯修正 < 0，二阶导升破 +阈值）"],
  ex: ["上修速度真实高点（纯修正峰值，事后）", "下修速度真实高点（纯修正谷底，事后）"],
};

const chart = echarts.init($("#chart"), null, { renderer: "canvas" });
// ECharts 会拦截图内滚轮的默认行为，提前截住事件，让浏览器滚动页面。
for (const type of ["wheel", "mousewheel"]) {
  chart.getDom().addEventListener(type, event => event.stopPropagation(), { capture: true, passive: true });
}

// 实时口径里当时没有新读数的周（FactSet 停刊 / 待核实 / 没写市盈率）：画事后补的值，空心柱，不进信号
const XF = 17, ISSUED = 18, SPL = 19;   // SPL：2016-12 以前接上去的超额修正
const PURE = WK.filter(r => !r[SPL]);
const SPL_END = WK.some(r => r[SPL]) ? WK.filter(r => r[SPL]).pop()[0] : null;
const FM = new Map(WK.map(r => [r[0], r[XF]]));
function hollow(kind, pos, neg) {
  if (state.src !== "rt") return [];
  const n = state.win, out = [];
  for (const r of WK) {
    if (kind === "x" ? r[XI()] != null : r[AC()] != null) continue;
    let v = r[XF];
    if (kind === "a") { const b = FM.get(r[0] - n * 7 * 864e5); v = v == null || b == null ? null : Math.round((v - b) * 100) / 100; }
    if (v == null) continue;
    const c = v > 0 ? pos : neg;
    out.push({ value: [r[0], v], itemStyle: { color: "transparent", borderColor: c, borderWidth: 1 } });
  }
  return out;
}
function bars(col, pos, neg) {
  return WK.filter(r => r[col] != null).map(r => ({ value: [r[0], r[col]],
    itemStyle: { color: r[SPL] ? alpha(r[col] > 0 ? pos : neg, 0.4) : r[col] > 0 ? pos : neg } }));
}

function option() {
  const ink = css("--ink"), ink2 = css("--ink-2"), ink3 = css("--ink-3"), border = css("--border"), grid = css("--grid");
  const pos = css("--pos"), neg = css("--neg"), growth = css("--growth");
  const name = NAME[state.idx];
  const M = markSets();
  LASTM = M;
  const mUp = M ? M.up.map((p, i) => [p.t, p.px, i]) : [], mDn = M ? M.dn.map((p, i) => [p.t, p.px, i]) : [];
  // 事后高 / 低点同时标在「速度」那张图上，能直接看到是纯修正的峰 / 谷
  const sTop = M && M.piv ? M.piv : M && state.marks === "ex" ? [...M.up, ...M.dn].map(p => [p.t, p.x13]) : [];
  const ax = { axisLine: { lineStyle: { color: border } }, axisTick: { show: false },
    axisLabel: { color: ink3, fontSize: 11 }, splitLine: { lineStyle: { color: grid } } };
  const G = [{ top: 50, height: "33.4%" }, { top: "46%", height: "12%" }, { top: "64.5%", height: "12%" }, { top: "83%", height: "10%" },
             { top: "39.1%", height: "3.6%" }]
    .map(g => ({ left: 64, right: 48, ...g }));
  const xa = i => ({ type: "time", gridIndex: i, min: X0, max: X1, ...ax, splitLine: { show: false },
    axisLabel: i !== 3 ? { show: false } : { color: ink3, fontSize: 11 }, ...(i === 4 ? { axisLine: { show: false } } : {}) });
  // 涨跌拆分：2020 年 ±30% 会把全图压扁，纵轴同样截在 95 分位附近
  const earn = css("--earn"), val = css("--val");
  const DC = WK.map(r => [r[0], decomp(r)]);
  const dv = DC.flatMap(([, d]) => d ? [Math.abs(d.p), Math.abs(d.e), Math.abs(d.v)] : []).sort((a, b) => a - b);
  const capD = Math.ceil(dv[Math.floor(dv.length * 0.95)] / 5) * 5;
  const dcNow = lastDecomp();
  const pctAxis = (i, cap) => ({ type: "value", gridIndex: i, ...ax, splitNumber: 3,
    ...(cap ? { min: v => Math.max(Math.floor(v.min), -cap), max: v => Math.min(Math.ceil(v.max), cap) } : {}),
    axisLabel: { color: ink3, fontSize: 11, formatter: v => v + "%" } });
  // 二阶导全图会被 2020 年的 ±20~30% 尖峰压扁：纵轴截在 95 分位附近（放大到局部时按可见数据自适应）
  const av = WK.map(r => r[AC()]).filter(v => v != null).map(Math.abs).sort((a, b) => a - b);
  const cap = Math.ceil(av[Math.floor(av.length * 0.95)] / 2) * 2;
  const line = (y, dash) => ({ yAxis: y, lineStyle: { color: ink3, width: 1, type: dash ? "dashed" : "solid" } });
  const label = (text, top) => ({ text, left: 64, top, textStyle: { color: ink, fontSize: 12, fontWeight: 600 } });
  const mark = (data, down, color) => ({ name: down ? "mark-up" : "mark-dn", type: "scatter", xAxisIndex: 0, yAxisIndex: 0, data,
    symbol: "triangle", symbolRotate: down ? 180 : 0, symbolSize: 12, symbolOffset: [0, down ? -11 : 11], z: 5, tooltip: { show: false },
    cursor: "pointer", emphasis: { scale: 1.5 },
    itemStyle: { color, borderColor: css("--surface"), borderWidth: 1 } });
  return {
    animation: false,
    backgroundColor: "transparent",
    title: [label(name, 4),
            { ...label("纯修正（左） {g|━ 明年EPS增速（右）}", "43%"),
              textStyle: { color: ink, fontSize: 11, fontWeight: 600, rich: { g: { color: growth } } } },
            label(`二阶导：纯修正 ${state.win} 周变化（加速度，%；${state.h > 0 ? `虚线 = ±${state.h} 去噪阈值；` : ""}全图纵轴截在 ±${cap}%）`, "61.5%"),
            { text: `标普500 13 周涨跌拆分（对数 %）：{e|■} 盈利（远期 EPS）  {v|■} 估值（远期市盈率）  — 线 = 指数涨跌（全图纵轴截在 ±${capD}%）`, left: 64, top: "80%",
              textStyle: { color: ink, fontSize: 12, fontWeight: 600, rich: { e: { color: earn, fontSize: 12 }, v: { color: val, fontSize: 12 } } } },
            ...(dcNow ? [{ text: `当前：{k|${dcNow.kind}}`, subtext: `标普 13 周 ${fmt(dcNow.p)} = 盈利 ${fmt(dcNow.e)} + 估值 ${fmt(dcNow.v)}`,
              right: 28, top: 4, itemGap: 2,
              textStyle: { color: ink2, fontSize: 13, fontWeight: 500, rich: { k: { color: dcNow.earn ? earn : val, fontSize: 16, fontWeight: 700 } } },
              subtextStyle: { color: ink3, fontSize: 11 } }] : [])],
    grid: G,
    axisPointer: { link: [{ xAxisIndex: "all" }], label: { backgroundColor: ink2 } },
    tooltip: {
      trigger: "axis", axisPointer: { type: "line", lineStyle: { color: ink3, type: "dashed" } },
      backgroundColor: css("--surface"), borderColor: border, textStyle: { color: ink, fontSize: 12 }, extraCssText: TIP,
      formatter: ps => {
        const t = ps[0].axisValue, iw = before(WK, t), px = pxAt(t);
        let h = `<b>${day(t)}</b><br>${name}：${px != null ? px.toLocaleString() : "—"}`;
        for (const [k, nm, c] of [["accel", "加速灯", "--earn"], ["top", "见顶灯", "--warn"]])
          if (litOn(k, day(t))) h += `<br><span style="color:${css(c)}">■</span> <b>${nm}亮</b>`;
        const sn = SEASON.get(day(t).slice(0, 7));
        if (sn) h += `<br><span style="color:${css(sn[1] ? "--earn" : "--ink-3")}">${sn[1] ? "■" : "□"}</span> ${sn[1] ? "<b>财报季灯亮</b>" : "财报季灯灭"}`;
        if (iw >= 0) {
          const w = WK[iw], x = w[XI()], a = w[AC()], ph = PH[S().phase[iw]];
          const dot = v => `<span style="color:${v > 0 ? pos : neg}">●</span>`;
          const voided = w[FLAG] && w[FLAG].includes("笔误");
          const why = w[FLAG] ? (voided ? "远期 EPS 单周变动 > 2%，判为笔误作废" : "远期 EPS 单周变动 > 2%，待核实") : !w[ISSUED] ? "FactSet 这周停刊" : "周报没写远期市盈率";
          h += (x == null && state.src === "rt" ? `<br><span style="color:${ink3}">本周没有新读数（${why}），信号维持上周；`
                + `空心柱是事后补的值 ${fmt(w[XF], 2)}（${w[FLAG] && !voided ? "下一期核实后" : "前后两期插值"}）</span>` : "")
             + `<br>${x == null ? "" : dot(x)} ${w[SPL] ? "超额修正" : "纯修正"}：<b>${fmt(x, 2)}</b>`
             + (w[SPL] ? `<br><span style="color:${ink3}">2016-12 以前的明年增速记录不足以计算纯修正，这里是超额修正：13 周变化 − 此前 3 年均值` + `</span>` : "")
             + `<br>${a == null ? "" : dot(a)} 二阶导（${state.win}周）：<b>${fmt(a, 2)}</b>`
             + (ph ? `<br>阶段：<b>${ph}</b>` : "")
             + `<br>远期EPS：${w[3]}`
             + (w[G_NEXT] != null ? `<br><span style="color:${growth}">━</span> ${GROWTH_NAME}：<b>${fmt(w[G_NEXT])}</b>` : "")
             + (w[FLAG] && state.src === "rt" ? `<br><span style="color:${ink2}">◇ ${w[FLAG]}</span>` : "")
             + (x == null && state.src === "rt" ? "" : `<br><span style="color:${ink3}">修正读数截至 ${day(w[0])} 周报（${state.src === "rt" ? "实时口径" : "清洗口径"}）</span>`)
             + (w[12] != null ? `<br><span style="color:${ink3}">= 远期 EPS 13 周 ${fmt(w[EI()], 2)} − 时间滚动 ${fmt(w[12], 2)}（按截至当周已记录的明年增速）</span>` : "");
          const yd = ydAt(t);
          if (yd) h += `<br><span style="color:${ink}">●</span> Yahoo 日度纯修正（${day(yd[0]).slice(5)}，90 天）：<b>${fmt(yd[1], 2)}</b>`;
          const dc = decomp(w);
          if (dc) h += `<br><b style="color:${dc.earn ? css("--earn") : css("--val")}">${dc.kind}</b>：标普 13 周 ${fmt(dc.p)} = 盈利 ${fmt(dc.e)}`
                     + (x != null && w[12] != null ? `（分析师上调 ${fmt(x)} + 时间滚动 ${fmt(w[12])}）` : "") + ` + 估值 ${fmt(dc.v)}`;
        }
        return h;
      },
    },
    xAxis: [xa(0), xa(1), xa(2), xa(3), xa(4)],
    yAxis: [
      { type: state.scale, gridIndex: 0, scale: true, ...ax,
        min: v => state.scale === "log" ? v.min * 0.96 : v.min - (v.max - v.min) * 0.04,
        max: v => state.scale === "log" ? v.max * 1.03 : v.max + (v.max - v.min) * 0.03,
        axisLabel: { color: ink3, fontSize: 11, showMinLabel: state.scale === "log", showMaxLabel: state.scale === "log",
                     customValues: state.scale === "log" ? state.ticks : undefined,
                     formatter: v => Math.round(v).toLocaleString() },
        axisTick: { show: false, customValues: state.scale === "log" ? state.ticks : undefined } },
      pctAxis(1), pctAxis(2, cap), pctAxis(3, capD),
      { ...pctAxis(1), position: "right", scale: true, splitLine: { show: false },
        axisLabel: { color: growth, fontSize: 11, formatter: v => v + "%" } },
      { type: "category", gridIndex: 4, data: LANES, axisLine: { show: false }, axisTick: { show: false }, axisPointer: { show: false },
        axisLabel: { color: ink2, fontSize: 11, interval: 0 }, splitLine: { show: false }, splitArea: { show: true, areaStyle: { color: [css("--surface-2"), css("--grid")] } } },
    ],
    dataZoom: [
      { type: "inside", xAxisIndex: [0, 1, 2, 3, 4], filterMode: "filter", zoomOnMouseWheel: false },
      { type: "slider", xAxisIndex: [0, 1, 2, 3, 4], bottom: 6, height: 22, filterMode: "filter",
        borderColor: border, borderRadius: 6, backgroundColor: "transparent", fillerColor: css("--band"),
        handleStyle: { color: css("--surface"), borderColor: pos }, moveHandleStyle: { color: alpha(pos, 0.35) },
        emphasis: { handleStyle: { borderColor: pos }, moveHandleStyle: { color: pos } },
        textStyle: { color: ink2 }, dataBackground: { lineStyle: { color: ink3, opacity: 0.6 }, areaStyle: { color: grid, opacity: 1 } },
        selectedDataBackground: { lineStyle: { color: pos }, areaStyle: { color: alpha(pos, 0.15) } },
        labelFormatter: v => day(v).slice(0, 7) },
    ],
    series: [
      { name, type: "line", xAxisIndex: 0, yAxisIndex: 0, data: PX[state.idx], showSymbol: false,
        lineStyle: { width: 1.6, color: css("--price") }, itemStyle: { color: css("--price") },
        markArea: state.hl ? { silent: true, itemStyle: { color: alpha(neg, 0.13) },
          label: { show: true, position: "insideTop", color: ink2, fontSize: 11, formatter: state.hl.label },
          data: [[{ xAxis: tsOf(state.hl.a) }, { xAxis: tsOf(state.hl.b) }]] } : undefined,
        areaStyle: { origin: "start", color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: alpha(pos, 0.16) }, { offset: 1, color: alpha(pos, 0) }]) } },
      mark(mUp, true, pos),
      mark(mDn, false, neg),
      { type: "scatter", xAxisIndex: 1, yAxisIndex: 1, data: sTop, symbol: "circle", symbolSize: 8, z: 5, tooltip: { show: false },
        itemStyle: { color: "transparent", borderColor: ink2, borderWidth: 2 } },
      { type: "scatter", xAxisIndex: 1, yAxisIndex: 1, symbol: "diamond", symbolSize: 9, z: 6, tooltip: { show: false },
        data: state.src === "rt" ? WK.filter(r => r[FLAG]).map(r => [r[0], 0]) : [],
        itemStyle: { color: css("--surface"), borderColor: ink, borderWidth: 1.4 } },
      { name: "Yahoo 日度", type: "line", xAxisIndex: 1, yAxisIndex: 1, z: 6, symbol: "circle", symbolSize: 4, tooltip: { show: false },
        lineStyle: { color: ink, width: 1.2 }, itemStyle: { color: ink }, data: YD },
      { name: "纯修正（事后值）", type: "bar", xAxisIndex: 1, yAxisIndex: 1, barMaxWidth: 6, barGap: "-100%", data: hollow("x", pos, neg) },
      { name: "纯修正", type: "bar", xAxisIndex: 1, yAxisIndex: 1, barMaxWidth: 6, barGap: "-100%", data: bars(XI(), pos, neg),
        markLine: { silent: true, symbol: "none", label: { show: false }, data: [line(0)] },
        markArea: SPL_END ? { silent: true, itemStyle: { color: css("--band") },
          label: { show: true, position: "insideTopLeft", color: ink3, fontSize: 11, formatter: "超额修正口径（纯修正 2016-12 起）" },
          data: [[{ xAxis: WK[0][0] }, { xAxis: SPL_END }]] } : undefined },
      { name: GROWTH_NAME, type: "line", xAxisIndex: 1, yAxisIndex: 4, data: GROWTH, showSymbol: false, z: 4,
        lineStyle: { color: growth, width: 1.8 }, itemStyle: { color: growth } },
      { name: "二阶导（事后值）", type: "bar", xAxisIndex: 2, yAxisIndex: 2, barMaxWidth: 6, barGap: "-100%", data: hollow("a", pos, neg) },
      { name: "二阶导", type: "bar", xAxisIndex: 2, yAxisIndex: 2, barMaxWidth: 6, barGap: "-100%", data: bars(AC(), pos, neg),
        markLine: { silent: true, symbol: "none", label: { show: false }, data: state.h > 0 ? [line(0), line(state.h, true), line(-state.h, true)] : [line(0)] } },
      { name: "盈利", type: "bar", stack: "dc", xAxisIndex: 3, yAxisIndex: 3, barMaxWidth: 6, itemStyle: { color: earn },
        data: DC.filter(([, d]) => d).map(([t, d]) => [t, d.e]),
        markLine: { silent: true, symbol: "none", label: { show: false }, data: [line(0)] } },
      { name: "估值", type: "bar", stack: "dc", xAxisIndex: 3, yAxisIndex: 3, barMaxWidth: 6, itemStyle: { color: val },
        data: DC.filter(([, d]) => d).map(([t, d]) => [t, d.v]) },
      { name: "三盏灯", type: "custom", xAxisIndex: 4, yAxisIndex: 5, clip: true, silent: true, tooltip: { show: false }, encode: { x: 0, y: 2 }, data: LANE_CELLS,
        renderItem: (_, api) => {
          const lane = api.value(2), [a, y] = api.coord([api.value(0), lane]), [b] = api.coord([api.value(1), lane]), h = api.size([0, 1])[1] * 0.66;
          const x = Math.round(a);     // 对齐整像素，相邻格子之间不留细缝
          return { type: "rect", shape: { x, y: y - h / 2, width: Math.max(Math.round(b) - x, 1), height: h }, style: { fill: css(lane ? "--earn" : "--warn") } };
        } },
      { name: "标普13周涨跌", type: "line", xAxisIndex: 3, yAxisIndex: 3, showSymbol: false, z: 4,
        lineStyle: { color: ink, width: 1.2 }, itemStyle: { color: ink }, data: DC.filter(([, d]) => d).map(([t, d]) => [t, d.p]) },
    ],
  };
}

// 对数轴默认只在 10 的整数次幂标刻度：按当前可见区间挑 4~8 个整数刻度
function niceLogTicks(lo, hi) {
  const sets = [[1], [1, 2, 5], [1, 1.5, 2, 3, 5, 7], [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8]];
  let best = [];
  for (const m of sets) {
    const t = [];
    for (let e = Math.floor(Math.log10(lo)) - 1; e <= Math.ceil(Math.log10(hi)); e++)
      for (const k of m) { const v = k * 10 ** e; if (v >= lo && v <= hi) t.push(v); }
    best = t;
    if (t.length >= 4) break;
  }
  return best;
}
function updateTicks() {
  if (state.scale !== "log") return;
  const dz = chart.getOption()?.dataZoom?.[0], p = PX[state.idx];
  const a = dz?.startValue ?? p[0][0], b = dz?.endValue ?? p[p.length - 1][0];
  let lo = Infinity, hi = -Infinity;
  for (const r of p) if (r[0] >= a && r[0] <= b) { lo = Math.min(lo, r[1]); hi = Math.max(hi, r[1]); }
  state.ticks = isFinite(lo) ? niceLogTicks(lo * 0.96, hi * 1.03) : [];
  chart.setOption({ yAxis: [{ axisLabel: { customValues: state.ticks }, axisTick: { customValues: state.ticks } }] });
}

let quiet = false;  // 程序触发的缩放不清掉区间按钮的高亮
function render(keepZoom = true) {
  const mi = document.getElementById("markinfo"); if (mi) mi.style.display = "none";
  const z = keepZoom ? chart.getOption()?.dataZoom?.[0] : null;
  chart.setOption(option(), true);
  if (z) { quiet = true; chart.dispatchAction({ type: "dataZoom", start: z.start, end: z.end }); quiet = false; }
  updateTicks();
  lightCards();
  tiles();
  legend();
  brRender();
  csRender();
  eaRender();
}

function setRange(years) {
  const end = PX[state.idx][PX[state.idx].length - 1][0];
  quiet = true;
  if (+years === 0) chart.dispatchAction({ type: "dataZoom", start: 0, end: 100 });
  else chart.dispatchAction({ type: "dataZoom", startValue: end - years * 365.25 * 864e5, endValue: end });
  quiet = false;
}

function seg(id, fn) {
  $(id).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $(id).querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b));
    fn(b.dataset.v);
  });
}
seg("#idx", v => { state.idx = v; render(); });
seg("#src", v => { state.src = v; render(); });
seg("#scale", v => { state.scale = v; render(); });
seg("#win", v => { state.win = +v; render(); });
seg("#hys", v => { state.h = +v; render(); });
seg("#range", v => setRange(v));
seg("#marks", v => { state.marks = v; render(); });
seg("#brwin", v => { state.brn = v; brRender(); });
// ---------- 净下调但纳指上涨：五类原因 ----------
function csRender() {
  const C = D.causes;
  if (!C) { $("#causes").style.display = "none"; return; }
  const E = C.episodes, n = C.cats[0].n, up = E.filter(e => e.main);
  $("#cs-intro").innerHTML = `2013-07 以来，修正（2016-12 以前为超额修正，之后为纯修正）连续 6 周以上为负的区间共 ${E.length} 段，`
    + `纳指在其中 ${up.filter(e => e.nq > 2).length} 段上涨、${up.filter(e => e.nq <= 2).length} 段基本持平、${E.length - up.length} 段下跌。`
    + `下面是对上涨 / 持平的 ${n} 段的归因：概率按主因次数平滑计算 =（主因次数 + 1）÷（${n} + ${C.cats.length}）。`
    + `<br>点区间按钮跳到主图上对应的行情（红色底标出区间）；实心 = 主因，空心 = 次因。`;
  const btn = (e, cls) => `<button class="ep ${cls}" data-a="${e.a}" data-b="${e.b}" title="${e.note}；纳指 ${sfmtPlain(e.nq)}，远期 EPS ${sfmtPlain(e.eps)}，市盈率 ${e.pe0} → ${e.pe1}">`
    + `${e.a.slice(0, 7)} → ${e.b.slice(0, 7)}　纳指 ${sfmtPlain(e.nq)}</button>`;
  $("#cs-list").innerHTML = C.cats.map(c => {
    const own = E.filter(e => e.main === c.k).map(e => btn(e, "")), sub = E.filter(e => e.sub.includes(c.k)).map(e => btn(e, "sub"));
    return `<div class="cause"><div class="hd"><span class="p">约 ${c.p}%</span><span class="nm">${c.name}</span>`
      + `<span class="ct">主因 ${c.n_main}/${c.n}，出现过 ${c.n_any}/${c.n}</span></div>`
      + `<div class="tx">${c.text}</div><div class="eps-btns">${own.concat(sub).join("")}</div></div>`;
  }).join("") + `<div class="cause"><div class="hd"><span class="nm">对照：净下调且纳指下跌</span></div>`
    + `<div class="eps-btns">${E.filter(e => !e.main).map(e => btn(e, "neg")).join("")}</div></div>`;
  $("#cs-foot").textContent = "区间数字（纳指涨跌、远期 EPS、市盈率）按数据现算；主因 / 次因是按当时公开背景的归纳，没有用模型检验。"
    + "各类常同时存在，按主因分配才加起来为 100%。10 段样本里每一段归错就差约 7 个百分点，只当大致排序看。悬停按钮看背景。";
}
const sfmtPlain = v => (v > 0 ? "+" : "") + v.toFixed(1) + "%";
function jumpTo(a, b, label) {
  state.hl = { a, b, label };
  render(false);
  const pad = 45 * 864e5;
  quiet = true;
  chart.dispatchAction({ type: "dataZoom", startValue: tsOf(a) - pad, endValue: Math.min(tsOf(b) + pad, X1) });
  quiet = false;
  $("#range").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", "false"));
  chart.getDom().scrollIntoView({ behavior: "smooth", block: "start" });
}
$("#cs-list").addEventListener("click", e => {
  const b = e.target.closest("button.ep"); if (!b) return;
  jumpTo(b.dataset.a, b.dataset.b, `净下调 ${b.dataset.a} → ${b.dataset.b}`);
});

// ---------- 上修广度 ----------
let brchart = null;
function brRender() {
  const B = D.breadth, box = $("#breadth");
  if (!B || !B.latest) { box.style.display = "none"; return; }
  box.style.display = "";
  const f = v => fmt(v, 1), pc = v => v == null ? "—" : Math.round(v) + "%";
  const V = brView(), L = V.L, W = V.W;
  let verdict;
  if (V.level === "down") verdict = `<b>整体在下修</b>：近 90 天全指数 ${f(L.all)}，前 10 大 ${f(L.top10)}，其余 ${f(L.rest)}。`;
  else {
    const head = { top: "偏集中在大公司", small: "中小公司上修更多", even: "大小公司同步上修" }[V.level];
    verdict = `<b>${head}</b>：市值前 10 大占指数盈利 ${pc(L.w10)}，贡献了 ${pc(L.share10)} 的上修金额（${V.ratio.toFixed(1)} 倍）；`
      + `其余 ${L.n - 10} 家${L.rest > 0 ? "也在上修" : "在下修"} ${f(L.rest)}，${pc(L.up)} 的公司上修超过 1%、${pc(L.dn)} 下修超过 1%。`;
  }
  verdict += `<br>最近 30 天其余公司 ${f(W[2].rest)}，之前两个 30 天 ${f(W[0].rest)}、${f(W[1].rest)}——`
    + { narrow: "<b>广度在收窄</b>（上修越来越靠大公司）。", wide: "<b>广度在变宽</b>。", flat: "大致持平。" }[V.trend]
    + ` 上修前 5：${L.lead.map(x => x.co).join("、")}，合计占 ${pc(L.lead5_share)}。`;
  $("#br-verdict").innerHTML = verdict;
  $("#br-sub").textContent = `Yahoo 成分股快照 ${L.date}，${L.n} 家公司；全指数近 90 天纯修正 ${f(L.all)}（和中图同一口径）。前 10 大：${L.top10_names.join(" ")}。`;
  // 三张表按选中的时间窗（近 30 / 60 / 90 天）
  const n = state.brn, H = (L.by && L.by[n]) || L;
  const sectors = H.sectors || [];
  $("#br-sector-h").textContent = `行业排名（近 ${n} 天，按纯修正率）`;
  $("#br-sector").innerHTML = `<thead><tr><th>排名</th><th>行业</th><th>公司数</th><th aria-sort="descending">${n} 天纯修正</th></tr></thead><tbody>`
    + (sectors.length ? sectors.map((x, i) => `<tr><td>${x.rev == null ? "—" : i + 1}</td><td>${x.name}</td><td>${x.n}</td><td>${sfmt(x.rev, 2)}</td></tr>`).join("")
                      : `<tr><td colspan="4" class="muted">暂无行业分类数据</td></tr>`)
    + `</tbody>`;
  const sectorNote = $("#br-sector-note"), covered = sectors.reduce((sum, x) => sum + x.n, 0);
  sectorNote.hidden = covered === 0 || covered === L.n;
  sectorNote.textContent = `行业分类覆盖 ${covered} / ${L.n} 家公司。`;
  $("#br-top-h").textContent = `${H.lead_dir}前 5 的公司（近 ${n} 天，按贡献的${H.lead_dir}金额）`;
  $("#br-top").innerHTML = `<tr><th>公司</th><th>市值排名</th><th>行业</th><th>${n} 天修正</th><th>占全部${H.lead_dir}金额</th></tr>`
    + H.lead.map(x => `<tr><td><b>${x.co}</b></td><td>${x.rank}</td><td>${x.sector || "—"}</td><td>${sfmt(x.rev)}</td><td>${pc(x.share)}</td></tr>`).join("")
    + `<tr><td class="muted">合计</td><td></td><td></td><td></td><td class="muted">${pc(H.lead5_share)}</td></tr>`;
  $("#br-size-h").textContent = `按市值分组（近 ${n} 天）`;
  $("#br-size").innerHTML = `<tr><th>市值排名</th><th>占指数盈利</th><th>${n} 天修正</th><th>中位数</th><th>上修>1%</th><th>占${H.lead_dir}金额</th></tr>`
    + H.size.map(x => `<tr${x.name === "Mag 7" ? ` class="sep" title="苹果 微软 谷歌 亚马逊 英伟达 Meta 特斯拉，和前 10 重叠"` : ""}><td>${x.name}</td><td>${pc(x.w)}</td><td>${sfmt(x.rev)}</td>`
        + `<td>${sfmt(x.med)}</td><td>${pc(x.up)}</td><td>${pc(x.share)}</td></tr>`).join("");
  const m7 = H.size.find(x => x.name === "Mag 7");
  $("#br-size-note").textContent = m7 ? `Mag 7 = 苹果、微软、谷歌、亚马逊、英伟达、Meta、特斯拉${m7.n < 7 ? `（快照里只找到 ${m7.n} 家）` : ""}，和「前 10」重叠，单独列出来对照。` : "";
  // 广度走势：前 10 大 / 其余公司的近 30 天修正（左轴），全部公司净广度（灰柱，右轴）
  const T = B.trend, el = $("#brchart");
  brchart = brchart || echarts.init(el, null, { renderer: "canvas" });
  const ink2 = css("--ink-2"), ink3 = css("--ink-3"), border = css("--border"), grid = css("--grid"), xs = T.map(t => tsOf(t.date));
  const ser = (k) => T.map((t, i) => [xs[i], t[k]]);
  brchart.setOption({
    animation: false, backgroundColor: "transparent",
    grid: { left: 44, right: 44, top: 34, bottom: 26 },
    legend: { top: 0, left: 0, itemWidth: 14, itemHeight: 8, textStyle: { color: ink2, fontSize: 11 } },
    tooltip: { trigger: "axis", backgroundColor: css("--surface"), borderColor: border, textStyle: { color: css("--ink"), fontSize: 12 }, extraCssText: TIP,
      formatter: ps => `截至 ${day(ps[0].axisValue)} 的近 30 天<br>` + ps.map(q => `${q.marker}${q.seriesName}：<b>${q.seriesName.startsWith("净广度") ? (q.value[1] > 0 ? "+" : "") + Math.round(q.value[1]) + " 个百分点" : fmt(q.value[1], 2)}</b>`).join("<br>") },
    xAxis: { type: "time", splitNumber: 3, axisLabel: { color: ink3, fontSize: 11, hideOverlap: true, formatter: v => day(v).slice(5) },
             axisLine: { lineStyle: { color: border } }, axisTick: { show: false }, splitLine: { show: false } },
    yAxis: [{ type: "value", axisLabel: { color: ink3, fontSize: 11, formatter: v => v + "%" }, splitLine: { lineStyle: { color: grid } } },
            { type: "value", axisLabel: { color: ink3, fontSize: 11 }, splitLine: { show: false } }],
    series: [
      { name: "净广度（右轴）", type: "bar", yAxisIndex: 1, barWidth: 10, data: ser("net"), itemStyle: { color: ink3, opacity: 0.3, borderRadius: [3, 3, 0, 0] } },
      { name: "前 10 大", type: "line", data: ser("top10"), symbol: "circle", symbolSize: 6, lineStyle: { width: 2.2, color: css("--pos") }, itemStyle: { color: css("--pos"), borderColor: css("--surface"), borderWidth: 1.5 } },
      { name: "其余公司", type: "line", data: ser("rest"), symbol: "circle", symbolSize: 6, lineStyle: { width: 2.2, color: css("--earn") }, itemStyle: { color: css("--earn"), borderColor: css("--surface"), borderWidth: 1.5 } },
    ],
  }, true);
  $("#br-trendnote").textContent = `线 = 近 30 天修正；灰柱 = 净广度：近 30 天修正 > +0.5% 的公司占比 − < −0.5% 的占比（全部 ${L.n} 家）。`
    + (T.length > 2 ? `前两个点取自 ${T[2].date} 那份快照里 60、30 天前的预期，之后每个交易日添一个点。2026-11 起「30 天前」用自己存的快照，更早用 Yahoo 的回看字段。` : "");
}

// ---------- 上修初期名单 ----------
function eaRender() {
  const E = D.early, box = $("#early");
  if (!E) { box.style.display = "none"; return; }
  box.style.display = "";
  const f = v => fmt(v, 1), R = E.rule, S = E.summary;
  const gc = g => g === "双确认" ? css("--earn") : g === "股价未动" ? css("--val") : css("--ink-3");
  const tag = g => g ? `<span class="tag" style="color:${gc(g)};background:${alpha(gc(g), 0.12)}">${g}</span>` : `<span class="muted">—</span>`;
  const cnt = g => E.list.filter(x => x.group === g).length;
  let sum = `快照 ${E.date}：${E.n_screened} 家里 <b>${E.list.length} 家</b>符合（${tag("双确认")} ${cnt("双确认")} 家、${tag("股价未动")} ${cnt("股价未动")} 家）。`;
  if (!E.price_ok) sum += "（股价没下载到，今天分不了组。）";
  const one = (g, st) => st.n_live
    ? `${tag(g)} ${st.n} 家：平均超额 <b>${f(st.ex_mean)}</b>（中位数 ${f(st.ex_med)}），跑赢 SPY ${st.win}/${st.n_live}，持有中位 ${st.days_med} 个交易日`
    : `${tag(g)} ${st.n} 家，还没走完一个交易日`;
  sum += `<br>跟踪（${E.log_start || E.date} 起，按第一次入选时的分组）：${one("双确认", S["双确认"])}；${one("股价未动", S["股价未动"])}。`
    + (S.all.n_live ? " 样本还小，至少 1~3 个月再比两组。" : "");
  $("#ea-sum").innerHTML = sum;
  $("#ea-rule").textContent = `规则：① 近 30 天远期 EPS 上修 ≥ ${R.r30}%　② 之前 60 天上修 ≤ ${R.pre}%（刚开始）　③ 近 30 天上调预测的分析师 ≥ ${R.up} 人且 ≥ 下调 × ${R.ratio}。`
    + `再按近 30 天股价分组：跑赢标普（${f(E.spx30)}）= 双确认（基本面拐点 + 股价趋势），没跑赢 = 股价未动。90 天股价只列出、不过滤。`
    + `每个交易日按最新快照筛一次并记下；入选后从下一个收盘算起，对照 SPY（含分红，和个股同口径）。`;
  $("#ea-list-h").textContent = `今天的名单（快照 ${E.date}）`;
  $("#ea-list").innerHTML = `<tr><th>公司</th><th>分组</th><th>市值排名</th><th>行业</th><th>近 30 天上修</th><th>之前 60 天</th><th>上调 / 下调</th><th>近 7 天上调</th><th>股价 30 天</th><th>股价 90 天</th><th>首次入选</th></tr>`
    + (E.list.length ? E.list.map(x => `<tr><td><b>${x.ticker}</b></td><td>${tag(x.group)}</td><td>${x.rank}</td><td>${x.sector || "—"}</td><td>${sfmt(x.r30)}</td><td>${sfmt(x.r_pre)}</td>`
        + `<td>${x.up} / ${x.dn}</td><td>${x.up7}</td><td>${sfmt(x.p30)}</td><td>${sfmt(x.p90)}</td><td>${x.first}</td></tr>`).join("")
       : `<tr><td class="muted" colspan="11">今天没有符合条件的公司</td></tr>`);
  $("#ea-track").innerHTML = `<tr><th>公司</th><th>分组</th><th>首次入选</th><th>上榜次数</th><th>最近一次</th><th>建仓（收盘）</th><th>入选后</th><th>同期 SPY</th><th>超额</th><th>交易日</th></tr>`
    + (E.track.length ? E.track.map(x => `<tr><td><b>${x.ticker}</b></td><td>${tag(x.group)}</td><td>${x.first}</td><td>${x.times}</td><td>${x.last}</td>`
        + (x.entry ? `<td>${x.entry}</td><td>${sfmt(x.ret)}</td><td>${sfmt(x.spx)}</td><td><b>${sfmt(x.ex)}</b></td><td>${x.days}</td>`
                   : `<td class="muted" colspan="5">等下一个收盘建仓</td>`) + `</tr>`).join("")
       : `<tr><td class="muted" colspan="10">还没有记录</td></tr>`);
}

// 点击红蓝三角 → 详情框：信号、确认日期、实际见顶 / 见底日期、之后纳指
let LASTM = null;
function showMark(kind, i) {
  const M = LASTM, el = $("#markinfo");
  if (!M) return;
  const up = kind === "mark-up", p = (up ? M.up : M.dn)[i];
  if (!p) return;
  const ink3 = css("--ink-3"), color = css(up ? "--pos" : "--neg"), sym = up ? "▼" : "▲";
  const name = { swing: up ? "上修速度见顶确认（大波段）" : "下修速度见顶确认（大波段）",
                 zero: up ? "上修速度见顶（二阶导零点）" : "下修速度见顶（二阶导零点）",
                 conf: up ? "上修速度见顶确认（二阶导跌破 −阈值）" : "下修速度见顶确认（二阶导升破 +阈值）",
                 ex: up ? "上修速度真实高点（事后）" : "下修速度真实低点（事后）" }[state.marks];
  const wk = n => Math.round(n / (7 * 864e5)), word = up ? "见顶" : "见底";
  let lines = [];
  if (state.marks === "ex") {
    lines.push(`实际${word}日期：<b>${p.date}</b>（纯修正 ${fmt(p.x13, 2)}）。这是事后才能确认的真实${up ? "高点" : "低点"}，当时并不知道。`);
  } else {
    lines.push(`确认日期：<b>${p.date}</b>（这一周周五的周报；当时纯修正 ${fmt(p.x13, 2)}）`);
    if (p.piv) {
      lines.push(`实际${word}日期：<b>${p.piv}</b>（纯修正 ${fmt(p.pv, 2)}）——确认晚了 ${p.lag} 周；此前${up ? "涨" : "跌"}了 ${p.amp.toFixed(1)} 个百分点`);
    } else {
      // 零点 / 确认点没有自带顶底：取确认日之前 26 周内最近的事后真实点
      const L = S().ex[up ? "修正速度高点" : "修正速度低点"].events.filter(e => e.date <= p.date && tsOf(p.date) - tsOf(e.date) <= 26 * 7 * 864e5);
      const e = L[L.length - 1];
      lines.push(e ? `实际${word}日期（事后看，确认日之前最近的真实${up ? "高点" : "低点"}）：<b>${e.date}</b>（纯修正 ${fmt(e.x13, 2)}）——确认晚了 ${wk(tsOf(p.date) - tsOf(e.date))} 周`
                   : `确认日之前 26 周内没有事后真实${up ? "高点" : "低点"}（多半是小周期的翻转）`);
    }
  }
  // 之后纳指（以确认周周五收盘为基准）
  const P = PX[state.idx], at = t => { const j = before(P, t); return j >= 0 ? P[j][1] : null; };
  const t0 = tsOf(p.date), p0 = at(t0), last = P[P.length - 1][0];
  const r = k => { const t1 = t0 + k * 7 * 864e5; if (t1 > last) return "—"; const v = at(t1); return v && p0 ? fmt(100 * (v / p0 - 1)) : "—"; };
  lines.push(`${NAME[state.idx]}：当周收盘 ${p0 ? p0.toLocaleString() : "—"}；之后 4 / 13 / 26 周 ${r(4)} / ${r(13)} / ${r(26)}`);
  el.innerHTML = `<p style="margin:0 0 4px"><b style="color:${color}">${sym} ${name}</b>`
    + `<span style="float:right;cursor:pointer;color:${ink3}" onclick="this.parentNode.parentNode.style.display='none'">✕ 关闭</span></p>`
    + lines.map(x => `<p>${x}</p>`).join("");
  el.style.display = "";
}
chart.on("click", p => { if (p.seriesName === "mark-up" || p.seriesName === "mark-dn") showMark(p.seriesName, p.data[2]); });

chart.on("datazoom", () => {
  updateTicks();
  if (!quiet) $("#range").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", "false"));
});

// Yahoo 日期是快照采集日；与纳指收盘日、FactSet 周报日期分别展示。
(function () {
  const F = D.fresh;
  const parts = new Intl.DateTimeFormat("en-CA", {timeZone:"Asia/Shanghai",year:"numeric",month:"2-digit",day:"2-digit"}).formatToParts(new Date());
  const part = t => parts.find(p => p.type === t).value;
  const today = Date.parse(`${part("year")}-${part("month")}-${part("day")}T00:00:00Z`);
  const ago = d => Math.round((today - Date.parse(d + "T00:00:00Z")) / 864e5);
  const weekdays = d => {
    let n = 0;
    for (let t = Date.parse(d + "T00:00:00Z") + 864e5; t <= today; t += 864e5) {
      const day = new Date(t).getUTCDay();
      if (day > 0 && day < 6) n++;
    }
    return n;
  };
  const a = ago(F.nasdaq), b = ago(F.factset), failed = F.nasdaq_fetch === "fallback";
  const yahooFailed = ["failed", "failure"].includes(F.yahoo_fetch);
  const stale = failed || yahooFailed || a > 4 || b > 9 || !F.yahoo || weekdays(F.yahoo) > 1;
  const el = $("#fresh");
  el.className = "fresh" + (stale ? " stale" : "");
  el.innerHTML = (yahooFailed ? "⚠ 本次 Yahoo 盈利快照抓取失败，沿用已有数据；" : "")
    + (failed ? "⚠ 本次纳指下载失败，沿用缓存：" : stale ? "⚠ 数据可能不是最新：" : "数据：")
    + `Yahoo 盈利快照采集截至 ${F.yahoo || "暂无"}${F.yahoo ? `（${ago(F.yahoo)} 天前）` : ""}；`
    + `纳指收盘截至 ${F.nasdaq}（${a} 天前），FactSet 周报截至 ${F.factset}（${b} 天前）；页面生成于 ${F.generated}（北京时间）。`
    + (F.factset_chart === F.factset ? "" : "　最新一期周报没读到今明两年 EPS 图，这期纯修正按正文市盈率算，误差略大。")
    + (stale ? "　双击 <b>盈利修正/更新修正页并打开.command</b> 刷新。" : "");
})();

render(false);
window.addEventListener("resize", () => { chart.resize(); brchart && brchart.resize(); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render());
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
