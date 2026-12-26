#!/bin/bash
# 双击我：同步 GitHub → 补抓 Yahoo 盈利快照 → 抓周报和行情 → 重算并打开页面
#
# 网络走 Veee 的系统代理（自动读端口）。没开代理或数据源暂时连不上时，用本地已有数据照样重算并打开，
# 页面顶上会写明数据截至哪天。

cd "$(dirname "$0")" || { echo "无法进入脚本所在目录"; exit 1; }

die() {
  echo
  echo "────────────────────────────────────────"
  echo "❌ $*"
  echo "────────────────────────────────────────"
  echo
  read -n 1 -s -r -p "按任意键关闭此窗口…"
  echo
  exit 1
}

echo "════════════════════════════════════════"
echo "  盈利修正 · 修正速度与纳指 · 更新并打开"
echo "  目录：$(pwd)"
echo "════════════════════════════════════════"
echo

PY="$(command -v python3 2>/dev/null)"
[ -n "$PY" ] || die "找不到 python3（xcode-select --install 后重试）"
"$PY" -c 'import pandas, numpy, scipy, fitz, yfinance' 2>/dev/null \
  || die "缺依赖。在终端里跑：$PY -m pip install --user pandas numpy scipy pymupdf yfinance"

# ---------- 代理：读系统代理（Veee）----------
if [ "$(scutil --proxy | awk '/HTTPEnable/{print $3}')" = "1" ]; then
  PORT="$(scutil --proxy | awk '/HTTPPort/{print $3}')"
  export https_proxy="http://127.0.0.1:$PORT" http_proxy="http://127.0.0.1:$PORT" EI_PROXY="http://127.0.0.1:$PORT"
  echo "① 代理：127.0.0.1:$PORT"
else
  echo "① ⚠️  没检测到系统代理（Veee 没开？）——FactSet / Yahoo 多半连不上，先用本地已有数据重算"
fi

# ---------- 同步 GitHub：正式快照和名单记录由 Actions 写；本地补抓另存 yahoo_local/ ----------
# 拉不下来（没开代理、网络慢、和本地改动冲突）就跳过，用本地已有数据照常生成
echo
if [ -d .git ] && [ "$(git rev-parse --abbrev-ref HEAD 2>/dev/null)" = "main" ]; then
  echo "② 同步 GitHub 上的快照和名单记录"
  BEFORE="$(git rev-parse -q --verify origin/main)"
  if GIT_TERMINAL_PROMPT=0 GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=20 \
     git pull --rebase --autostash -q origin main >pull_err.log 2>&1; then
    # 本地没提交的改动和拉下来的撞了：这些文件先用 GitHub 上的版本（下面重算会重新生成），本地改动留在 git stash 里
    CONFLICT="$(git diff --name-only --diff-filter=U)"
    if [ -n "$CONFLICT" ]; then
      echo "$CONFLICT" | while read -r f; do git checkout -q HEAD -- "$f"; done
      git reset -q
      echo "   ⚠️  本地未提交的改动和 GitHub 上的冲突，这些文件已换成 GitHub 版本（本地改动存在 git stash 里）："
      echo "$CONFLICT" | sed 's/^/      /'
    fi
    if [ "$BEFORE" = "$(git rev-parse origin/main)" ]; then
      echo "   已是最新"
    else
      echo "   拉下 $(git rev-list --count "$BEFORE"..origin/main) 个提交；最新快照 $(ls yahoo/20*.csv 2>/dev/null | tail -1 | xargs basename 2>/dev/null)"
    fi
  else
    git rebase --abort >/dev/null 2>&1
    echo "   ⚠️  同步失败，用本地已有数据继续：$(grep -v '^\s*$' pull_err.log | tail -1)"
  fi
  rm -f pull_err.log
else
  echo "② 同步 GitHub：不在 main 分支，跳过"
fi

# ---------- Yahoo：先采集再重算；本地目录不与 GitHub 同名文件冲突 ----------
echo
echo "③ Yahoo 盈利快照：今天没有就本地补抓（约 1～3 分钟）"
if "$PY" yahoo_snapshot.py --local >yahoo_snapshot.log 2>&1; then
  export REV_YAHOO_FETCH="$(sed -n 's/^SNAPSHOT_STATUS \([^ ]*\).*/\1/p' yahoo_snapshot.log | tail -1)"
  tail -3 yahoo_snapshot.log | sed 's/^/   /'
else
  export REV_YAHOO_FETCH=failed
  echo "   ⚠️  Yahoo 盈利快照抓取失败，沿用已有快照："
  tail -3 yahoo_snapshot.log | sed 's/^/      /'
fi

# ---------- 抓数据（失败不中断，用已有数据继续）----------
echo
echo "④ 抓新周报（只抓本地还没有的；FactSet 限流时会自动等）"
NEW="$("$PY" fetch_factset.py --new 2>&1 | grep -E " hub|Traceback|Error")"
if [ -n "$NEW" ]; then echo "$NEW" | sed 's/^/   /'; else echo "   没有新周报（本周的可能还没发布，下次双击会再试）"; fi

# 每次双击都刷新纳指；必须在 speed.py 读缓存之前完成。

# ---------- 重算 ----------
echo
echo "⑤ 重算"
set -o pipefail
"$PY" parse_factset.py >/dev/null 2>run_err.log         || die "解析周报失败：$(tail -3 run_err.log)"
echo "   周报解析完成（最新一期 $(tail -1 factset_weekly.csv | cut -d, -f1)）"
# 读周报图里的历年 EPS；没装识别库或没读出来时，那几期用正文市盈率推算，不中断
if "$PY" chart_eps.py >chart_eps.log 2>&1; then tail -1 chart_eps.log | sed 's/^/   /'; else echo "   ⚠️  读图失败，用正文口径继续：$(tail -1 chart_eps.log)"; fi
if grep -q CHART_FALLBACK chart_eps.log; then
  echo "   ⚠️  有 $(grep -c CHART_FALLBACK chart_eps.log) 期图没读出来，用正文口径代替。没装识别库的话：$PY -m pip install --user rapidocr-onnxruntime==1.2.3"
fi
"$PY" analyze.py >/dev/null 2>>run_err.log              || die "analyze.py 失败：$(tail -3 run_err.log)"
"$PY" realtime.py 2>>run_err.log | tail -1 | sed 's/^/   实时口径：/' || die "realtime.py 失败：$(tail -3 run_err.log)"
"$PY" -c 'import make_chart; make_chart.nasdaq(force=True)' 2>>run_err.log | tail -1 | sed 's/^/   纳指行情：/' || die "纳指更新失败且没有可用缓存：$(tail -3 run_err.log)"
NQ_FALLBACK=0
if grep -q 'PRICE_FALLBACK 纳指' run_err.log; then NQ_FALLBACK=1; fi
"$PY" speed.py >/dev/null 2>>run_err.log                || die "speed.py 失败：$(tail -3 run_err.log)"
REV_NASDAQ_FALLBACK="$NQ_FALLBACK" "$PY" make_chart.py 2>>run_err.log | grep html | sed 's/^/   生成：/' || die "make_chart.py 失败：$(tail -3 run_err.log)"
set +o pipefail
if grep -q PRICE_FALLBACK run_err.log; then
  echo "   ⚠️  行情下载有失败，本次使用了缓存（截至日期见页面顶部）："
  grep PRICE_FALLBACK run_err.log | sed 's/^/      /'
fi

# ---------- 打开 ----------
echo
[ -f 修正速度与纳指.html ] || die "没有生成 修正速度与纳指.html"
echo "⑥ 打开网页"
[ "$NO_OPEN" = "1" ] || open 修正速度与纳指.html || die "打不开，手动双击同目录的 修正速度与纳指.html"
echo
if grep -q PRICE_FALLBACK run_err.log || [ "$REV_YAHOO_FETCH" = failed ]; then
  echo "⚠️  页面已生成，但行情或 Yahoo 盈利快照更新有失败，请留意页面的数据截至日。日志：run_err.log、yahoo_snapshot.log。"
else
  echo "✅ 完成。此窗口可以关掉了。"
fi
read -n 1 -s -r -t 15 -p "按任意键关闭（15 秒后自动关闭）…"
echo
