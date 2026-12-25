"""回看点必须来自自己存的快照；拆股、换财年、缺快照时要处理对。"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import breadth
import early


def row(ticker, eps, stale=9.0, shares=1000, price=100, end="2026-12-31", k=1.0):
    r = {"ticker": ticker, "price": price, "shares": shares, "currency": "USD", "eps_ccy": "USD", "0y_end": end}
    for p in ("0y", "+1y"):
        for lag in ("current", "7daysAgo", "30daysAgo", "60daysAgo", "90daysAgo"):
            r[f"{p}_{lag}"] = (eps if lag == "current" else stale) / k
    return r


class LookbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "yahoo").mkdir()

    def snap(self, day, *rows):
        path = self.root / "yahoo" / f"{day}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return str(path)

    def run_all(self, *paths):
        h = breadth.History()
        for p in paths:
            day, g = breadth.companies(p, h)
        return h, g.set_index("co")

    def test_own_snapshot_replaces_frozen_yahoo_field(self):
        a = self.snap("2026-11-02", row("AAA", 10))
        b = self.snap("2026-12-02", row("AAA", 10))     # Yahoo 仍说 30 天前是 9
        h, g = self.run_all(a, b)
        self.assertAlmostEqual(g.E_current.AAA / g.E_30daysAgo.AAA, 1)
        self.assertAlmostEqual(g.E_current.AAA / g.E_90daysAgo.AAA, 10 / 9)   # 没有 90 天前的快照 → 退回 Yahoo
        self.assertEqual((h.source[30], h.source[90]), (1.0, 0.0))

    def test_snapshot_too_far_from_nominal_day_is_not_used(self):
        _, g = self.run_all(self.snap("2026-10-28", row("AAA", 10)), self.snap("2026-12-02", row("AAA", 10)))
        self.assertAlmostEqual(g.E_30daysAgo.AAA, 9000)

    def test_fiscal_year_roll_and_new_member_fall_back(self):
        a = self.snap("2026-11-02", row("AAA", 10, end="2026-10-31"), row("BBB", 10))
        b = self.snap("2026-12-02", row("AAA", 20, stale=19, end="2027-10-31"), row("BBB", 10), row("CCC", 10))
        h, g = self.run_all(a, b)
        self.assertAlmostEqual(g.E_30daysAgo.AAA, 19000)
        self.assertAlmostEqual(g.E_30daysAgo.BBB, 10000)
        self.assertAlmostEqual(g.E_30daysAgo.CCC, 9000)
        self.assertEqual(list(g.own30[["AAA", "BBB", "CCC"]]), [0, 1, 0])

    def test_split_with_share_count_one_day_late(self):
        paths = [self.snap("2026-11-02", row("AAA", 80, 72, shares=100, price=800)),
                 self.snap("2026-12-01", row("AAA", 80, 72, shares=100, price=800)),
                 self.snap("2026-12-02", row("AAA", 80, 72, shares=100, price=800, k=8)),    # EPS 先调
                 self.snap("2026-12-03", row("AAA", 80, 72, shares=800, price=100, k=8))]    # 股本后调
        for n in (3, 4):
            _, g = self.run_all(*paths[:n])
            self.assertAlmostEqual(g.E_current.AAA, 8000)
            self.assertAlmostEqual(g.E_30daysAgo.AAA, 8000)
            self.assertAlmostEqual(g.cap.AAA, 80000)

    def test_large_real_revision_is_not_a_split(self):
        a = self.snap("2026-11-02", row("AAA", 20))
        b = self.snap("2026-12-02", row("AAA", 10))
        _, g = self.run_all(a, b)
        self.assertAlmostEqual(g.E_current.AAA / g.E_30daysAgo.AAA, .5)

    def test_early_log_keeps_old_rows_and_adds_yahoo_reading(self):
        log = self.root / "log.csv"
        old = ["date", "ticker", "group", "rank", "sector", "r30", "r_pre", "up", "dn", "up7", "p30", "p90", "spx30", "n_analysts"]
        log.write_text(",".join(old) + "\n2026-11-02,OLD,双确认,1,,0.05,0,5,0,5,,,,9\n")
        base = {"0y_up30": 5, "+1y_up30": 5, "0y_dn30": 0, "+1y_dn30": 0, "0y_up7": 1, "+1y_up7": 1, "0y_n": 9}
        paths = [self.snap("2026-11-02", {**row("AAA", 9), **base}, {**row("BBB", 10), **base}),
                 self.snap("2026-12-02", {**row("AAA", 10), **base}, {**row("BBB", 10), **base})]
        h = breadth.History()
        breadth.companies(paths[0], h)
        day, g = breadth.companies(paths[1], h)
        s = early.screen(day, g, pd.read_csv(paths[1]), None, breadth.companies(paths[1], h, own=False)[1])
        self.assertEqual(list(s.ticker), ["AAA"])        # BBB 只在冻结的 Yahoo 字段里上修
        with patch.object(early, "LOG", str(log)):
            early.record(day, s)
        rows = list(csv.DictReader(log.open()))
        self.assertEqual([r["ticker"] for r in rows], ["OLD", "AAA"])
        self.assertEqual((rows[0]["r30"], rows[0]["own30"]), ("0.05", ""))
        self.assertEqual((rows[1]["own30"], rows[1]["own90"], rows[1]["r30_yahoo"]), ("1", "0", "0.1111"))


if __name__ == "__main__":
    unittest.main()
