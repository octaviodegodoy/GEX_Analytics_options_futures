# -*- coding: utf-8 -*-
"""Checks for the hedge sizing command.

Run:  .venv/Scripts/python.exe test_hedge_calc.py

MT5 is stubbed, so these run without a terminal. The staleness guard gets the
most attention: a stale BOVA11 against a live WIN silently corrupts the
WIN/BOVA11 ratio and therefore every size the tool prints, and it has already
spoiled one real measurement.
Exits non-zero on any failure.
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import hedge_calc as hc
from kalman_price_mapper import futures_delta_per_bova_point

fails = []


def check(name, got, want, tol=None):
    if tol is not None:
        ok = bool(np.isfinite(got)) and abs(got - want) <= tol
    else:
        ok = (got == want)
    shown = f"{got:,.4f}" if isinstance(got, float) else repr(got)
    print(("  ok   " if ok else "  FAIL ") + f"{name}: {shown}"
          + (f" (want {want:,.4f} +/-{tol})" if tol is not None else f" (want {want!r})"))
    if not ok:
        fails.append(name)


# ----------------------------------------------------------------- MT5 stub
class _Info:
    def __init__(self, last, bid=0.0, ask=0.0, tick_value=1.0, tick_size=5.0):
        self.last, self.bid, self.ask = last, bid, ask
        self.trade_tick_value, self.trade_tick_size = tick_value, tick_size


class _Tick:
    def __init__(self, age_s):
        self.time = datetime.now().timestamp() - age_s


class FakeMT5:
    def __init__(self, win=178720.0, bova=175.0, win_age=1, bova_age=1, tick_size=5.0):
        self._i = {"WINZ26": _Info(win, tick_size=tick_size),
                   "BOVA11": _Info(bova, bid=bova - 0.01, ask=bova + 0.01)}
        self._t = {"WINZ26": _Tick(win_age), "BOVA11": _Tick(bova_age)}

    def symbol_info(self, s):
        return self._i.get(s)

    def symbol_info_tick(self, s):
        return self._t.get(s)


print("1. prices and the contract spec come from the terminal, not a constant")
px = hc._resolve_prices(FakeMT5(), "WINZ26", "BOVA11")
check("win", px["win"], 178720.0, tol=0)
check("bova is the mid", px["bova"], 175.0, tol=1e-9)
check("point value from tick_value/tick_size", px["point_value"], 0.20, tol=1e-12)
# a contract with a different tick spec must not silently use 0.20
px_alt = hc._resolve_prices(FakeMT5(tick_size=1.0), "WINZ26", "BOVA11")
check("respects a different tick size", px_alt["point_value"], 1.0, tol=1e-12)

print("\n2. a stale ETF against a live future is flagged")
fresh = hc._resolve_prices(FakeMT5(win_age=2, bova_age=5), "WINZ26", "BOVA11")
check("both trading -> not stale", fresh["stale"], False)
stale = hc._resolve_prices(FakeMT5(win_age=2, bova_age=1800), "WINZ26", "BOVA11")
check("ETF 30 min behind -> stale", stale["stale"], True)
both_old = hc._resolve_prices(FakeMT5(win_age=1800, bova_age=1900), "WINZ26", "BOVA11")
check("both quiet (market shut) -> not flagged", both_old["stale"], False)

print("\n3. missing or unpriced symbols raise rather than return nonsense")
for bad, label in ((FakeMT5(win=0.0), "no WIN price"),
                   (FakeMT5(bova=0.0), "no BOVA11 price")):
    try:
        if label == "no BOVA11 price":
            bad._i["BOVA11"] = _Info(0.0)
        hc._resolve_prices(bad, "WINZ26", "BOVA11")
        check(f"{label} raises", "returned", "RuntimeError")
    except RuntimeError:
        check(f"{label} raises", True, True)
try:
    hc._resolve_prices(FakeMT5(), "NOPE", "BOVA11")
    check("unknown symbol raises", "returned", "RuntimeError")
except RuntimeError:
    check("unknown symbol raises", True, True)

print("\n4. candidates are filtered and ordered by distance from spot")
chain = pd.DataFrame({
    "Ticker": ["P175", "P176", "P160", "P174", "C175", "P177_EXP", "P175_THIN"],
    "Tipo": ["PUT", "PUT", "PUT", "PUT", "CALL", "PUT", "PUT"],
    "Strike": [175.0, 176.0, 160.0, 174.0, 175.0, 177.0, 175.0],
    "Delta": [-0.47, -0.52, -0.05, -0.42, 0.50, -0.60, -0.01],
    "IV": [0.34, 0.36, 0.40, 0.34, 0.33, 0.30, 0.50],
    "DTE": [4, 9, 4, 4, 4, 0, 4],
})
c = hc.candidates(chain, 175.0, "put", max_dte=60, top=10)
check("calls excluded", "C175" in set(c.Ticker), False)
check("expired leg excluded", "P177_EXP" in set(c.Ticker), False)
check("negligible delta excluded", "P175_THIN" in set(c.Ticker), False)
check("nearest strike first", c.Ticker.iloc[0], "P175")
check("far strike still listed", "P160" in set(c.Ticker), True)
check("top limits the list", len(hc.candidates(chain, 175.0, "put", 60, 2)), 2)
check("max_dte filters", "P176" in set(hc.candidates(chain, 175.0, "put", 5, 10).Ticker), False)

print("\n5. sizing, rounding and the residual")
fd = futures_delta_per_bova_point(1, 0.9868, 178720.0, 175.0, 0.20)
check("futures delta", fd, 201.54, tol=0.05)
t = hc.size_table(hc.candidates(chain, 175.0, "put", 60, 3), fd, 100)
r = t[t.ticker == "P175"].iloc[0]
check("shares = futures_delta / |delta|", r.shares, fd / 0.47, tol=1e-9)
check("rounded to whole lots", r.lots, 4)
check("tradeable = lots x 100", r.tradeable, 400)
check("residual is what is left at 400", r.residual_brl, fd - 400 * 0.47, tol=1e-9)
check("residual as a share of the leg", r.residual_pct,
      100 * (fd - 400 * 0.47) / fd, tol=1e-9)

print("\n6. lot_size 0 sizes in shares, with no rounding residual")
t0 = hc.size_table(hc.candidates(chain, 175.0, "put", 60, 1), fd, 0)
r0 = t0.iloc[0]
check("tradeable is the rounded share count", r0.tradeable, int(round(r0.shares)))
check("residual is under one share of delta", abs(r0.residual_brl) < 0.47, True)

print("\n7. beta provenance is always stated")
b, src = hc._resolve_beta(None, "WINZ26", 1.25)
check("override used", b, 1.25, tol=0)
check("and attributed", "command line" in src, True)
b2, src2 = hc._resolve_beta(None, "WINZ26", None)
check("default is 1.0", b2, 1.0, tol=0)
check("and cites the validation", "validated" in src2, True)
# the Kalman mapper fits the LEVEL beta, a different estimand; hedge sizing
# must not reach for it even when a connection is available
src = open("hedge_calc.py", encoding="utf-8").read()
check("no Kalman mapper call in the beta path",
      "build_ind_bova11_mapper" in src, False)

print("\n10. the delta band keeps deep ITM legs out")
banded = pd.DataFrame({
    "Ticker": ["P_ATM", "P_ITM", "P_DEEP", "P_WING", "P_DUST"],
    "Tipo": ["PUT"] * 5,
    "Strike": [175.0, 180.0, 190.0, 170.0, 160.0],
    "Delta": [-0.47, -0.75, -1.00, -0.20, -0.01],
    "IV": [0.34, 0.30, 0.28, 0.38, 0.45],
    "DTE": [4, 4, 4, 4, 4],
})
c = hc.candidates(banded, 175.0, "put", 60, 99)
check("at-the-money kept", "P_ATM" in set(c.Ticker), True)
check("delta exactly 0.75 kept (bound inclusive)", "P_ITM" in set(c.Ticker), True)
check("delta 1.00 excluded", "P_DEEP" in set(c.Ticker), False)
check("wing kept", "P_WING" in set(c.Ticker), True)
check("delta 0.01 excluded by the floor", "P_DUST" in set(c.Ticker), False)

print("\n11. the band is configurable in both directions")
tight = hc.candidates(banded, 175.0, "put", 60, 99, delta_max=0.50)
check("max 0.50 drops the 0.75 leg", "P_ITM" in set(tight.Ticker), False)
check("and keeps the ATM leg", "P_ATM" in set(tight.Ticker), True)
wide = hc.candidates(banded, 175.0, "put", 60, 99, delta_max=1.0)
check("max 1.0 admits the delta-1 leg", "P_DEEP" in set(wide.Ticker), True)
floor = hc.candidates(banded, 175.0, "put", 60, 99, delta_min=0.30)
check("min 0.30 drops the wing", "P_WING" in set(floor.Ticker), False)

print("\n12. a band that excludes everything returns empty, not nonsense")
none = hc.candidates(banded, 175.0, "put", 60, 99, delta_min=0.90, delta_max=0.95)
check("empty frame", len(none), 0)
check("and it is still a DataFrame", isinstance(none, pd.DataFrame), True)

print("\n13. the default band is -0.75..0.75")
check("DELTA_MAX", hc.DELTA_MAX, 0.75)
check("DELTA_MIN", hc.DELTA_MIN, 0.02)

print("\n14. a short position hedges with calls")
cc = hc.candidates(chain, 175.0, "call", 60, 5)
check("only calls", set(cc.Tipo), {"CALL"})
check("the call is found", cc.Ticker.iloc[0], "C175")

print("\n15. the command cannot place an order")
src = open("hedge_calc.py", encoding="utf-8").read()
check("no order_send anywhere", "order_send" in src, False)
check("no gex_monitor import", "gex_monitor" in src, False)

# ------------------------------------------------- broker availability stub
class _Opt:
    """A symbol as the terminal reports it."""
    def __init__(self, name, trade_mode=4, select=False, bid=0.0, ask=0.0,
                 volume_step=1.0, volume_min=1.0):
        self.name, self.trade_mode, self.select = name, trade_mode, select
        self.bid, self.ask = bid, ask
        self.volume_step, self.volume_min = volume_step, volume_min
        self.last = 0.0
        self.trade_tick_value, self.trade_tick_size = 1.0, 5.0


class BrokerMT5:
    """Only the symbols given exist; quotes appear once a symbol is selected."""
    def __init__(self, syms, quotes=None):
        self._s = {o.name: o for o in syms}
        self._q = quotes or {}
        self.selected, self.unselected = [], []

    def symbol_info(self, name):
        return self._s.get(name)

    def symbol_select(self, name, on):
        o = self._s.get(name)
        if o is None:
            return False
        o.select = on
        (self.selected if on else self.unselected).append(name)
        if on and name in self._q:
            o.bid, o.ask = self._q[name]
        return True


def _cands(*tickers):
    return pd.DataFrame({
        "Ticker": list(tickers),
        "Tipo": ["PUT"] * len(tickers),
        "Strike": [175.0] * len(tickers),
        "Delta": [-0.45] * len(tickers),
        "IV": [0.34] * len(tickers),
        "DTE": [4] * len(tickers),
    })


print("\n16. legs the broker does not offer are dropped")
m = BrokerMT5([_Opt("BOVAX175W1"), _Opt("BOVAX175W2")])
got, dropped = hc.enrich_tradability(m, _cands("BOVAX175W1", "GHOST", "BOVAX175W2"),
                                     want_quotes=False)
check("two legs survive", len(got), 2)
check("and the missing one is counted", dropped, 1)
check("the ghost is gone", "GHOST" in set(got.Ticker), False)

print("\n17. a symbol with trading disabled is dropped too")
m = BrokerMT5([_Opt("LIVE"), _Opt("DEAD", trade_mode=0)])
got, dropped = hc.enrich_tradability(m, _cands("LIVE", "DEAD"), want_quotes=False)
check("only the tradeable leg", list(got.Ticker), ["LIVE"])
check("counted as dropped", dropped, 1)

print("\n18. the order step comes from the symbol, not a 100-lot assumption")
# XP reports volume_step 1 and trade_contract_size 1.00 for BOVA11 options, so
# the hedge can be sized exactly instead of rounded to a hundred.
m = BrokerMT5([_Opt("STEP1", volume_step=1.0), _Opt("STEP100", volume_step=100.0)])
got, _ = hc.enrich_tradability(m, _cands("STEP1", "STEP100"), want_quotes=False)
check("step read per leg", list(got.step), [1.0, 100.0])
t = hc.size_table(got, 195.0, 0)              # 195 / 0.45 = 433.3 shares
check("step 1 sizes to the share", float(t.tradeable.iloc[0]), 433.0)
check("step 100 still rounds", float(t.tradeable.iloc[1]), 400.0)
check("and the exact size leaves almost nothing",
      abs(float(t.residual_pct.iloc[0])) < 0.2, True)

print("\n19. an explicit --lot-size still overrides the broker")
t = hc.size_table(got, 195.0, 100)
check("both legs round to 100", list(t.tradeable), [400.0, 400.0])

print("\n20. never size below the symbol's minimum volume")
m = BrokerMT5([_Opt("TINY", volume_step=100.0, volume_min=100.0)])
got, _ = hc.enrich_tradability(m, _cands("TINY"), want_quotes=False)
t = hc.size_table(got, 1.0, 0)                # 1 / 0.45 = 2.2 shares, rounds to 0
check("floored at volume_min", float(t.tradeable.iloc[0]), 100.0)

print("\n21. quotes are fetched by selecting, and Market Watch is left as found")
m = BrokerMT5([_Opt("WANTED"), _Opt("ALREADY", select=True, bid=1.80, ask=1.90)],
              quotes={"WANTED": (1.86, 1.93)})
got, _ = hc.enrich_tradability(m, _cands("WANTED", "ALREADY"),
                               want_quotes=True, settle=0)
check("only the unselected leg was subscribed", m.selected, ["WANTED"])
check("and it was unsubscribed again", m.unselected, ["WANTED"])
check("the leg the user already had is untouched",
      m.symbol_info("ALREADY").select, True)
check("bid picked up", float(got.set_index("Ticker").bid["WANTED"]), 1.86)
check("spread in percent of mid",
      float(got.set_index("Ticker").spread_pct["WANTED"]), 3.6939, tol=0.001)

print("\n22. --no-quotes subscribes nothing")
m = BrokerMT5([_Opt("Q1")], quotes={"Q1": (1.0, 1.1)})
got, _ = hc.enrich_tradability(m, _cands("Q1"), want_quotes=False)
check("nothing selected", m.selected, [])
check("spread unknown rather than invented",
      bool(np.isnan(float(got.spread_pct.iloc[0]))), True)

print("\n23. the subscription burst is capped")
# Mass selection has frozen this terminal before, so only the shortlist goes in.
many = [_Opt("S%02d" % i) for i in range(40)]
m = BrokerMT5(many)
hc.enrich_tradability(m, _cands(*[o.name for o in many]), want_quotes=True, settle=0)
check("at most MAX_QUOTE_SUBSCRIPTIONS", len(m.selected),
      hc.MAX_QUOTE_SUBSCRIPTIONS)
check("every one of them released", sorted(m.unselected), sorted(m.selected))

print("\n24. a one-sided quote is not reported as a spread")
m = BrokerMT5([_Opt("BIDONLY", select=True, bid=1.80, ask=0.0)])
got, _ = hc.enrich_tradability(m, _cands("BIDONLY"), want_quotes=True, settle=0)
check("no spread from a missing ask",
      bool(np.isnan(float(got.spread_pct.iloc[0]))), True)

print("\n25. crossing cost is half the spread times the size")
check("1.89/1.96 on 2,184", hc.cross_cost({"bid": 1.89, "ask": 1.96}, 2184), 76.44, tol=0.01)
check("no ask means unknown", bool(np.isnan(hc.cross_cost({"bid": 1.89, "ask": 0.0}, 100))), True)
check("crossed book means unknown", bool(np.isnan(hc.cross_cost({"bid": 2.0, "ask": 1.9}, 100))), True)
check("no quote fields at all", bool(np.isnan(hc.cross_cost({}, 100))), True)

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
