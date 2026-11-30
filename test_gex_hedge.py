# -*- coding: utf-8 -*-
"""Checks for the delta-neutral hedge legs (GEX_DELTA_NEUTRAL_HEDGE).

Run:  python test_gex_hedge.py

MT5 is stubbed throughout: no request in this file reaches a terminal. The
tests pin the sequence that keeps an unhedged position from standing --
plan first, WIN order, option leg, unwind on failure -- and that legs are
closed when their WIN side is gone.
Exits non-zero on any failure.
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import constants
import gex_hedge as gh
import hedge_calc as hc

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
class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeMT5:
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    POSITION_TYPE_BUY, POSITION_TYPE_SELL = 0, 1
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL = 10009, 10010

    def __init__(self, fail_symbols=(), positions=None):
        self.sent = []
        self.selected = []
        self.fail_symbols = set(fail_symbols)
        self.positions = list(positions or [])
        self._next = 1000
        self.info = {
            "WINZ26": _Obj(filling_mode=3, option_right=None, bid=178700.0, ask=178705.0),
            "BOVAX175W1": _Obj(filling_mode=3, option_right=1, bid=1.89, ask=1.96),  # put
            "BOVAL175W1": _Obj(filling_mode=3, option_right=0, bid=2.10, ask=2.16),  # call
        }

    def symbol_info(self, s):
        return self.info.get(s)

    def symbol_info_tick(self, s):
        i = self.info.get(s)
        return _Obj(bid=i.bid, ask=i.ask, time=datetime.now().timestamp()) if i else None

    def symbol_select(self, s, on):
        self.selected.append((s, on))
        return True

    def positions_get(self, symbol=None):
        return [p for p in self.positions if symbol is None or p.symbol == symbol]

    def last_error(self):
        return (1, "stub")

    def order_send(self, req):
        self.sent.append(dict(req))
        if req["symbol"] in self.fail_symbols:
            return _Obj(retcode=10006, comment="Request rejected", volume=0.0,
                        price=0.0, order=0)
        self._next += 1
        if "position" in req:   # a close removes the position
            self.positions = [p for p in self.positions if p.ticket != req["position"]]
        return _Obj(retcode=self.TRADE_RETCODE_DONE, comment="done",
                    volume=req["volume"], price=req["price"], order=self._next)


def _pos(ticket, symbol, typ, volume, magic):
    return _Obj(ticket=ticket, identifier=ticket, symbol=symbol, type=typ,
                volume=volume, magic=magic, price_current=0.0)


WIN_MAGIC = constants.GEX_MAGIC_NUMBER
H_MAGIC = constants.GEX_HEDGE_MAGIC_NUMBER

PLAN = {
    "ticker": "BOVAX175W1", "side": "put", "strike": 175.0, "dte": 4,
    "delta": -0.468, "iv": 0.344, "units": 437.0, "step": 1.0, "vol_min": 1.0,
    "bid": 1.89, "ask": 1.96, "spread_pct": 3.6, "residual_pct": 0.0,
    "futures_delta": 204.24, "delta_per_contract": 204.24,
    "win_contracts": 1.0, "beta": 1.0, "win": 178765.0, "bova": 175.06,
}


print("\n1. the parameter exists and ships off")
check("GEX_DELTA_NEUTRAL_HEDGE defaults False", constants.GEX_DELTA_NEUTRAL_HEDGE, False)
check("hedge magic differs from the WIN magic", H_MAGIC != WIN_MAGIC, True)
check("unwind on failure defaults True", constants.GEX_HEDGE_UNWIND_ON_FAIL, True)

print("\n2. off means the WIN order goes out exactly as before")
called = []
_orig = hc.plan_hedge
hc.plan_hedge = lambda *a, **k: called.append(1) or (dict(PLAN), None)
check("(None, None) when off", gh.plan_if_enabled(FakeMT5(), "WINZ26", 1, True, enabled=False),
      (None, None))
check("and nothing was planned", called, [])

print("\n3. on: a good leg is returned as the plan")
plan, why = gh.plan_if_enabled(FakeMT5(), "WINZ26", 1, True, enabled=True)
check("plan returned", plan is not None and plan["ticker"], "BOVAX175W1")
check("no reason", why, None)

print("\n4. on: a wide or one-sided leg blocks the WIN order")
hc.plan_hedge = lambda *a, **k: (dict(PLAN, spread_pct=42.4), None)
plan, why = gh.plan_if_enabled(FakeMT5(), "WINZ26", 1, True, enabled=True)
check("no plan for a 42% spread", plan, None)
check("reason names the limit", "GEX_HEDGE_MAX_SPREAD_PCT" in (why or ""), True)
hc.plan_hedge = lambda *a, **k: (dict(PLAN, spread_pct=float("nan"), ask=0.0), None)
plan, why = gh.plan_if_enabled(FakeMT5(), "WINZ26", 1, True, enabled=True)
check("no plan without a two-sided quote", plan, None)
hc.plan_hedge = lambda *a, **k: (None, "no option chain available")
plan, why = gh.plan_if_enabled(FakeMT5(), "WINZ26", 1, True, enabled=True)
check("planner's own refusal passes through", why, "no option chain available")
hc.plan_hedge = _orig

print("\n5. size scales with the contracts that filled")
check("1 contract", gh.units_for(PLAN, 1), 436.0)        # 204.24 / 0.468 = 436.4
check("3 contracts", gh.units_for(PLAN, 3), 1309.0)      # 1309.2
check("step 100 rounds", gh.units_for(dict(PLAN, step=100.0), 1), 400.0)
check("never below vol_min", gh.units_for(dict(PLAN, vol_min=500.0), 1), 500.0)

print("\n6. the option leg is a BUY at the ask, fill-or-kill, under the hedge magic")
m = FakeMT5()
fill, why = gh.open_hedge(m, PLAN, 2, True)
r = m.sent[-1]
check("filled", fill is not None, True)
check("symbol", r["symbol"], "BOVAX175W1")
check("buy, never sell to open", r["type"], m.ORDER_TYPE_BUY)
check("at the ask", r["price"], 1.96)
check("size for 2 contracts", r["volume"], 873.0)
check("hedge magic", r["magic"], H_MAGIC)
check("fill-or-kill", r["type_filling"], m.ORDER_FILLING_FOK)
check("selected for trading", ("BOVAX175W1", True) in m.selected, True)

print("\n7. leg fills: the WIN position stands")
m = FakeMT5(positions=[_pos(501, "WINZ26", 0, 1.0, WIN_MAGIC)])
check("after_fill True", gh.after_fill(m, PLAN, 1, True, "WINZ26", 501, WIN_MAGIC, 5, "BUY"), True)
check("only the option order was sent", [q["symbol"] for q in m.sent], ["BOVAX175W1"])

print("\n8. leg fails: the WIN order just opened is closed")
m = FakeMT5(fail_symbols={"BOVAX175W1"},
            positions=[_pos(501, "WINZ26", 0, 1.0, WIN_MAGIC),
                       _pos(400, "WINZ26", 0, 1.0, WIN_MAGIC)])   # an older long
stands = gh.after_fill(m, PLAN, 1, True, "WINZ26", 501, WIN_MAGIC, 5, "BUY")
check("after_fill False (unwound)", stands, False)
close = m.sent[-1]
check("close is a SELL of the long", close["type"], m.ORDER_TYPE_SELL)
check("against that exact ticket", close["position"], 501)
check("the older position is untouched", [p.ticket for p in m.positions], [400])

print("\n9. short WIN: unwind is a BUY")
m = FakeMT5(fail_symbols={"BOVAL175W1"},
            positions=[_pos(777, "WINZ26", 1, 2.0, WIN_MAGIC)])
stands = gh.after_fill(m, dict(PLAN, ticker="BOVAL175W1", delta=0.5), 2, False,
                       "WINZ26", 777, WIN_MAGIC, 5, "SELL")
check("unwound", stands, False)
check("close is a BUY", m.sent[-1]["type"], m.ORDER_TYPE_BUY)

print("\n10. leg fails and the unwind fails: reported as standing, unhedged")
m = FakeMT5(fail_symbols={"BOVAX175W1", "WINZ26"},
            positions=[_pos(501, "WINZ26", 0, 1.0, WIN_MAGIC)])
check("returns True so the monitor keeps managing it",
      gh.after_fill(m, PLAN, 1, True, "WINZ26", 501, WIN_MAGIC, 5, "BUY"), True)

print("\n11. reconcile: a put hedge goes when the long WIN is gone")
m = FakeMT5(positions=[_pos(9001, "BOVAX175W1", 0, 437.0, H_MAGIC),
                       _pos(9002, "BOVAL175W1", 0, 400.0, H_MAGIC),
                       _pos(777, "WINZ26", 1, 1.0, WIN_MAGIC)])      # short still open
closed = gh.reconcile(m, "WINZ26", WIN_MAGIC)
check("put leg closed", closed, [9001])
check("call leg kept, its short still stands",
      [p.ticket for p in m.positions if p.magic == H_MAGIC], [9002])
check("closed by selling", m.sent[-1]["type"], m.ORDER_TYPE_SELL)
check("at the bid", m.sent[-1]["price"], 1.89)

print("\n12. reconcile: nothing happens while both sides stand")
m = FakeMT5(positions=[_pos(9001, "BOVAX175W1", 0, 437.0, H_MAGIC),
                       _pos(501, "WINZ26", 0, 1.0, WIN_MAGIC)])
check("no closes", gh.reconcile(m, "WINZ26", WIN_MAGIC), [])
check("no orders", m.sent, [])

print("\n13. positions under other magics are never touched")
m = FakeMT5(positions=[_pos(1, "BOVAX175W1", 0, 100.0, 0),          # manual
                       _pos(2, "BOVAX175W1", 0, 100.0, WIN_MAGIC)])
check("close_hedges(all) closes nothing", gh.close_hedges(m, None, "test"), [])
check("no orders", m.sent, [])

print("\n14. end of window closes every leg")
m = FakeMT5(positions=[_pos(9001, "BOVAX175W1", 0, 437.0, H_MAGIC),
                       _pos(9002, "BOVAL175W1", 0, 400.0, H_MAGIC)])
check("both closed", sorted(gh.close_hedges(m, None, "end of window")), [9001, 9002])

print("\n15. hedge_calc stays read-only; only gex_hedge sends")
src = open("hedge_calc.py", encoding="utf-8").read()
check("no order_send in hedge_calc", "order_send" in src, False)
gsrc = open("gex_hedge.py", encoding="utf-8").read()
# the only plain SELL is sell_leg, and it always names the position it closes
check("gex_hedge never sells an option to open",
      gsrc.count('"type": mt5.ORDER_TYPE_SELL,') == 1
      and '"type": mt5.ORDER_TYPE_SELL,\n        "position": p.ticket' in gsrc, True)

print("\n16. the monitor sends no WIN order when hedging is on and no leg exists")
mon = open("gex_monitor.py", encoding="utf-8").read()
check("BUY gated", 'print(f"[GEX Hedge] BUY not sent: {_hedge_why}")' in mon, True)
check("SELL gated", 'print(f"[GEX Hedge] SELL not sent: {_hedge_why}")' in mon, True)
check("DCA gated", "[GEX Hedge] DCA not sent" in mon, True)
check("legs reconciled every loop", "gex_hedge.reconcile(_mt5, win_symbol, GEX_MAGIC_NUMBER)" in mon, True)
check("legs closed at end of window", 'gex_hedge.close_hedges(_mt5, None, "end of window")' in mon, True)

print("\n17. pick_best: near-neutral legs, cheapest to cross")
t = pd.DataFrame({
    "ticker": ["WIDE", "TIGHT", "OFF"],
    "residual_pct": [0.0, 0.0, 9.0],
    "cross_brl": [2607.0, 262.0, 10.0],
})
check("cheapest near-neutral leg", hc.pick_best(t).ticker, "TIGHT")
t2 = pd.DataFrame({"ticker": ["A", "B"], "residual_pct": [3.0, -0.5],
                   "cross_brl": [float("nan")] * 2})
check("no quotes: smallest residual", hc.pick_best(t2).ticker, "B")

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
