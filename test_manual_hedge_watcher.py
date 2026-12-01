# -*- coding: utf-8 -*-
"""Checks for manual_hedge_watcher.py with a stubbed terminal.

Run:  python test_manual_hedge_watcher.py

No request reaches MT5. The planner is stubbed too, so the tests pin the
watcher's own decisions: which positions it hedges, what it does when a leg
cannot be bought, and that legs follow the WIN position down and out.
Exits non-zero on any failure.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import constants
import manual_hedge_watcher as mw

fails = []


def check(name, got, want):
    ok = got == want
    print(("  ok   " if ok else "  FAIL ") + f"{name}: {got!r}" + ("" if ok else f" (want {want!r})"))
    if not ok:
        fails.append(name)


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

    def __init__(self, positions=(), fail=()):
        self.positions = list(positions)
        self.fail = set(fail)
        self.sent = []
        self._next = 5000
        self.info = {s: _Obj(filling_mode=3, bid=1.89, ask=1.96,
                             option_right=(1 if "X" in s else 0))
                     for s in ("BOVAX175W1", "BOVAL175W1")}
        self.info["WINZ26"] = _Obj(filling_mode=3, bid=178700.0, ask=178705.0,
                                   option_right=None)

    def symbol_info(self, s):
        return self.info.get(s)

    def symbol_info_tick(self, s):
        i = self.info.get(s)
        return _Obj(bid=i.bid, ask=i.ask) if i else None

    def symbol_select(self, s, on):
        return True

    def positions_get(self, symbol=None):
        return [p for p in self.positions if symbol is None or p.symbol == symbol]

    def last_error(self):
        return (1, "stub")

    def order_send(self, req):
        self.sent.append(dict(req))
        if req["symbol"] in self.fail:
            return _Obj(retcode=10006, comment="rejected", volume=0.0, price=0.0, order=0)
        self._next += 1
        if "position" in req:                       # a close or partial close
            for p in list(self.positions):
                if p.ticket == req["position"]:
                    p.volume -= req["volume"]
                    if p.volume <= 0:
                        self.positions.remove(p)
        else:                                       # an opening buy
            self.positions.append(_pos(self._next, req["symbol"], 0,
                                       req["volume"], req["magic"]))
        return _Obj(retcode=self.TRADE_RETCODE_DONE, comment="done",
                    volume=req["volume"], price=req["price"], order=self._next)


def _pos(ticket, symbol, typ, volume, magic=0):
    return _Obj(ticket=ticket, identifier=ticket, symbol=symbol, type=typ,
                volume=float(volume), magic=magic, price_current=0.0)


PLAN = {"ticker": "BOVAX175W1", "delta": -0.468, "step": 1.0, "vol_min": 1.0,
        "ask": 1.96, "bid": 1.89, "spread_pct": 3.6, "delta_per_contract": 204.24}


def planner_for(m):
    """Puts for longs, calls for shorts, like the real planner."""
    def plan(sym, n, long_):
        if long_:
            return dict(PLAN), None
        return dict(PLAN, ticker="BOVAL175W1", delta=0.5), None
    return plan


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def hedger(m, **kw):
    path = os.path.join(tempfile.mkdtemp(), "state.json")
    kw.setdefault("planner", planner_for(m))
    kw.setdefault("clock", Clock())
    return mw.ManualHedger(m, state_path=path, **kw), path


LEG = constants.GEX_MANUAL_HEDGE_MAGIC


def legs(m):
    return [(p.symbol, p.volume) for p in m.positions if p.magic == LEG]


print("\n1. a position open before the watcher starts is left alone")
m = FakeMT5([_pos(1, "WINZ26", 0, 1)])
h, _ = hedger(m)
h.step()
check("no orders", m.sent, [])
check("marked ignored", h.state["1"]["status"], "ignored")

print("\n2. ... unless --include-existing")
m = FakeMT5([_pos(1, "WINZ26", 0, 1)])
h, _ = hedger(m, include_existing=True)
h.step()
check("put bought for the long", legs(m), [("BOVAX175W1", 436.0)])

print("\n3. a new manual long is hedged with puts, under the watcher's own magic")
m = FakeMT5()
h, path = hedger(m)
h.step()                                       # start: nothing open
m.positions.append(_pos(2, "WINZ26", 0, 2))    # you buy 2 WIN
h.step()
check("one order", len(m.sent), 1)
check("a BUY", m.sent[0]["type"], m.ORDER_TYPE_BUY)
check("of the put", m.sent[0]["symbol"], "BOVAX175W1")
check("sized for 2 contracts", m.sent[0]["volume"], 873.0)
check("magic", m.sent[0]["magic"], LEG)
check("status hedged", h.state["2"]["status"], "hedged")
check("state saved to disk", os.path.exists(path), True)

print("\n4. a manual short is hedged with calls")
m = FakeMT5()
h, _ = hedger(m)
h.step()
m.positions.append(_pos(3, "WINZ26", 1, 1))
h.step()
check("call bought", legs(m), [("BOVAL175W1", 408.0)])

print("\n5. nothing happens on later passes while the position is unchanged")
n = len(m.sent)
h.step(); h.step()
check("no further orders", len(m.sent), n)

print("\n6. closing part of the WIN sells the same share of the leg")
m = FakeMT5()
h, _ = hedger(m)
h.step()
m.positions.append(_pos(4, "WINZ26", 0, 4))
h.step()
before = legs(m)[0][1]
next(p for p in m.positions if p.ticket == 4).volume = 1.0   # you close 3 of 4
h.step()
check("leg down to a quarter", legs(m)[0][1], round(before / 4))
check("contracts tracked", h.state["4"]["contracts"], 1.0)

print("\n7. closing the WIN sells the whole leg and forgets it")
m.positions = [p for p in m.positions if p.ticket != 4]
h.step()
check("no legs left", legs(m), [])
check("removed from state", "4" in h.state, False)

print("\n8. other magics are not manual: the monitor's own WIN is not touched")
m = FakeMT5()
h, _ = hedger(m)
h.step()
m.positions.append(_pos(5, "WINZ26", 0, 1, magic=constants.GEX_MAGIC_NUMBER))
m.positions.append(_pos(6, "BOVA11", 0, 100))                    # not WIN
h.step()
check("no orders", m.sent, [])

print("\n9. 'warn': a leg that cannot be bought leaves your position, retried later")
m = FakeMT5(fail={"BOVAX175W1"})
clk = Clock()
h, _ = hedger(m, on_fail="warn", clock=clk, retry_s=60)
h.step()
m.positions.append(_pos(7, "WINZ26", 0, 1))
h.step()
check("status unhedged", h.state["7"]["status"], "unhedged")
check("WIN still open", any(p.ticket == 7 for p in m.positions), True)
tries = len(m.sent)
clk.t += 30; h.step()
check("no retry before 60s", len(m.sent), tries)
m.fail.clear()
clk.t += 31; h.step()
check("retried and hedged", h.state["7"]["status"], "hedged")

print("\n10. 'close': a leg that cannot be bought closes your position")
m = FakeMT5(fail={"BOVAX175W1"})
h, _ = hedger(m, on_fail="close")
h.step()
m.positions.append(_pos(8, "WINZ26", 0, 1))
h.step()
check("WIN closed", any(p.ticket == 8 for p in m.positions), False)
check("by a SELL against its ticket", (m.sent[-1]["type"], m.sent[-1]["position"]),
      (m.ORDER_TYPE_SELL, 8))

print("\n11. no acceptable leg at all (wide spread) counts as a failure too")
m = FakeMT5()
h, _ = hedger(m, on_fail="warn",
              planner=lambda s, n, l: (None, "spread 27.2% exceeds 10%"))
h.step()
m.positions.append(_pos(9, "WINZ26", 1, 1))
h.step()
check("unhedged with the reason", h.state["9"]["reason"], "spread 27.2% exceeds 10%")
check("nothing sent", m.sent, [])

print("\n12. a leg that cannot be sold stays tracked and is retried")
m = FakeMT5()
clk = Clock()
h, _ = hedger(m, clock=clk, retry_s=60)
h.step()
m.positions.append(_pos(10, "WINZ26", 0, 1))
h.step()
m.positions = [p for p in m.positions if p.ticket != 10]
m.fail.add("BOVAX175W1")                       # options market closed
h.step()
check("still tracked", "10" in h.state, True)
m.fail.clear()
clk.t += 61; h.step()
check("sold on retry", legs(m), [])
check("then forgotten", "10" in h.state, False)

print("\n13. dry run sends nothing and writes nothing")
m = FakeMT5()
h, path = hedger(m, dry_run=True)
h.step()
m.positions.append(_pos(11, "WINZ26", 0, 1))
h.step()
m.positions = []
h.step()
check("no orders", m.sent, [])
check("no state file", os.path.exists(path), False)

print("\n14. a restart picks up hedged positions from the state file")
m = FakeMT5()
h, path = hedger(m)
h.step()
m.positions.append(_pos(12, "WINZ26", 0, 1))
h.step()
h2 = mw.ManualHedger(m, state_path=path, planner=planner_for(m), clock=Clock())
h2.step()
check("not re-hedged or ignored", h2.state["12"]["status"], "hedged")
check("still one leg", len(legs(m)), 1)
m.positions = [p for p in m.positions if p.ticket != 12]
h2.step()
check("and its leg is sold when you close", legs(m), [])

print("\n15. the monitor's reconcile cannot close a manual leg")
check("different magics", constants.GEX_MANUAL_HEDGE_MAGIC != constants.GEX_HEDGE_MAGIC_NUMBER, True)

print("\n16. GEX_DELTA_NEUTRAL_HEDGE is the switch: off means a dry run")
o = mw.options([])
check("dry run unless hedging is on", o.dry_run, not constants.GEX_DELTA_NEUTRAL_HEDGE)
check("--dry-run always wins", mw.options(["--dry-run"]).dry_run, True)
check("include-existing defaults from constants", o.include_existing,
      constants.GEX_MANUAL_HEDGE_INCLUDE_EXISTING)
check("--include-existing turns it on",
      mw.options(["--include-existing"]).include_existing, True)
check("on-fail from constants", o.on_fail, constants.GEX_MANUAL_HEDGE_ON_FAIL)

print("\n17. the chart arguments MT5 adds are ignored, real typos are not")
check("'EURUSD 5' accepted", mw.options(["EURUSD", "5"]).poll,
      constants.GEX_MANUAL_HEDGE_POLL_S)
try:
    mw.options(["--dryrun"])
    check("--dryrun rejected", "no error", "SystemExit")
except SystemExit:
    check("--dryrun rejected", "SystemExit", "SystemExit")

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
