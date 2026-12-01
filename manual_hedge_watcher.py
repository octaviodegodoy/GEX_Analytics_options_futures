# -*- coding: utf-8 -*-
"""
Delta-neutral hedging for WIN orders placed by hand
---------------------------------------------------
Watches the XP MT5 terminal for WIN positions you open yourself (magic 0) and
buys BOVA11 options against each one, the same way the GEX monitor hedges its
own orders: puts for a long, calls for a short, chosen by hedge_calc
(tradeable at XP, |delta| 0.02..0.75, cheapest spread, sized by volume step).

From MT5: drag manual_hedge_watcher from the Navigator (Scripts) onto any
chart. Its messages appear in the Toolbox's Experts tab; remove the script from
the chart to stop it. Settings come from constants.py, since MT5 passes no flags.

From a terminal:
    python manual_hedge_watcher.py               # hedge new manual WIN positions
    python manual_hedge_watcher.py --dry-run     # log what it would do, send nothing
    python manual_hedge_watcher.py --include-existing

constants.GEX_DELTA_NEUTRAL_HEDGE is the on switch: while it is False this is
always a dry run. Legs already bought stay open when it stops and are picked up
again on restart from manual_hedge_state.json.

Life of one position:
  * you open it        -> the leg is planned and bought (fill-or-kill)
  * no acceptable leg, or it does not fill -> GEX_MANUAL_HEDGE_ON_FAIL:
        "warn"  keep your position, report UNHEDGED, retry every RETRY_S
        "close" close your WIN position
  * you close part     -> the leg is trimmed in proportion
  * you close it all   -> the leg is sold

Your order is already filled when this sees it, so unlike the monitor it cannot
refuse to send it. The hedge is set once and not rebalanced as delta drifts.
Options trade a shorter session than WIN: a position opened before the options
open, or closed after they close, is retried until the leg can trade.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import gex_hedge
from constants import (
    GEX_DELTA_NEUTRAL_HEDGE, GEX_MANUAL_HEDGE_MAGIC, GEX_MANUAL_HEDGE_MAGICS,
    GEX_MANUAL_HEDGE_ON_FAIL, GEX_MANUAL_HEDGE_RETRY_S, GEX_MANUAL_HEDGE_POLL_S,
    GEX_ORDER_DEVIATION, GEX_MANUAL_HEDGE_INCLUDE_EXISTING,
)

STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "manual_hedge_state.json")
WIN_PREFIX = "WIN"


def _ts():
    return datetime.now().strftime("%H:%M:%S")


def _say(msg):
    print(f"[{_ts()}] {msg}", flush=True)


class ManualHedger:
    """One pass of ``step()`` reconciles manual WIN positions with their legs.

    State, keyed by the WIN position ticket (as a string, for JSON):
        {"symbol", "long", "contracts",           # what the leg was sized for
         "status": "hedged" | "unhedged" | "ignored" | "planned",
         "legs": [order ids of bought option positions],
         "retry_at", "reason", "closing": bool}
    """

    def __init__(self, mt5, state_path=STATE_PATH, dry_run=False,
                 on_fail=GEX_MANUAL_HEDGE_ON_FAIL, include_existing=False,
                 retry_s=GEX_MANUAL_HEDGE_RETRY_S, clock=time.time,
                 planner=None):
        self.mt5 = mt5
        self.state_path = state_path
        self.dry_run = dry_run
        self.on_fail = on_fail
        self.include_existing = include_existing
        self.retry_s = retry_s
        self.clock = clock
        self.planner = planner or (lambda sym, n, long_: gex_hedge.plan_if_enabled(
            mt5, sym, n, long_, enabled=True))
        self.state = {} if dry_run else self._load()
        self._first = True

    # ------------------------------------------------------------ state file
    def _load(self):
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    def _save(self):
        if self.dry_run:
            return
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh, indent=1)
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------ positions
    def _manual_wins(self):
        return {str(p.ticket): p for p in (self.mt5.positions_get() or [])
                if str(p.symbol).upper().startswith(WIN_PREFIX)
                and p.magic in GEX_MANUAL_HEDGE_MAGICS}

    def _legs(self, entry):
        ids = set(entry.get("legs") or [])
        return [p for p in (self.mt5.positions_get() or [])
                if p.magic == GEX_MANUAL_HEDGE_MAGIC
                and (p.ticket in ids or getattr(p, "identifier", 0) in ids)]

    # ------------------------------------------------------------ actions
    def _hedge(self, key, p, entry):
        long_ = p.type == self.mt5.POSITION_TYPE_BUY
        side = "LONG" if long_ else "SHORT"
        contracts = float(p.volume)
        plan, why = self.planner(p.symbol, contracts, long_)

        if plan is not None and self.dry_run:
            _say(f"[dry-run] would hedge {side} {contracts:g} {p.symbol} #{key} with "
                 f"{gex_hedge.units_for(plan, contracts):,.0f} {plan['ticker']} "
                 f"@ {plan['ask']:.2f} (spread {plan['spread_pct']:.1f}%)")
            entry.update(status="planned", legs=[], contracts=contracts)
            return

        if plan is not None:
            fill, why = gex_hedge.open_hedge(
                self.mt5, plan, contracts, long_, magic=GEX_MANUAL_HEDGE_MAGIC,
                comment=f"GEXM {key}"[:31])
            if fill is not None:
                entry.update(status="hedged", legs=[fill["order"]],
                             contracts=contracts, ticker=fill["ticker"],
                             units=fill["units"], reason=None)
                _say(f"HEDGED {side} {contracts:g} {p.symbol} #{key}: bought "
                     f"{fill['units']:,.0f} {fill['ticker']} @ {fill['price']:.2f} "
                     f"(delta {plan['delta']:+.3f})")
                return

        # no plan, or the leg did not fill
        if self.on_fail == "close" and not self.dry_run:
            ok, msg = gex_hedge.unwind_win(
                self.mt5, p.symbol, p.ticket, contracts, long_,
                p.magic, GEX_ORDER_DEVIATION)
            if ok:
                _say(f"could not hedge {side} {contracts:g} {p.symbol} #{key} "
                     f"({why}); position CLOSED: {msg}")
                entry.update(status="closed_unhedged", legs=[], reason=why)
                return
            why = f"{why}; close also failed: {msg}"
        first = entry.get("status") != "unhedged"
        entry.update(status="unhedged", legs=[], contracts=contracts, reason=why,
                     retry_at=self.clock() + self.retry_s)
        if first or self.dry_run:
            _say(f"!!! {side} {contracts:g} {p.symbol} #{key} is UNHEDGED: {why} "
                 f"(retrying every {self.retry_s}s)")

    def _trim(self, key, p, entry):
        """You closed part of the WIN position: sell the same share of the leg."""
        was, now = float(entry["contracts"]), float(p.volume)
        legs = self._legs(entry)
        for leg in legs:
            keep = round(leg.volume * now / was)
            sell = leg.volume - keep
            if sell <= 0:
                continue
            if self.dry_run:
                _say(f"[dry-run] would sell {sell:,.0f} {leg.symbol} "
                     f"(WIN #{key} {was:g} -> {now:g})")
                continue
            gex_hedge.sell_leg(self.mt5, leg, volume=sell,
                               reason=f"WIN #{key} reduced {was:g} -> {now:g}")
        entry["contracts"] = now

    def _close(self, key, entry):
        """The WIN position is gone: sell its leg. Kept in state until sold."""
        legs = self._legs(entry)
        if self.dry_run:
            if entry.get("status") == "planned":
                _say(f"[dry-run] would sell the leg of closed WIN #{key}")
            return True
        if not legs:
            return True
        if self.clock() < entry.get("retry_at", 0):
            return False
        done = True
        for leg in legs:
            ok, _ = gex_hedge.sell_leg(self.mt5, leg, reason=f"WIN #{key} closed")
            done = done and ok
        if not done:
            entry["retry_at"] = self.clock() + self.retry_s
        return done

    # ------------------------------------------------------------ one pass
    def step(self):
        wins = self._manual_wins()
        changed = False

        if self._first:
            self._first = False
            for key, p in wins.items():
                if key in self.state:
                    continue
                if not self.include_existing:
                    self.state[key] = {"symbol": p.symbol, "status": "ignored",
                                       "contracts": float(p.volume)}
                    _say(f"leaving pre-existing {p.symbol} #{key} "
                         f"({float(p.volume):g}) unhedged "
                         f"(start with --include-existing to hedge it)")
                    changed = True

        for key, p in wins.items():
            entry = self.state.get(key)
            if entry is None:
                entry = self.state[key] = {"symbol": p.symbol,
                                           "long": p.type == self.mt5.POSITION_TYPE_BUY}
                self._hedge(key, p, entry)
                changed = True
                continue
            st = entry.get("status")
            if st == "unhedged" and self.clock() >= entry.get("retry_at", 0):
                self._hedge(key, p, entry)
                changed = True
            elif st in ("hedged", "planned") and float(p.volume) < float(entry["contracts"]):
                self._trim(key, p, entry)
                changed = True

        for key in [k for k in self.state if k not in wins]:
            entry = self.state[key]
            if entry.get("status") in ("hedged", "planned"):
                if self._close(key, entry):
                    del self.state[key]
                changed = True
            else:
                del self.state[key]
                changed = True

        if changed:
            self._save()


def options(argv=None):
    """Parse the command line. ``dry_run`` is forced on while hedging is off."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="plan and log, send no orders, write no state")
    ap.add_argument("--include-existing", action="store_true",
                    default=GEX_MANUAL_HEDGE_INCLUDE_EXISTING,
                    help="also hedge manual WIN positions open at start")
    ap.add_argument("--on-fail", choices=("warn", "close"),
                    default=GEX_MANUAL_HEDGE_ON_FAIL,
                    help="when no leg can be bought (default from constants)")
    ap.add_argument("--poll", type=float, default=GEX_MANUAL_HEDGE_POLL_S,
                    help="seconds between checks")
    # MT5 starts a Python script with the chart's symbol and period as extra
    # arguments (e.g. "EURUSD 5"). The watcher reads positions, not the chart,
    # so those are dropped rather than rejected.
    a, extra = ap.parse_known_args(argv)
    unknown = [x for x in extra if x.startswith("-")]
    if unknown:
        ap.error(f"unrecognized arguments: {' '.join(unknown)}")

    a.forced_dry_run = not GEX_DELTA_NEUTRAL_HEDGE and not a.dry_run
    a.dry_run = a.dry_run or not GEX_DELTA_NEUTRAL_HEDGE
    return a


def main(argv=None):
    a = options(argv)
    if a.forced_dry_run:
        _say("GEX_DELTA_NEUTRAL_HEDGE is False in constants.py: DRY RUN, nothing "
             "is sent. Set it to True to hedge for real.")

    import MetaTrader5 as mt5
    if not mt5.initialize():
        print(f"[X] could not connect to MT5: {mt5.last_error()}")
        return 2

    h = ManualHedger(mt5, dry_run=a.dry_run, on_fail=a.on_fail,
                     include_existing=a.include_existing)
    _say(f"watching manual WIN positions (magic {GEX_MANUAL_HEDGE_MAGICS}) every "
         f"{a.poll:g}s; legs use magic {GEX_MANUAL_HEDGE_MAGIC}; on fail: {a.on_fail}"
         + ("; DRY RUN, nothing is sent" if a.dry_run else ""))
    if h.include_existing:
        _say("positions already open will be hedged too (include existing)")
    try:
        while True:
            try:
                h.step()
            except Exception as exc:        # keep watching; a bad pass is not fatal
                _say(f"[!] pass failed: {exc!r}")
            time.sleep(a.poll)
    except KeyboardInterrupt:
        open_legs = sum(1 for e in h.state.values() if e.get("status") == "hedged")
        _say(f"stopped. {open_legs} hedged position(s) still open; their legs "
             f"stay until you restart the watcher or sell them yourself.")
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
