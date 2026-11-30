# -*- coding: utf-8 -*-
"""
Delta-neutral hedge legs for the GEX monitor's WIN orders
---------------------------------------------------------
Active only when ``constants.GEX_DELTA_NEUTRAL_HEDGE`` is True. Each WIN order
is paired with a BOVA11 option leg chosen by ``hedge_calc.plan_hedge``: long
WIN buys puts, short WIN buys calls. Options are only ever bought, so the
hedge's worst case is the premium paid.

Sequence, chosen so an unhedged position never stands:

    1. plan the leg (read-only); no acceptable leg -> the WIN order is not sent
    2. send the WIN order
    3. buy the option leg, fill-or-kill
    4. if the leg fails: close the WIN order just opened

The leg is identified by its own magic number and tied to its WIN side by the
option's right (put = long WIN, call = short WIN), read from the terminal
rather than from the order comment, which brokers may rewrite. The account is
in hedging mode (margin_mode 2), so each fill is its own position ticket and
can be closed alone.

What this does NOT do: rebalance. Option delta moves with spot, so the hedge is
neutral at entry and drifts after.
"""
import numpy as np

import hedge_calc
from constants import (
    GEX_DELTA_NEUTRAL_HEDGE, GEX_HEDGE_MAGIC_NUMBER, GEX_HEDGE_MAX_SPREAD_PCT,
    GEX_HEDGE_MAX_DTE, GEX_HEDGE_DEVIATION, GEX_HEDGE_UNWIND_ON_FAIL,
)

OPTION_RIGHT_CALL = 0
OPTION_RIGHT_PUT = 1
LONG, SHORT = "L", "S"


def _filling(mt5, info):
    """Fill-or-kill where the symbol allows it: a hedge is whole or absent."""
    fm = int(getattr(info, "filling_mode", 0) or 0)
    if fm & 1:                                  # SYMBOL_FILLING_FOK
        return mt5.ORDER_FILLING_FOK
    if fm & 2:                                  # SYMBOL_FILLING_IOC
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def _done(mt5, res):
    return res is not None and res.retcode in (mt5.TRADE_RETCODE_DONE,
                                               mt5.TRADE_RETCODE_DONE_PARTIAL)


def _why(mt5, res):
    if res is None:
        return f"order_send returned None ({mt5.last_error()})"
    return f"retcode={res.retcode} {getattr(res, 'comment', '')}".strip()


# ------------------------------------------------------------------ planning
def plan_if_enabled(mt5, win_symbol, contracts, win_is_long, chain=None,
                    enabled=None):
    """``(plan, reason)``. ``(None, None)`` means hedging is off: send as usual.

    ``(None, reason)`` means hedging is on and no acceptable leg exists, so
    the WIN order must not be sent.
    """
    if not (GEX_DELTA_NEUTRAL_HEDGE if enabled is None else enabled):
        return None, None
    plan, why = hedge_calc.plan_hedge(mt5, win_symbol, contracts, win_is_long,
                                      chain=chain, max_dte=GEX_HEDGE_MAX_DTE)
    if plan is None:
        return None, why
    if not np.isfinite(plan["spread_pct"]) or plan["ask"] <= 0:
        return None, f"{plan['ticker']} has no two-sided quote"
    if plan["spread_pct"] > GEX_HEDGE_MAX_SPREAD_PCT:
        return None, (f"{plan['ticker']} spread {plan['spread_pct']:.1f}% exceeds "
                      f"GEX_HEDGE_MAX_SPREAD_PCT {GEX_HEDGE_MAX_SPREAD_PCT:.1f}%")
    return plan, None


def units_for(plan, contracts):
    """Option units that neutralise ``contracts`` WIN, on the leg's own step."""
    shares = plan["delta_per_contract"] * float(contracts) / abs(plan["delta"])
    step = plan.get("step") or 1.0
    units = round(shares / step) * step
    return float(max(units, plan.get("vol_min") or 0.0))


# ----------------------------------------------------------------- execution
def open_hedge(mt5, plan, contracts, win_is_long, magic=GEX_HEDGE_MAGIC_NUMBER,
               comment=None):
    """Buy the planned leg for ``contracts`` WIN. ``(fill, None)`` or ``(None, reason)``."""
    ticker = plan["ticker"]
    mt5.symbol_select(ticker, True)             # must be in Market Watch to trade
    info = mt5.symbol_info(ticker)
    tick = mt5.symbol_info_tick(ticker)
    ask = float(getattr(tick, "ask", 0.0) or 0.0)
    if info is None or ask <= 0:
        return None, f"{ticker}: no ask to buy at"
    units = units_for(plan, contracts)
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": ticker,
        "volume": units,
        "type": mt5.ORDER_TYPE_BUY,
        "price": ask,
        "deviation": GEX_HEDGE_DEVIATION,
        "magic": magic,
        "comment": comment or f"GEXH {LONG if win_is_long else SHORT} {float(contracts):g}W",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _filling(mt5, info),
    }
    res = mt5.order_send(req)
    if not _done(mt5, res):
        return None, f"{ticker} x{units:,.0f}: {_why(mt5, res)}"
    filled = float(getattr(res, "volume", 0.0) or units)
    return {"ticker": ticker, "units": filled, "wanted": units,
            "price": float(getattr(res, "price", 0.0) or ask),
            "order": getattr(res, "order", 0),
            "partial": res.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL}, None


def unwind_win(mt5, win_symbol, opened_order, volume, win_is_long,
               magic, deviation):
    """Close the WIN position an order just opened. ``(ok, message)``."""
    pos = [p for p in (mt5.positions_get(symbol=win_symbol) or [])
           if p.magic == magic and opened_order
           and (p.ticket == opened_order or getattr(p, "identifier", 0) == opened_order)]
    if not pos:
        return False, f"no {win_symbol} position from order #{opened_order}"
    p = pos[0]
    tick = mt5.symbol_info_tick(win_symbol)
    info = mt5.symbol_info(win_symbol)
    price = (tick.bid if win_is_long else tick.ask) if tick else p.price_current
    res = mt5.order_send({
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": win_symbol,
        "volume": float(min(volume, p.volume)),
        "type": mt5.ORDER_TYPE_SELL if win_is_long else mt5.ORDER_TYPE_BUY,
        "position": p.ticket,
        "price": price,
        "deviation": deviation,
        "magic": magic,
        "comment": "GEX unhedged unwind",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _filling(mt5, info),
    })
    if _done(mt5, res):
        return True, f"closed #{p.ticket} @ {price:.0f}"
    return False, f"close #{p.ticket} failed: {_why(mt5, res)}"


def after_fill(mt5, plan, contracts, win_is_long, win_symbol, opened_order,
               win_magic, win_deviation, label=""):
    """Hedge a filled WIN order. True if the WIN position stands, False if unwound.

    If the leg fails and the unwind also fails, the position stands UNHEDGED;
    that returns True (it is still open, so the caller must keep managing it)
    and says so loudly.
    """
    side = "LONG" if win_is_long else "SHORT"
    fill, why = open_hedge(mt5, plan, contracts, win_is_long)
    if fill is not None:
        note = (f" (PARTIAL: {fill['units']:,.0f} of {fill['wanted']:,.0f})"
                if fill["partial"] else "")
        print(f"[GEX Hedge] {label} {side} {contracts:g} WIN hedged with "
              f"{fill['units']:,.0f} {fill['ticker']} @ {fill['price']:.2f}"
              f" (delta {plan['delta']:+.3f}){note}")
        return True
    print(f"[GEX Hedge] {label} hedge FAILED: {why}")
    if not GEX_HEDGE_UNWIND_ON_FAIL:
        print(f"[GEX Hedge] !!! {side} {contracts:g} {win_symbol} is UNHEDGED "
              f"(GEX_HEDGE_UNWIND_ON_FAIL is False)")
        return True
    ok, msg = unwind_win(mt5, win_symbol, opened_order, contracts, win_is_long,
                         win_magic, win_deviation)
    if ok:
        print(f"[GEX Hedge] {label} WIN order unwound: {msg}")
        return False
    print(f"[GEX Hedge] !!! unwind FAILED, {side} {contracts:g} {win_symbol} "
          f"is UNHEDGED: {msg}")
    return True


def _hedge_side(mt5, position):
    """LONG/SHORT WIN side a hedge position belongs to, from the option right."""
    info = mt5.symbol_info(position.symbol)
    right = getattr(info, "option_right", None) if info is not None else None
    if right == OPTION_RIGHT_PUT:
        return LONG
    if right == OPTION_RIGHT_CALL:
        return SHORT
    return None


def sell_leg(mt5, p, volume=None, reason=""):
    """Sell ``volume`` (default all) of a bought option position. ``(ok, message)``."""
    vol = float(p.volume if volume is None else min(volume, p.volume))
    info = mt5.symbol_info(p.symbol)
    tick = mt5.symbol_info_tick(p.symbol)
    bid = float(getattr(tick, "bid", 0.0) or 0.0)
    res = mt5.order_send({
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": p.symbol,
        "volume": vol,
        "type": mt5.ORDER_TYPE_SELL,
        "position": p.ticket,
        "price": bid,
        "deviation": GEX_HEDGE_DEVIATION,
        "magic": p.magic,
        "comment": "GEXH close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _filling(mt5, info),
    })
    if _done(mt5, res):
        msg = f"sold {vol:,.0f} {p.symbol} #{p.ticket} @ {bid:.2f}"
        print(f"[GEX Hedge] {msg} ({reason})")
        return True, msg
    msg = f"sell {p.symbol} #{p.ticket} FAILED: {_why(mt5, res)}"
    print(f"[GEX Hedge] {msg}")
    return False, msg


def close_hedges(mt5, win_side=None, reason="", magic=GEX_HEDGE_MAGIC_NUMBER):
    """Sell hedge legs, all of them or only one WIN side's. Returns tickets closed."""
    closed = []
    for p in (mt5.positions_get() or []):
        if p.magic != magic:
            continue
        if win_side is not None and _hedge_side(mt5, p) != win_side:
            continue
        ok, _ = sell_leg(mt5, p, reason=reason)
        if ok:
            closed.append(p.ticket)
    return closed


def reconcile(mt5, win_symbol, win_magic):
    """Close hedge legs whose WIN side no longer has a GEX position.

    Covers every way a WIN position ends -- stop, target, trailing stop, end
    of window, manual close -- without hooking each one.
    """
    hedges = [p for p in (mt5.positions_get() or []) if p.magic == GEX_HEDGE_MAGIC_NUMBER]
    if not hedges:
        return []
    wins = [p for p in (mt5.positions_get(symbol=win_symbol) or []) if p.magic == win_magic]
    have_long = any(p.type == mt5.POSITION_TYPE_BUY for p in wins)
    have_short = any(p.type == mt5.POSITION_TYPE_SELL for p in wins)
    closed = []
    if not have_long:
        closed += close_hedges(mt5, LONG, "WIN long closed")
    if not have_short:
        closed += close_hedges(mt5, SHORT, "WIN short closed")
    return closed
