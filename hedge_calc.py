# -*- coding: utf-8 -*-
"""
Delta-neutral hedge sizing for WIN futures against BOVA11 options
-----------------------------------------------------------------
Read-only. It prints sizes; it never places, modifies or cancels an order, and
it does not import anything that can.

    python hedge_calc.py                      # hedge 1 long WIN with puts
    python hedge_calc.py --contracts 3
    python hedge_calc.py --short              # short WIN, so calls
    python hedge_calc.py --max-delta 0.60      # stay nearer the money

Everything is expressed as BRL of exposure per R$1 move in BOVA11::

    futures   contracts x point_value x beta x (WIN / BOVA11)
    option    its delta, per share, because BOVA11 options are quoted per share

so the hedge is ``futures_delta / |delta|`` shares. Neither beta nor the point
value cancels; an earlier version of the library assumed they did and undersized
every hedge by about two orders of magnitude.

Three things the output deliberately makes hard to ignore:

* **The residual.** Sizes use each leg's own volume step from the terminal
  (1 option at XP), and the table shows what is left over at that size.
* **Spot staleness.** If BOVA11 has not traded recently while WIN has, the
  WIN/BOVA11 ratio is measured against a stale denominator and every ratio
  below is wrong. This cost a real measurement earlier, so it is checked.
* **Where beta came from.** The Kalman fit this project ships has reported
  ``MAE: inf`` on short lookbacks, meaning it never passed an out-of-sample
  check. The source is printed with the number.
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import b3_options_loader
import get_b3_data
import walls_export
from constants import GEX_OI_SOURCE, GEX_RTD_CHAIN_PATH
from kalman_price_mapper import WIN_POINT_VALUE, futures_delta_per_bova_point

STALE_AFTER_SECONDS = 180


def _resolve_prices(mt5, win_symbol, etf_symbol):
    """Live prices plus the contract spec, with a staleness check on the ETF."""
    w = mt5.symbol_info(win_symbol)
    b = mt5.symbol_info(etf_symbol)
    if w is None or b is None:
        raise RuntimeError(f"no symbol info for {win_symbol} / {etf_symbol}")

    win = float(w.last or w.bid or 0.0)
    bova = ((b.bid + b.ask) / 2.0 if (b.bid and b.ask) else float(b.last or 0.0))
    if win <= 0 or bova <= 0:
        raise RuntimeError(f"no usable price: {win_symbol}={win}, {etf_symbol}={bova}")

    # R$ per index point, from the contract rather than a constant
    point_value = (w.trade_tick_value / w.trade_tick_size) if w.trade_tick_size else WIN_POINT_VALUE

    wt = mt5.symbol_info_tick(win_symbol)
    bt = mt5.symbol_info_tick(etf_symbol)
    now = datetime.now().timestamp()
    win_age = now - (wt.time if wt else 0)
    bova_age = now - (bt.time if bt else 0)
    return {
        "win": win, "bova": bova, "point_value": point_value,
        "win_age": win_age, "bova_age": bova_age,
        "stale": bova_age > STALE_AFTER_SECONDS and win_age < bova_age / 2,
    }


DEFAULT_BETA = 1.0
BETA_NOTE = ("validated: walk-forward over 2,440 M15 returns removes 0.977 of "
             "variance at beta=1.0 and 0.977 with a fitted beta")


def _resolve_beta(mt5_conn, win_symbol, override):
    """``(beta, provenance)`` -- never silently defaults to something unstated.

    Default 1.0. ``validate_beta.py`` walks forward over the aligned history and
    finds a fitted return beta removes no more variance than 1.0 does, winning
    4 folds of 10 by +0.0000 at the median, with the realised beta spanning
    0.950-1.001. Estimating it adds a fit that can fail, go stale or overfit,
    and buys nothing measurable.

    The Kalman mapper is deliberately NOT consulted: it fits the LEVEL beta,
    ``log(WIN) = alpha + beta log(BOVA11)``, which is a different quantity that
    merely lands nearby. Pass --beta to override.
    """
    if override is not None:
        return float(override), "given on the command line"
    return DEFAULT_BETA, BETA_NOTE


DELTA_MIN = 0.02
DELTA_MAX = 0.75


def candidates(df, spot, side, max_dte, top,
               delta_min=DELTA_MIN, delta_max=DELTA_MAX):
    """Option legs that could carry the hedge, nearest the money first.

    Only legs with ``delta_min <= |delta| <= delta_max`` are considered, so by
    default the band is -0.75 to +0.75 across puts and calls.

    The upper bound matters more than it looks. A deep in-the-money option has
    |delta| approaching 1 and almost no gamma, so it hedges like stock while
    costing option spread, and on B3 those strikes are the thin ones. The
    sizing arithmetic would happily pick one, because fewer shares are needed
    at a higher delta and the residual looks tidier. The lower bound keeps the
    share count finite: delta near zero needs an unbounded position.
    """
    tipo = "PUT" if side == "put" else "CALL"
    d = df["Delta"].abs()
    c = df[(df["Tipo"].str.upper() == tipo) & (df["DTE"] > 0)
           & (df["DTE"] <= max_dte)
           & (d >= delta_min) & (d <= delta_max)].copy()
    if c.empty:
        return c
    c["dist"] = (c["Strike"] - spot).abs()
    return c.sort_values(["dist", "DTE"]).head(top)


TRADE_MODES = {0: "DISABLED", 1: "LONGONLY", 2: "SHORTONLY",
               3: "CLOSEONLY", 4: "FULL"}
MAX_QUOTE_SUBSCRIPTIONS = 12


def enrich_tradability(mt5, cands, want_quotes=True, settle=1.5):
    """Annotate each leg with what the broker will accept, dropping the rest.

    Options are taken from COTAHIST, which lists what traded on B3 rather than
    what this broker offers, so existence is checked per leg. The order step
    comes from the symbol itself: assuming a 100-unit lot invents a rounding
    residual that does not exist when volume_step is 1.

    Quotes require the symbol in Market Watch. Only the shortlist is subscribed,
    capped, and anything this function added is removed again -- mass selection
    has frozen this terminal before, and a symbol the user already had stays.
    """
    rows, added = [], []
    for _, r in cands.iterrows():
        si = mt5.symbol_info(r["Ticker"])
        if si is None:
            continue                                  # not offered here
        if si.trade_mode == 0:                        # SYMBOL_TRADE_MODE_DISABLED
            continue
        rows.append({"_si": si, **r.to_dict()})

    if want_quotes:
        for row in rows[:MAX_QUOTE_SUBSCRIPTIONS]:
            si = row["_si"]
            if not si.select and mt5.symbol_select(si.name, True):
                added.append(si.name)
        if added and settle > 0:
            import time
            time.sleep(settle)                        # let the first ticks arrive

    out = []
    for row in rows:
        si = mt5.symbol_info(row["_si"].name) or row["_si"]
        bid, ask = float(si.bid or 0.0), float(si.ask or 0.0)
        mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else 0.0
        out.append({
            **{k: v for k, v in row.items() if k != "_si"},
            "mode": TRADE_MODES.get(si.trade_mode, str(si.trade_mode)),
            "step": float(si.volume_step or 1.0),
            "vol_min": float(si.volume_min or 1.0),
            "bid": bid, "ask": ask,
            "spread_pct": (100.0 * (ask - bid) / mid) if mid > 0 else float("nan"),
        })

    for name in added:                                 # leave Market Watch as found
        mt5.symbol_select(name, False)

    return pd.DataFrame(out), len(cands) - len(out)


def cross_cost(row, size):
    """What crossing the spread on ``size`` units costs, against mid.

    With volume_step 1 every candidate sizes to within a few centavos of
    neutral, so the residual no longer separates them and ranking by it picks
    a leg at random -- on the first live run that handed back the widest
    spread in the table. This is the cost that actually differs.
    """
    bid, ask = float(row.get("bid", 0.0) or 0.0), float(row.get("ask", 0.0) or 0.0)
    if bid <= 0 or ask <= 0 or ask < bid:
        return float("nan")
    return size * (ask - bid) / 2.0


def size_table(cands, futures_delta, lot_size):
    """Shares needed, the size the broker will accept, and the leftover delta.

    ``lot_size`` overrides the order step; when it is 0 each leg uses its own
    ``volume_step`` from the terminal, which is 1 for BOVA11 options at XP.
    """
    rows = []
    for _, r in cands.iterrows():
        d = abs(float(r["Delta"]))
        shares = futures_delta / d
        # the broker's own order step, unless overridden
        step = lot_size if lot_size else float(r.get("step", 1.0) or 1.0)
        lots = int(round(shares / step)) if step else 0
        traded = lots * step if step else round(shares)
        traded = max(traded, float(r.get("vol_min", 0.0) or 0.0))
        residual = futures_delta - traded * d
        rows.append({
            "ticker": r["Ticker"], "strike": float(r["Strike"]), "dte": int(r["DTE"]),
            "delta": float(r["Delta"]), "iv": float(r["IV"]),
            "bid": r.get("bid", float("nan")), "ask": r.get("ask", float("nan")),
            "spread_pct": r.get("spread_pct", float("nan")),
            "shares": shares, "lots": lots, "tradeable": traded,
            "step": step, "vol_min": float(r.get("vol_min", 0.0) or 0.0),
            "cross_brl": cross_cost(r, traded),
            "residual_brl": residual,
            "residual_pct": 100.0 * residual / futures_delta if futures_delta else np.nan,
        })
    return pd.DataFrame(rows)


def pick_best(t, near_pct=1.0):
    """The leg to use from a size_table.

    A leg is only a candidate if it lands near neutral; among those, the one
    cheapest to cross wins. Without quotes, fall back to the smallest residual.
    """
    near = t[t["residual_pct"].abs() <= near_pct]
    pool = near if (len(near) and near["cross_brl"].notna().any()) else t
    key = "cross_brl" if pool["cross_brl"].notna().any() else "residual_pct"
    return pool.iloc[pool[key].abs().argsort().iloc[0]]


def plan_hedge(mt5, win_symbol, contracts, win_is_long, chain=None,
               beta=DEFAULT_BETA, max_dte=60, top=6,
               delta_min=DELTA_MIN, delta_max=DELTA_MAX, settle=1.5):
    """Choose the option leg and size that neutralise a WIN position.

    Read-only, like the rest of this module: it returns a plan, and whoever
    holds it decides whether to send anything. Returns ``(plan, None)`` or
    ``(None, reason)``.

    ``delta_per_contract`` lets the caller re-size for the volume that actually
    filled without planning again.
    """
    try:
        px = _resolve_prices(mt5, win_symbol, "BOVA11")
    except RuntimeError as exc:
        return None, str(exc)
    if px["stale"]:
        return None, (f"BOVA11 last traded {px['bova_age']:.0f}s ago, "
                      f"so the WIN/BOVA11 ratio is stale")
    if chain is None:
        chain = b3_options_loader.load_b3_options_data("BOVA11", px["bova"])
    if chain is None or chain.empty:
        return None, "no option chain available"

    side = "put" if win_is_long else "call"
    per_contract = futures_delta_per_bova_point(
        1.0, beta, px["win"], px["bova"], px["point_value"])
    fd = per_contract * contracts

    c = candidates(chain, px["bova"], side, max_dte, top, delta_min, delta_max)
    if c.empty:
        return None, (f"no {side} legs with DTE <= {max_dte} and "
                      f"{delta_min:.2f} <= |delta| <= {delta_max:.2f}")
    c, _ = enrich_tradability(mt5, c, want_quotes=True, settle=settle)
    if c.empty:
        return None, f"none of the {side} legs are tradeable at this broker"

    t = size_table(c, fd, 0)
    best = pick_best(t)
    return {
        "ticker": best.ticker, "side": side, "strike": float(best.strike),
        "dte": int(best.dte), "delta": float(best.delta), "iv": float(best.iv),
        "units": float(best.tradeable), "step": float(best.step),
        "vol_min": float(best.vol_min),
        "bid": float(best.bid), "ask": float(best.ask),
        "spread_pct": float(best.spread_pct),
        "residual_pct": float(best.residual_pct),
        "futures_delta": fd, "delta_per_contract": per_contract,
        "win_contracts": float(contracts), "beta": beta,
        "win": px["win"], "bova": px["bova"],
    }, None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Delta-neutral hedge sizing for WIN against BOVA11 options. "
                    "Read-only: prints sizes, never places orders.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contracts", type=float, default=1.0, help="WIN contracts to hedge")
    ap.add_argument("--short", action="store_true",
                    help="the futures position is short, so hedge with calls")
    ap.add_argument("--beta", type=float, default=None, help="override the Kalman beta")
    ap.add_argument("--max-dte", type=int, default=60, help="furthest expiry to consider")
    ap.add_argument("--top", type=int, default=6, help="candidate strikes to show")
    ap.add_argument("--max-delta", type=float, default=DELTA_MAX,
                    help="widest |delta| to consider (default 0.75: deep ITM "
                         "hedges like stock and is thin on B3)")
    ap.add_argument("--min-delta", type=float, default=DELTA_MIN,
                    help="narrowest |delta| to consider (default 0.02)")
    ap.add_argument("--lot-size", type=int, default=0,
                    help="override the broker's order step (0: use volume_step "
                         "from the symbol, which is 1 for BOVA11 options at XP)")
    ap.add_argument("--no-quotes", action="store_true",
                    help="skip subscribing the shortlist for live bid/ask")
    ap.add_argument("--oi-source", default=None, help="b3 | rtd (default: constants)")
    ap.add_argument("--chain", default=None, help="chain file for the rtd source")
    a = ap.parse_args(argv)

    import MetaTrader5 as mt5
    from mt5_connector import MT5Connector

    conn = MT5Connector()
    try:
        win_symbol, _ = conn.get_win_symbols()
        if not win_symbol:
            print("[X] could not resolve the current WIN contract")
            return 2

        px = _resolve_prices(mt5, win_symbol, "BOVA11")
        beta, beta_src = _resolve_beta(conn, win_symbol, a.beta)

        source = (a.oi_source or GEX_OI_SOURCE).upper()
        source = {"RTD": "RTD_CSV", "B3": "B3_HISTORY"}.get(source, source)
        override = None
        if source == "RTD_CSV":
            override = get_b3_data.load_external_oi(a.chain or GEX_RTD_CHAIN_PATH)
            if override is not None and override.empty:
                override = None
        df = b3_options_loader.load_b3_options_data("BOVA11", px["bova"],
                                                    oi_override=override)
        if df.empty:
            print("[X] no option chain available")
            return 2

        side = "call" if a.short else "put"
        futures_delta = futures_delta_per_bova_point(
            a.contracts, beta, px["win"], px["bova"], px["point_value"])

        print()
        print(f"{win_symbol} {px['win']:>12,.0f}   BOVA11 {px['bova']:>8,.2f}"
              f"   ratio {px['win'] / px['bova']:>8,.1f}")
        print(f"point value  R${px['point_value']:.2f}/pt"
              f"   notional per contract R${px['win'] * px['point_value']:,.0f}")
        print(f"beta         {beta:.4f}   ({beta_src})")
        print(f"position     {a.contracts:g} {'SHORT' if a.short else 'LONG'} "
              f"{win_symbol}, hedging with {side.upper()}s")
        if side == "put":
            print(f"delta band   -{a.max_delta:.2f} to -{a.min_delta:.2f}")
        else:
            print(f"delta band   +{a.min_delta:.2f} to +{a.max_delta:.2f}")
        print()
        print(f"=> the futures leg moves R${futures_delta:,.2f} "
              f"per R$1 move in BOVA11. That is what the options must offset.")

        if px["stale"]:
            print()
            print(f"[!] BOVA11 last traded {px['bova_age']:.0f}s ago while {win_symbol} "
                  f"traded {px['win_age']:.0f}s ago. The ratio above is measured "
                  f"against a stale denominator, so every size below is off by "
                  f"however far BOVA11 has moved since.")

        cands = candidates(df, px["bova"], side, a.max_dte, a.top,
                           a.min_delta, a.max_delta)
        if cands.empty:
            print(f"\n[X] no {side} legs with DTE <= {a.max_dte} and "
                  f"{a.min_delta:.2f} <= |delta| <= {a.max_delta:.2f}")
            return 2

        tipo = "PUT" if side == "put" else "CALL"
        in_side = df[(df["Tipo"].str.upper() == tipo) & (df["DTE"] > 0)
                     & (df["DTE"] <= a.max_dte)]
        excluded = int((in_side["Delta"].abs() > a.max_delta).sum())
        if excluded:
            print(f"             ({excluded} deeper leg(s) past |delta| "
                  f"{a.max_delta:.2f} left out)")

        cands, dropped = enrich_tradability(mt5, cands, want_quotes=not a.no_quotes)
        if dropped:
            print(f"             ({dropped} leg(s) not offered or not tradeable here)")
        if cands.empty:
            print(f"\n[X] none of the {side} legs are tradeable at this broker")
            return 2

        t = size_table(cands, futures_delta, a.lot_size)
        print()
        print(f"{'ticker':<12}{'strike':>8}{'dte':>5}{'delta':>8}{'IV':>7}"
              f"{'bid':>7}{'ask':>7}{'spr%':>7}{'size':>8}{'cross R$':>10}"
              f"{'resid':>8}")
        for _, r in t.iterrows():
            q = (f"{r.bid:>7.2f}{r.ask:>7.2f}{r.spread_pct:>6.1f}%"
                 if np.isfinite(r.spread_pct) else f"{'-':>7}{'-':>7}{'-':>7}")
            x = (f"{r.cross_brl:>10,.0f}" if np.isfinite(r.cross_brl)
                 else f"{'-':>10}")
            print(f"{r.ticker:<12}{r.strike:>8.2f}{r.dte:>5.0f}{r.delta:>8.3f}"
                  f"{r.iv * 100:>6.1f}%{q}{r.tradeable:>8,.0f}{x}"
                  f"{r.residual_pct:>+7.1f}%")

        best = pick_best(t)
        print()
        print(f"cheapest fit: {best.ticker}, {best.tradeable:,.0f} units, "
              f"leaving R${best.residual_brl:+,.1f} of delta "
              f"({best.residual_pct:+.1f}% of the futures leg).")
        if np.isfinite(best.cross_brl):
            print(f"             crossing its {best.spread_pct:.1f}% spread costs "
                  f"about R${best.cross_brl:,.0f}; premium at the offer is "
                  f"R${best.tradeable * best.ask:,.0f}.")
        else:
            print("             no live quote for it, so entry cost is unknown "
                  "(run without --no-quotes during market hours).")
        print()
        print("This is a sizing calculation at one instant. Option delta moves with "
              "spot, so a hedge set here does not stay neutral. No order was placed "
              "and this tool cannot place one.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())
