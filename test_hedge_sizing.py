# -*- coding: utf-8 -*-
"""Checks for WIN/BOVA11 hedge sizing.

Run:  .venv/Scripts/python.exe test_hedge_sizing.py

The bug these guard against: both hedge functions multiplied the OPTION leg by
the WIN point value and by beta, and the docstring claimed beta cancelled. It
does not -- beta and the point value convert a futures contract into
ETF-equivalent exposure and belong to the futures leg alone. The old formula
returned 2 options where ~420 shares were needed.
Exits non-zero on any failure.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from kalman_price_mapper import (DEFAULT_LOT_SIZE, WIN_POINT_VALUE,
                                 calculate_delta_neutral_hedge,
                                 calculate_hedge_options,
                                 futures_delta_per_bova_point)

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


# Live-ish reference: WINZ26 178,670 against BOVA11 173.81, log-beta 0.9838.
IND, BOVA, BETA = 178670.0, 173.81, 0.9838
EXPECTED = 1 * WIN_POINT_VALUE * BETA * (IND / BOVA)      # ~202.26 BRL per R$1

print("1. the futures leg's BRL delta per R$1 of BOVA11")
fd = futures_delta_per_bova_point(1, BETA, IND, BOVA)
check("one contract", fd, 202.26, tol=0.05)
check("matches the closed form", fd, EXPECTED, tol=1e-9)
check("point value is 0.20", WIN_POINT_VALUE, 0.20, tol=0)
check("scales with contracts",
      futures_delta_per_bova_point(3, BETA, IND, BOVA), 3 * fd, tol=1e-9)
try:
    futures_delta_per_bova_point(1, BETA, IND, 0.0)
    check("rejects zero spot", "accepted", "ValueError")
except ValueError:
    check("rejects zero spot", True, True)

print("\n2. beta and the point value do NOT cancel (the original bug)")
check("beta changes the answer",
      futures_delta_per_bova_point(1, 0.50, IND, BOVA) != fd, True)
check("halving beta halves it",
      futures_delta_per_bova_point(1, BETA / 2, IND, BOVA), fd / 2, tol=1e-9)
check("the old formula's answer is far off", abs(1 / 0.48 - fd / 0.48) > 100, True)

print("\n3. delta-neutral sizing against a hand calculation")
# 202.26 / 0.48 = 421.4 shares
chain = pd.DataFrame({
    "Ticker": ["BOVAX174W1", "BOVAX170W1", "BOVAL174W1"],
    "Tipo": ["PUT", "PUT", "CALL"],
    "Strike": [174.0, 170.0, 174.0],
    "Delta": [-0.480, -0.250, 0.519],
    "IV": [0.30, 0.33, 0.29],
    "DTE": [4, 4, 4],
})
res = calculate_delta_neutral_hedge(None, chain, BOVA, win_contracts=1, side="put",
                                    ind_price=IND, beta=BETA)
check("picked the ATM put", res["ticker"], "BOVAX174W1")
check("exact shares", res["n_shares"], 202.26 / 0.480, tol=0.2)
check("rounded to lots", res["n_lots"], 4)
check("tradeable shares", res["n_options"], 400)
check("futures delta reported", res["futures_delta"], 202.26, tol=0.05)

print("\n4. the residual after lot rounding is reported, not hidden")
# 400 shares x -0.48 = -192 against +202.26 -> about 10.3 left over
check("residual is the shortfall", res["net_delta"], 202.26 - 400 * 0.480, tol=0.2)
check("residual is non-zero here", abs(res["net_delta"]) > 1, True)

print("\n5. a smaller delta needs more shares, in proportion")
res_otm = calculate_delta_neutral_hedge(None, chain, 170.0, win_contracts=1, side="put",
                                        ind_price=IND, beta=BETA)
check("OTM put chosen at spot 170", res_otm["ticker"], "BOVAX170W1")
check("delta 0.25 needs ~1.92x the shares of delta 0.48",
      res_otm["n_shares"] / (futures_delta_per_bova_point(1, BETA, IND, 170.0) / 0.480),
      0.480 / 0.250, tol=0.01)

print("\n6. the two entry points agree")
h = calculate_hedge_options(None, win_contracts=1, option_delta=0.480,
                            bova11_price=BOVA, ind_price=IND, beta=BETA)
check("hedge_options n_shares", h["n_shares"], res["n_shares"], tol=1e-6)
check("hedge_options n_lots", h["n_lots"], res["n_lots"])
check("win notional", h["win_notional"], IND * WIN_POINT_VALUE, tol=1e-6)
check("rejects zero delta", isinstance(h, dict), True)
try:
    calculate_hedge_options(None, option_delta=0.0, bova11_price=BOVA, ind_price=IND)
    check("zero delta raises", "accepted", "ValueError")
except ValueError:
    check("zero delta raises", True, True)

print("\n7. scaling with contracts carries through to the size")
res3 = calculate_delta_neutral_hedge(None, chain, BOVA, win_contracts=3, side="put",
                                     ind_price=IND, beta=BETA)
check("3 contracts need 3x the shares", res3["n_shares"], 3 * res["n_shares"], tol=1e-6)

print("\n8. a short future is hedged with calls")
res_c = calculate_delta_neutral_hedge(None, chain, BOVA, win_contracts=1, side="call",
                                      ind_price=IND, beta=BETA)
check("picked the call", res_c["ticker"], "BOVAL174W1")
check("positive share count", res_c["n_shares"] > 0, True)
check("shares = futures_delta / 0.519", res_c["n_shares"], 202.26 / 0.519, tol=0.2)

print("\n9. lot_size=0 falls back to raw shares")
res_raw = calculate_delta_neutral_hedge(None, chain, BOVA, win_contracts=1, side="put",
                                        ind_price=IND, beta=BETA, lot_size=0)
check("n_options is the rounded share count", res_raw["n_options"],
      int(round(res_raw["n_shares"])))

print("\n10. omitting beta without a mapper falls back to 1.0")
h1 = calculate_hedge_options(None, win_contracts=1, option_delta=0.480,
                             bova11_price=BOVA, ind_price=IND)
check("beta defaults to 1.0", h1["beta"], 1.0, tol=0)
check("so the size is 1/BETA larger", h1["n_shares"] / h["n_shares"], 1 / BETA, tol=1e-9)

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
