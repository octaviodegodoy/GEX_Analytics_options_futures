# -*- coding: utf-8 -*-
"""Checks for the CVD state analysis.

Run:  .venv/Scripts/python.exe test_cvd_state_analysis.py

No live log exists yet, so these run on a synthetic one with an injected price
series. The episode collapsing and the signing are the parts that decide whether
a real result is believable, so they get the most attention here.
Exits non-zero on any failure.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import cvd_state_analysis as cs

fails = []


def check(name, got, want, tol=None):
    if tol is not None:
        ok = bool(np.isfinite(got)) and abs(got - want) <= tol
    else:
        ok = (got == want)
    print(("  ok   " if ok else "  FAIL ") + f"{name}: {got!r}"
          + (f" (want {want!r}{'' if tol is None else ' +/-%s' % tol})"))
    if not ok:
        fails.append(name)


HEADER = ("time;symbol;period_min;state;state_name;side;wall;flip;close;high;low;"
          "dist;dP;dC;thr;sp;atr;cvd;k;walls_date")


def row(t, state, name, side="PUT", close=100000.0):
    return (f"{t};WINZ26;5;{state};{name};{side};99900.0;95000.0;{close};"
            f"{close + 50};{close - 50};100.0;-20.0;-5000.0;3000.0;35.0;100.0;"
            f"-12000.0;1021.0;2026.11.28")


def write_log(rows):
    p = os.path.join(tempfile.mkdtemp(), "gex_cvd_states.csv")
    with open(p, "w", encoding="latin-1") as fh:
        fh.write(HEADER + "\n")
        for r in rows:
            fh.write(r + "\n")
    return p


print("1. a missing log is reported, not crashed on")
check("missing -> empty", cs.read_log(os.path.join(tempfile.mkdtemp(), "x.csv")).empty, True)

print("\n2. consecutive bars in one state collapse to a single episode")
log = write_log([
    row("2026.11.30 10:05:00", 1, "ABSORB LONG (A)"),
    row("2026.11.30 10:10:00", 1, "ABSORB LONG (A)"),   # same run
    row("2026.11.30 10:15:00", 1, "ABSORB LONG (A)"),   # same run
    row("2026.11.30 11:00:00", 1, "ABSORB LONG (A)"),   # gap -> new episode
    row("2026.11.30 11:05:00", 2, "NO DEFENSE - dont catch"),  # state change
])
df = cs.read_log(log)
check("5 rows parsed", len(df), 5)
eps = cs.to_episodes(df)
check("3 episodes", len(eps), 3)
check("first episode time", str(eps["time"].iloc[0]), "2026-11-30 10:05:00")
check("second is the re-entry", str(eps["time"].iloc[1]), "2026-11-30 11:00:00")
check("third is the state change", int(eps["state"].iloc[2]), 2)

print("\n3. a side change also breaks the run")
log2 = write_log([
    row("2026.11.30 10:05:00", 1, "ABSORB LONG (A)", side="PUT"),
    row("2026.11.30 10:10:00", 1, "ABSORB LONG (A)", side="CALL"),
])
check("2 episodes", len(cs.to_episodes(cs.read_log(log2))), 2)

print("\n4. forward returns are signed by what the state claims")
# a price series that rises 100 points per bar from the episode bar
times = pd.date_range("2026-11-30 10:05", periods=20, freq="5min")
closes = pd.Series(np.arange(20, dtype=float) * 100 + 100000.0, index=times)


def bars_for(sym, per, start, end):
    return closes


eps = cs.forward_returns(cs.to_episodes(cs.read_log(log)), bars_for, [1, 3])
first = eps.iloc[0]
check("raw fwd_1 is +100", float(first["fwd_1"]), 100.0, tol=1e-9)
check("ABSORB LONG expects up, so signed is +100", float(first["signed_1"]), 100.0, tol=1e-9)
check("raw fwd_3 is +300", float(first["fwd_3"]), 300.0, tol=1e-9)
nd = eps[eps["state"] == 2].iloc[0]
check("NO DEFENSE expects down, so a rise signs negative",
      float(nd["signed_1"]), -100.0, tol=1e-9)

print("\n5. an episode with no future bars stays unscored rather than guessing")
short = pd.Series([100000.0], index=pd.DatetimeIndex(["2026-11-30 10:05"]))
eps2 = cs.forward_returns(cs.to_episodes(cs.read_log(log)), lambda *a: short, [1])
check("no forward bar -> NaN", bool(np.isnan(eps2["fwd_1"].iloc[0])), True)

print("\n6. a bar missing from history is skipped, not misaligned")
offset = pd.Series(np.arange(5, dtype=float) * 100 + 1.0,
                   index=pd.date_range("2026-11-30 10:07", periods=5, freq="5min"))
eps3 = cs.forward_returns(cs.to_episodes(cs.read_log(log)), lambda *a: offset, [1])
check("unaligned history -> all NaN", int(eps3["fwd_1"].notna().sum()), 0)

print("\n7. the summary flags thin samples instead of hiding them")
s = cs.summarise(eps, [1, 3], min_n=20)
check("every row flagged thin", bool((~s["enough_n"]).all()), True)
check("n is episodes not bars", int(s[s.state == 1]["n"].iloc[0]), 2)

print("\n8. permutation test behaves at the edges")
d, p = cs.permutation_p([1.0], [2.0], n=100)
check("too few -> nan p", bool(np.isnan(p)), True)
d, p = cs.permutation_p([5.0] * 10, [-5.0] * 10, n=2000, seed=1)
check("separated samples -> small p", p < 0.01, True)
check("observed difference", d, 10.0, tol=1e-9)
d, p = cs.permutation_p([1.0, -1.0] * 10, [1.0, -1.0] * 10, n=2000, seed=1)
check("identical samples -> p near 1", p > 0.5, True)

print("\n9. NaNs never reach the permutation test")
d, p = cs.permutation_p([1.0, np.nan, 2.0, 3.0], [0.0, np.nan, -1.0, -2.0], n=500, seed=2)
check("finite observed difference", bool(np.isfinite(d)), True)

print("\n10. every state has a declared direction")
check("8 states mapped", len(cs.STATE_DIRECTION), 8)
check("directions are +/-1", sorted(set(cs.STATE_DIRECTION.values())), [-1, 1])
check("absorb pair", cs.ABSORB, (1, 5))
check("no-defense pair", cs.NO_DEFENSE, (2, 6))

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
