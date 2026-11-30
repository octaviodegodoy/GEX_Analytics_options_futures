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

# ---------------------------------------------------------------- drift join
HEADER_X = HEADER + ";walls_expiry"


def row_x(t, state, name, side="PUT", close=100000.0, expiry="2026-12-04",
          walls_date="2026.11.30"):
    base = row(t, state, name, side, close)
    base = base.replace(";2026.11.28", f";{walls_date}")
    return base + f";{expiry}"


def write_log_x(rows):
    p = os.path.join(tempfile.mkdtemp(), "gex_cvd_states.csv")
    with open(p, "w", encoding="latin-1") as fh:
        fh.write(HEADER_X + "\n")
        for r in rows:
            fh.write(r + "\n")
    return p


def write_drift(rows):
    p = os.path.join(tempfile.mkdtemp(), "drift_history.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


print("\n11. the date formats are reconciled (MQL writes dots, drift writes dashes)")
lx = write_log_x([row_x("2026.11.30 10:05:00", 1, "ABSORB LONG (A)")])
dx = cs.read_log(lx)
check("walls_day parsed from 2026.11.30", str(dx["walls_day"].iloc[0]), "2026-11-30")
check("walls_expiry carried", dx["walls_expiry"].iloc[0], "2026-12-04")
# same walls date as the drift history below, but no expiry column at all
old_rows = [row("2026.11.30 10:05:00", 1, "ABSORB LONG (A)")
            .replace(";2026.11.28", ";2026.11.30")]
old = cs.read_log(write_log(old_rows))
check("log without the column still loads", old["walls_expiry"].iloc[0], "-")
check("its walls_day is the drift day", str(old["walls_day"].iloc[0]), "2026-11-30")

print("\n12. join matches on date AND expiry, not date alone")
drift = write_drift([
    # same day, two expiries -- only the 12-04 row should attach
    dict(to_date="2026-11-30", expiry="2026-12-04", dte_to=4, d_centroid_pct=1.0,
         oi_driven_pct=0.9, mechanical_pct=0.1, iv_driven_pct=0.0,
         residual_pct=0.0, spot_from=171.0, spot_to=173.0),
    dict(to_date="2026-11-30", expiry="2026-12-11", dte_to=9, d_centroid_pct=-5.0,
         oi_driven_pct=0.0, mechanical_pct=-5.0, iv_driven_pct=0.0,
         residual_pct=0.0, spot_from=171.0, spot_to=173.0),
])
hist = cs.read_drift_history(drift)
check("two drift rows", len(hist), 2)
eps = cs.join_drift(cs.to_episodes(dx), hist)
check("matched the 12-04 row", float(eps["d_centroid_pct"].iloc[0]), 1.0, tol=1e-9)
check("not the 12-11 row", float(eps["mechanical_pct"].iloc[0]), 0.1, tol=1e-9)
check("oi share 0.9/(0.9+0.1)", float(eps["oi_share"].iloc[0]), 0.9, tol=1e-9)
check("bucket", eps["drift_bucket"].iloc[0], "oi_led")

print("\n13. a log with no expiry falls back to the nearest expiry that day")
eps_fb = cs.join_drift(cs.to_episodes(old), hist)
check("fell back to the 4-DTE row", float(eps_fb["d_centroid_pct"].iloc[0]), 1.0, tol=1e-9)

print("\n14. the bucket cut is honoured, and mechanical days land the other side")
mech = write_drift([dict(to_date="2026-11-30", expiry="2026-12-04", dte_to=4,
                         d_centroid_pct=1.0, oi_driven_pct=0.2, mechanical_pct=0.8,
                         iv_driven_pct=0.0, residual_pct=0.0, spot_from=171.0,
                         spot_to=173.0)])
e2 = cs.join_drift(cs.to_episodes(dx), cs.read_drift_history(mech))
check("share 0.2 -> mechanical_led", e2["drift_bucket"].iloc[0], "mechanical_led")
e3 = cs.join_drift(cs.to_episodes(dx), cs.read_drift_history(mech),
                   oi_share_threshold=0.15)
check("a lower cut flips it to oi_led", e3["drift_bucket"].iloc[0], "oi_led")

print("\n15. unmatched episodes are kept and labelled, never dropped")
far = write_drift([dict(to_date="2026-12-15", expiry="2026-12-18", dte_to=3,
                        d_centroid_pct=1.0, oi_driven_pct=1.0, mechanical_pct=0.0,
                        iv_driven_pct=0.0, residual_pct=0.0, spot_from=1.0, spot_to=1.0)])
e4 = cs.join_drift(cs.to_episodes(dx), cs.read_drift_history(far))
check("episode kept", len(e4), 1)
check("labelled no_drift", e4["drift_bucket"].iloc[0], "no_drift")
check("drift columns stay NaN", bool(np.isnan(e4["oi_driven_pct"].iloc[0])), True)
check("no drift history at all -> all no_drift",
      cs.join_drift(cs.to_episodes(dx), pd.DataFrame())["drift_bucket"].iloc[0],
      "no_drift")

print("\n16. stratified summary splits by group and bucket")
rows = ([row_x(f"2026.11.30 10:{m:02d}:00", 1, "ABSORB LONG (A)") for m in (5, 20, 35)]
        + [row_x(f"2026.11.30 11:{m:02d}:00", 2, "NO DEFENSE - dont catch")
           for m in (5, 20)])
eps5 = cs.to_episodes(cs.read_log(write_log_x(rows)))
eps5 = cs.forward_returns(eps5, bars_for, [1])
eps5 = cs.join_drift(eps5, hist)
st = cs.stratified_summary(eps5, [1], min_n=2)
check("ABSORB row present", int(st[(st.group == "ABSORB")]["n"].iloc[0]), 3)
check("NO_DEFENSE row present", int(st[(st.group == "NO_DEFENSE")]["n"].iloc[0]), 2)
check("both in the oi_led bucket", sorted(set(st["drift_bucket"])), ["oi_led"])

print("\n17. absorb_by_bucket needs both buckets before it reports a p")
ab = cs.absorb_by_bucket(eps5, [1], perm=200)
check("oi_led counted", int(ab["n_oi_led"].iloc[0]), 3)
check("no mechanical_led episodes", int(ab["n_mechanical_led"].iloc[0]), 0)
check("p is nan with one empty bucket", bool(np.isnan(ab["p_permutation"].iloc[0])), True)


# ------------------------------------------------- ragged logs and the p floor
print("\n18. a log whose columns changed mid-file is still readable")
rag = os.path.join(tempfile.mkdtemp(), "gex_cvd_states.csv")
with open(rag, "w", encoding="latin-1") as fh:
    # exactly what the live file looked like: a header from the build before
    # `level` existed, then a row written by the build after it
    fh.write(HEADER_X + "\n")
    fh.write(row("2026.11.30 10:15:00", 2, "NO DEFENSE - dont catch")
             + ";2026-12-04\n")
    fh.write(row("2026.11.30 10:30:00", 1, "ABSORB LONG (A)")
             + ";2026-12-04;zone\n")
d = cs.read_log(rag)
check("both rows survive", len(d), 2)
check("the new column is named", "level" in d.columns, True)
check("older row defaults to wall", d["level"].iloc[0], "wall")
check("newer row keeps zone", d["level"].iloc[1], "zone")
check("numbers still parse", float(d["close"].iloc[0]), 100000.0, tol=0)

print("\n19. a short row is padded rather than dropped")
rag2 = os.path.join(tempfile.mkdtemp(), "gex_cvd_states.csv")
with open(rag2, "w", encoding="latin-1") as fh:
    fh.write(HEADER_X + ";level\n")
    # row stops short: no level field at all
    fh.write(row("2026.11.30 10:15:00", 2, "NO DEFENSE - dont catch")
             + ";2026-12-04\n")
d2 = cs.read_log(rag2)
check("row kept", len(d2), 1)
check("missing level filled", d2["level"].iloc[0], "wall")

print("\n20. the permutation floor exposes samples too small to mean anything")
f_small = cs.permutation_floor(2, 6, draws=5000, seed=3)
f_big = cs.permutation_floor(20, 20, draws=5000, seed=3)
check("2 vs 6 cannot go below ~0.036", abs(f_small - 0.036) < 0.01, True)
check("20 vs 20 can reach 0", f_big < 0.001, True)
check("too few for a test at all -> nan", bool(np.isnan(cs.permutation_floor(1, 6))), True)
# a maximally separated tiny sample lands exactly on its floor
d_obs, p_obs = cs.permutation_p([1000.0, 1001.0],
                                [-1000.0, -1001.0, -1002.0, -1003.0, -1004.0, -1005.0],
                                n=5000, seed=3)
check("observed p equals the floor", abs(p_obs - f_small) < 1e-9, True)

print("\n21. a bar present in both the live log and its archive counts once")
# After a schema roll the indicator starts an empty file and re-logs bars it
# had already written, so the two files overlap.
rolldir = tempfile.mkdtemp()
live = os.path.join(rolldir, "gex_cvd_states.csv")
arch = live + ".20261130.old"
shared = row("2026.11.30 10:15:00", 2, "NO DEFENSE - dont catch") + ";2026-12-04"
only_old = row("2026.11.30 12:30:00", 6, "NO DEFENSE - breakout") + ";2026-12-04"
with open(arch, "w", encoding="latin-1") as fh:
    fh.write(HEADER_X + "\n")
    fh.write(shared + "\n")
    fh.write(only_old + "\n")
with open(live, "w", encoding="latin-1") as fh:
    fh.write(HEADER_X + "\n")
    fh.write(shared + "\n")          # the duplicate
d = cs.read_log(live)
check("three rows on disk, two kept", len(d), 2)
check("the shared bar appears once",
      int((d["time"] == pd.Timestamp("2026-11-30 10:15:00")).sum()), 1)
check("the archive-only bar survives",
      int((d["time"] == pd.Timestamp("2026-11-30 12:30:00")).sum()), 1)

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
