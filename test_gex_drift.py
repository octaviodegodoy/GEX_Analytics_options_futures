# -*- coding: utf-8 -*-
"""Checks for the net-drift decomposition.

Run:  .venv/Scripts/python.exe test_gex_drift.py

The decomposition only earns trust if each term picks up its own cause and
nothing else, so the core tests change exactly one input between two synthetic
sessions and assert the other two terms stay at zero. Exits non-zero on any
failure.
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import gex_drift as gd

fails = []


def check(name, got, want, tol=None):
    if tol is not None:
        ok = bool(np.isfinite(got)) and abs(got - want) <= tol
    else:
        ok = (got == want)
    shown = f"{got:+.4f}" if isinstance(got, float) else repr(got)
    print(("  ok   " if ok else "  FAIL ") + f"{name}: {shown}"
          + (f" (want {want:+.4f} +/-{tol})" if tol is not None else f" (want {want!r})"))
    if not ok:
        fails.append(name)


EXPIRY = "2026-12-04"


def legs(sizes, iv=0.35, dte=4):
    """A small symmetric chain around 174 with the given per-strike call/put size."""
    rows = []
    for k, (c, p) in sizes.items():
        rows.append(dict(Ticker=f"C{k}", Tipo="CALL", Strike=float(k), **{"Tit.": float(c)},
                         IV=iv, DTE=dte, Expiration=EXPIRY))
        rows.append(dict(Ticker=f"P{k}", Tipo="PUT", Strike=float(k), **{"Tit.": float(p)},
                         IV=iv, DTE=dte, Expiration=EXPIRY))
    return pd.DataFrame(rows)


BASE_SIZES = {170: (1e5, 6e5), 172: (2e5, 5e5), 174: (6e5, 3e5),
              176: (5e5, 1e5), 180: (8e5, 5e4)}
A = {"date": "2026-11-26", "spot": 174.0, "oi_mode": "rtd_csv", "legs": legs(BASE_SIZES)}

print("1. only OI changes -> all of the move is OI-driven")
# pile new call OI onto 180, which should drag the centroid up
shifted = dict(BASE_SIZES); shifted[180] = (4e6, 5e4)
B = {"date": "2026-11-27", "spot": 174.0, "oi_mode": "rtd_csv", "legs": legs(shifted)}
d = gd.drift(A, B, EXPIRY)
check("centroid moved at all", abs(d["d_centroid_pct"]) > 0.05, True)
check("oi_driven carries it", d["oi_driven_pct"], d["d_centroid_pct"], tol=1e-6)
check("mechanical is zero", d["mechanical_pct"], 0.0, tol=1e-9)
check("iv_driven is zero", d["iv_driven_pct"], 0.0, tol=1e-9)

print("\n2. only spot and time change -> all of it is mechanical")
B = {"date": "2026-11-27", "spot": 178.0, "oi_mode": "rtd_csv",
     "legs": legs(BASE_SIZES, dte=3)}
d = gd.drift(A, B, EXPIRY)
check("centroid moved at all", abs(d["d_centroid_pct"]) > 0.01, True)
check("mechanical carries it", d["mechanical_pct"], d["d_centroid_pct"], tol=1e-6)
check("oi_driven is zero", d["oi_driven_pct"], 0.0, tol=1e-9)
check("iv_driven is zero", d["iv_driven_pct"], 0.0, tol=1e-9)
check("dte recorded", (d["dte_from"], d["dte_to"]), (4.0, 3.0))

print("\n3. only IV changes -> all of it is IV-driven")
B = {"date": "2026-11-27", "spot": 174.0, "oi_mode": "rtd_csv",
     "legs": legs(BASE_SIZES, iv=0.55)}
d = gd.drift(A, B, EXPIRY)
check("centroid moved at all", abs(d["d_centroid_pct"]) > 0.01, True)
check("iv_driven carries it", d["iv_driven_pct"], d["d_centroid_pct"], tol=1e-6)
check("oi_driven is zero", d["oi_driven_pct"], 0.0, tol=1e-9)
check("mechanical is zero", d["mechanical_pct"], 0.0, tol=1e-9)

print("\n4. nothing changes -> no drift at all")
B = {"date": "2026-11-27", "spot": 174.0, "oi_mode": "rtd_csv", "legs": legs(BASE_SIZES)}
d = gd.drift(A, B, EXPIRY)
for term in ("d_centroid_pct", "oi_driven_pct", "mechanical_pct", "iv_driven_pct"):
    check(f"{term} flat", d[term], 0.0, tol=1e-9)
check("walls flat", (d["d_call"], d["d_put"], d["d_flip"]), (0.0, 0.0, 0.0))

print("\n5. an expiry in only one snapshot is skipped")
check("missing expiry -> None", gd.drift(A, B, "2026-12-11"), None)

print("\n6. history only pairs same-source, different-date snapshots")
tmp = tempfile.mkdtemp()
snap = os.path.join(tmp, "snapshots")
out = os.path.join(tmp, "drift_history.csv")
gd.write_snapshot(legs(BASE_SIZES), 174.0, "RTD_CSV", date="2026-11-26", snap_dir=snap)
gd.write_snapshot(legs(shifted), 174.0, "RTD_CSV", date="2026-11-27", snap_dir=snap)
# a volume-weighted snapshot must not be compared against the OI-weighted ones
gd.write_snapshot(legs(BASE_SIZES), 174.0, "B3_HISTORY", date="2026-11-27", snap_dir=snap)
hist = gd.update_history(snap_dir=snap, out_csv=out)
check("one comparison only", len(hist), 1)
check("it is the rtd pair", hist["oi_mode"].iloc[0], "rtd_csv")
check("history written", os.path.exists(out), True)
check("it found the OI move", hist["oi_driven_pct"].iloc[0] != 0.0, True)

print("\n7. a single snapshot yields no history, and says so")
solo = os.path.join(tmp, "solo")
gd.write_snapshot(legs(BASE_SIZES), 174.0, "RTD_CSV", date="2026-11-26", snap_dir=solo)
h1 = gd.update_history(snap_dir=solo, out_csv=os.path.join(tmp, "h1.csv"))
check("empty history", h1.empty, True)
check("message explains", "needs a second session" in gd.format_latest(h1)[0], True)
check("no csv written for an empty history",
      os.path.exists(os.path.join(tmp, "h1.csv")), False)

print("\n8. snapshot round-trips, and archives the raw export when given")
chain = os.path.join(tmp, "chain.csv")
with open(chain, "w", encoding="latin-1") as fh:
    fh.write("Ativo;Volume;C. Abertos;Bid;Ask;Strike;Bid;Ask;C. Abertos;Volume;Ativo\n")
gd.write_snapshot(legs(BASE_SIZES), 174.0, "RTD_CSV", date="2026-11-28",
                  snap_dir=snap, chain_path=chain)
loaded = [s for s in gd.load_snapshots(snap) if s["date"] == "2026-11-28"]
check("snapshot loads back", len(loaded), 1)
check("spot preserved", loaded[0]["spot"], 174.0, tol=0)
check("legs preserved", len(loaded[0]["legs"]), len(legs(BASE_SIZES)))
meta = json.load(open(os.path.join(snap, "2026-11-28_rtd_csv.json"), encoding="utf-8"))
check("raw export archived", meta.get("chain"), "2026-11-28_rtd_csv_chain.csv")
check("archive exists", os.path.exists(os.path.join(snap, meta["chain"])), True)

shutil.rmtree(tmp, ignore_errors=True)

# --------------------------------------------------------- OI source guard
TWO_SIDED = ("Ativo;Volume;C. Abertos;Bid;Ask;Strike;Bid;Ask;C. Abertos;Volume;Ativo\n"
             "BOVAL174W1;3.84M;4M;0;0;174.00;0;0;318k;679k;BOVAX174W1\n")
LONG_RTD = "Asset,Strike,Cont. Abertos\nBOVAL174W1,174,4367464\n"
LONG_OTHER = "ticker,oi\nBOVAL174W1,4367464\n"


def write_chain(dirpath, name, text):
    p = os.path.join(dirpath, name)
    with open(p, "w", encoding="latin-1") as fh:
        fh.write(text)
    return p


print("\n9. the source is named from the chain's layout, not its contents")
td = tempfile.mkdtemp()
check("two-sided export", gd.classify_chain(write_chain(td, "hand.csv", TWO_SIDED)),
      gd.SOURCE_PROFIT_EXPORT)
check("RTD loop long csv", gd.classify_chain(write_chain(td, "loop.csv", LONG_RTD)),
      gd.SOURCE_RTD_LOOP)
check("some other long csv", gd.classify_chain(write_chain(td, "other.csv", LONG_OTHER)),
      gd.SOURCE_OTHER)
check("no chain at all means COTAHIST", gd.classify_chain(None), gd.SOURCE_B3)
check("missing file means COTAHIST",
      gd.classify_chain(os.path.join(td, "nope.csv")), gd.SOURCE_B3)
# two pulls from the same feed differ in content but are the SAME source
other_pull = write_chain(td, "loop2.csv",
                         "Asset,Strike,Cont. Abertos\nBOVAL174W1,174,9999999\n")
check("a different pull is still the same source",
      gd.classify_chain(other_pull), gd.SOURCE_RTD_LOOP)

print("\n10. a source switch is refused, not reported as repositioning")
snap = os.path.join(td, "snapshots")
out = os.path.join(td, "hist.csv")
gd.write_snapshot(legs(BASE_SIZES), 174.0, "RTD_CSV", date="2026-11-26", snap_dir=snap,
                  chain_path=write_chain(td, "c_hand.csv", TWO_SIDED))
gd.write_snapshot(legs(shifted), 174.0, "RTD_CSV", date="2026-11-27", snap_dir=snap,
                  chain_path=write_chain(td, "c_loop.csv", LONG_RTD))
h = gd.update_history(snap_dir=snap, out_csv=out)
check("no comparison across sources", len(h), 0)
check("and no history file is left behind", os.path.exists(out), False)

print("\n11. two snapshots from the same feed still pair")
snap2 = os.path.join(td, "snapshots2")
gd.write_snapshot(legs(BASE_SIZES), 174.0, "RTD_CSV", date="2026-11-26", snap_dir=snap2,
                  chain_path=write_chain(td, "d1.csv", LONG_RTD))
gd.write_snapshot(legs(shifted), 174.0, "RTD_CSV", date="2026-11-27", snap_dir=snap2,
                  chain_path=other_pull)
h2 = gd.update_history(snap_dir=snap2, out_csv=os.path.join(td, "hist2.csv"))
check("same feed compares", len(h2), 1)
check("and it found the OI move", bool(h2["oi_driven_pct"].iloc[0] != 0), True)

print("\n12. the source is recorded, and recovered for older snapshots")
meta = json.load(open(os.path.join(snap2, "2026-11-26_rtd_csv.json"), encoding="utf-8"))
check("recorded on write", meta.get("oi_source"), gd.SOURCE_RTD_LOOP)
check("source file noted", meta.get("oi_source_file"), "d1.csv")
# strip it, as a snapshot written before this existed would be
meta.pop("oi_source")
json.dump(meta, open(os.path.join(snap2, "2026-11-26_rtd_csv.json"), "w", encoding="utf-8"))
recovered = [s for s in gd.load_snapshots(snap2) if s["date"] == "2026-11-26"][0]
check("recovered from the archived chain", recovered["oi_source"], gd.SOURCE_RTD_LOOP)

print("\n13. a stale history is removed when nothing is comparable any more")
stale = os.path.join(td, "stale.csv")
with open(stale, "w", encoding="utf-8") as fh:
    fh.write("from_date,to_date,oi_driven_pct\n2026-11-28,2026-11-30,0.075\n")
gd.update_history(snap_dir=snap, out_csv=stale)
check("the old row does not survive", os.path.exists(stale), False)

shutil.rmtree(td, ignore_errors=True)

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
