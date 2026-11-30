# -*- coding: utf-8 -*-
"""
Net drift of the GEX structure between sessions
-----------------------------------------------
A wall that sits at 174 today and 180 tomorrow has not necessarily been
rebuilt. Spot moved, a session decayed off T, and the vol surface shifted --
any of those slide the gamma profile without a single contract changing hands.
Reading repositioning into that is the easy mistake, so this module separates
the causes by re-pricing the same structure under one changed input at a time:

    base        yesterday's OI, yesterday's spot/T, yesterday's IV
    oi_driven   TODAY's OI,     yesterday's spot/T, yesterday's IV
    mechanical  yesterday's OI, TODAY's spot/T,     yesterday's IV
    iv_driven   yesterday's OI, yesterday's spot/T, TODAY's IV
    full        today's everything

Each is reported as the centroid's move in % of spot, so the three causes can
be read against the total. ``Scripts/gex_plot.py`` does the same decomposition
with a flat IV and no IV term; this keeps the per-strike implied vols the
project already inverts, which is why the IV leg can be separated out at all.

Snapshots live in ``snapshots/``, one per (date, size source). A comparison is
only made between snapshots of the SAME expiry and the SAME size source --
holding a volume-weighted profile against an OI-weighted one would show a large
fake "OI-driven" move on the day you switched sources.
"""
import json
import os
import re
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

from bs_greeks import bs_gamma
from di1_rate_curve import get_rate_for_date
from gex_utils import find_gamma_flip

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SNAP_DIR = os.path.join(SCRIPT_DIR, "snapshots")
HISTORY_CSV = os.path.join(SCRIPT_DIR, "drift_history.csv")

_LEG_COLS = ["Ticker", "Tipo", "Strike", "Tit.", "IV", "DTE", "Expiration"]

# Where a snapshot's open interest came from. Not a content hash -- consecutive
# pulls from the same feed differ on purpose. This identifies the *feed*, so a
# switch between feeds is never mistaken for the market repositioning.
SOURCE_B3 = "b3_history"          # COTAHIST traded quantity, no external file
SOURCE_PROFIT_EXPORT = "profit_export"   # two-sided hand export from Profit Pro
SOURCE_RTD_LOOP = "rtd_loop"      # long CSV from the Excel RTD task
SOURCE_OTHER = "external_long"    # some other long ticker,oi file


def classify_chain(chain_path) -> str:
    """Name the kind of OI source a chain file represents."""
    if not chain_path or not os.path.exists(chain_path):
        return SOURCE_B3
    try:
        from rtd_chain_loader import looks_like_rtd_chain
        if looks_like_rtd_chain(chain_path):
            return SOURCE_PROFIT_EXPORT
    except ImportError:
        pass
    try:
        with open(chain_path, encoding="latin-1") as fh:
            header = fh.readline().lower()
    except OSError:
        return SOURCE_OTHER
    compact = re.sub(r"[^a-z0-9,;]", "", header)
    if "abertos" in compact and ("asset" in compact or "ativo" in compact):
        return SOURCE_RTD_LOOP
    return SOURCE_OTHER



# ---------------------------------------------------------------- snapshots
def write_snapshot(df, spot, oi_mode, weight_label=None, date=None,
                   chain_path=None, snap_dir=None):
    """Store one session's legs so a later run can measure drift against it.

    *chain_path*, when given, is archived alongside -- the raw export is what
    ``Scripts/gex_plot.py`` reads, so keeping it makes that front-end usable on
    the same history.
    """
    snap_dir = snap_dir or SNAP_DIR
    os.makedirs(snap_dir, exist_ok=True)
    day = (date or datetime.now().strftime("%Y-%m-%d"))
    if not isinstance(day, str):
        day = day.strftime("%Y-%m-%d")
    # One canonical case everywhere: the stem and the metadata must agree, or
    # grouping by source silently splits into two series that never pair up.
    mode = str(oi_mode).lower()
    stem = f"{day}_{mode}"

    legs = df[[c for c in _LEG_COLS if c in df.columns]].copy()
    legs["Expiration"] = pd.to_datetime(legs["Expiration"]).dt.strftime("%Y-%m-%d")
    legs.to_csv(os.path.join(snap_dir, stem + ".csv"), index=False)

    meta = {"date": day, "spot": float(spot), "oi_mode": mode,
            "weight_label": weight_label or "",
            "oi_source": classify_chain(chain_path),
            "oi_source_file": os.path.basename(chain_path) if chain_path else "",
            "written": datetime.now().isoformat(timespec="seconds")}
    if chain_path and os.path.exists(chain_path):
        archived = os.path.join(snap_dir, stem + "_chain.csv")
        shutil.copy(chain_path, archived)
        meta["chain"] = os.path.basename(archived)
    with open(os.path.join(snap_dir, stem + ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return os.path.join(snap_dir, stem + ".csv")


def load_snapshots(snap_dir=None):
    """Every stored snapshot, oldest first."""
    snap_dir = snap_dir or SNAP_DIR
    if not os.path.isdir(snap_dir):
        return []
    out = []
    for name in sorted(os.listdir(snap_dir)):
        if not name.endswith(".json"):
            continue
        stem = name[:-5]
        csv = os.path.join(snap_dir, stem + ".csv")
        if not os.path.exists(csv):
            continue
        with open(os.path.join(snap_dir, name), encoding="utf-8") as fh:
            meta = json.load(fh)
        legs = pd.read_csv(csv)
        if legs.empty:
            continue
        legs["Expiration"] = pd.to_datetime(legs["Expiration"]).dt.strftime("%Y-%m-%d")
        # Snapshots written before oi_source existed still archived their
        # chain, so the source can be recovered from that rather than lost.
        source = meta.get("oi_source")
        if not source:
            archived = meta.get("chain")
            source = classify_chain(os.path.join(snap_dir, archived) if archived else None)
        out.append({"stem": stem, "date": meta["date"], "spot": float(meta["spot"]),
                    "oi_mode": meta.get("oi_mode", ""), "legs": legs,
                    "oi_source": source,
                    "weight_label": meta.get("weight_label", "")})
    out.sort(key=lambda s: (s["date"], s["stem"]))
    return out


# ------------------------------------------------------------ gex structure
def _profile(legs, spot, dte_by_exp=None, iv_by_ticker=None, size_by_ticker=None):
    """Net customer GEX per strike, re-priced at an arbitrary spot / T / IV / size.

    Any of the three override maps may be None, meaning "use the leg's own".
    """
    work = legs.copy()
    if size_by_ticker is not None:
        work["Tit."] = work["Ticker"].map(size_by_ticker).fillna(work["Tit."])
    if iv_by_ticker is not None:
        work["IV"] = work["Ticker"].map(iv_by_ticker).fillna(work["IV"])
    if dte_by_exp is not None:
        work["DTE"] = work["Expiration"].map(dte_by_exp).fillna(work["DTE"])

    iv = pd.to_numeric(work["IV"], errors="coerce").fillna(0.30).to_numpy(float)
    iv = np.where((iv > 0) & np.isfinite(iv), iv, 0.30)
    K = work["Strike"].to_numpy(float)
    dte = np.maximum(pd.to_numeric(work["DTE"], errors="coerce").fillna(1).to_numpy(float), 0.0)
    T = np.maximum(dte / 252.0, 1 / 252)
    sign = np.where(work["Tipo"].astype(str).str.upper().str.contains("PUT"), -1.0, 1.0)
    size = pd.to_numeric(work["Tit."], errors="coerce").fillna(0.0).to_numpy(float)

    rates = {e: get_rate_for_date(pd.Timestamp(e).to_pydatetime())
             for e in work["Expiration"].unique()}
    r = work["Expiration"].map(rates).to_numpy(float)

    gamma = np.array([bs_gamma(spot, k, t, rr, v)
                      for k, t, rr, v in zip(K, T, r, iv)], dtype=float)
    work["GEX_customer"] = gamma * spot**2 * size * sign
    work["IV"] = iv
    work["DTE"] = dte
    return work


def _structure(priced, spot):
    """Walls, flip and |GEX|-weighted centroid, using the project's conventions."""
    by = priced.groupby("Strike", as_index=False)["GEX_customer"].sum()
    calls = priced[~priced["Tipo"].astype(str).str.upper().str.contains("PUT")]
    puts = priced[priced["Tipo"].astype(str).str.upper().str.contains("PUT")]
    cg = calls.groupby("Strike")["GEX_customer"].sum()
    pg = puts.groupby("Strike")["GEX_customer"].sum()
    ca, pb = cg[cg.index >= spot], pg[pg.index <= spot]
    w = by["GEX_customer"].abs()
    centroid = float((by["Strike"] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
    return {
        "call": float(ca.idxmax()) if not ca.empty else float("nan"),
        "put": float(pb.abs().idxmax()) if not pb.empty else float("nan"),
        "flip": float(find_gamma_flip(priced, spot)),
        "centroid": centroid,
        "total": float(by["GEX_customer"].sum()),
    }


# -------------------------------------------------------------------- drift
def drift(a, b, expiry):
    """Decompose one expiry's structural move between snapshots *a* and *b*.

    Returns None when the expiry is not in both, or either side has no legs.
    """
    la = a["legs"][a["legs"]["Expiration"] == expiry]
    lb = b["legs"][b["legs"]["Expiration"] == expiry]
    if la.empty or lb.empty:
        return None

    size_b = dict(zip(lb["Ticker"], pd.to_numeric(lb["Tit."], errors="coerce")))
    iv_b = dict(zip(lb["Ticker"], pd.to_numeric(lb["IV"], errors="coerce")))
    dte_a = {expiry: float(pd.to_numeric(la["DTE"], errors="coerce").median())}
    dte_b = {expiry: float(pd.to_numeric(lb["DTE"], errors="coerce").median())}
    Sa, Sb = a["spot"], b["spot"]

    base = _structure(_profile(la, Sa, dte_a), Sa)
    full = _structure(_profile(lb, Sb, dte_b), Sb)
    # One input changed at a time, everything else held at snapshot a.
    oi_only = _structure(_profile(la, Sa, dte_a, size_by_ticker=size_b), Sa)
    mech = _structure(_profile(la, Sb, dte_b), Sb)
    iv_only = _structure(_profile(la, Sa, dte_a, iv_by_ticker=iv_b), Sa)

    def pct(s):
        if not (np.isfinite(s["centroid"]) and np.isfinite(base["centroid"])):
            return float("nan")
        return 100.0 * (s["centroid"] - base["centroid"]) / Sb

    common = len(set(la["Ticker"]) & set(lb["Ticker"]))
    # Gamma is non-linear in spot, T and IV, so the three one-at-a-time terms do
    # not add exactly to the total. The gap is the interaction between them;
    # it is reported rather than hidden, and a large one means the causes are
    # entangled and the split should not be read too literally.
    parts = pct(oi_only) + pct(mech) + pct(iv_only)
    return {
        "residual_pct": pct(full) - parts,
        "from_date": a["date"], "to_date": b["date"], "expiry": expiry,
        "oi_mode": b["oi_mode"],
        "spot_from": Sa, "spot_to": Sb,
        "dte_from": dte_a[expiry], "dte_to": dte_b[expiry],
        "d_call": full["call"] - base["call"],
        "d_put": full["put"] - base["put"],
        "d_flip": full["flip"] - base["flip"],
        "d_centroid_pct": pct(full),
        "oi_driven_pct": pct(oi_only),
        "mechanical_pct": pct(mech),
        "iv_driven_pct": pct(iv_only),
        "legs_from": len(la), "legs_to": len(lb), "legs_common": common,
    }


def update_history(snap_dir=None, out_csv=None):
    """Recompute drift across every consecutive same-source snapshot pair.

    Returns the history DataFrame, empty when fewer than two comparable
    snapshots exist.
    """
    snaps = load_snapshots(snap_dir)
    rows = []
    skipped = []
    by_mode = {}
    for s in snaps:
        by_mode.setdefault(s["oi_mode"], []).append(s)
    for mode, series in by_mode.items():
        for a, b in zip(series[:-1], series[1:]):
            if a["date"] == b["date"]:
                continue
            if a.get("oi_source") != b.get("oi_source"):
                # Different feeds disagree on most series, so this would be
                # reported as repositioning that never happened.
                skipped.append((a["date"], b["date"],
                                a.get("oi_source"), b.get("oi_source")))
                continue
            shared = sorted(set(a["legs"]["Expiration"]) & set(b["legs"]["Expiration"]))
            for expiry in shared:
                row = drift(a, b, expiry)
                if row:
                    rows.append(row)
    for d0, d1, s0, s1 in skipped:
        print(f"[!] {d0} -> {d1} not compared: OI source changed "
              f"({s0} -> {s1}). Different feeds disagree on most series, so "
              f"the difference is not repositioning.")
    path = out_csv or HISTORY_CSV
    hist = pd.DataFrame(rows)
    if not hist.empty:
        hist = hist.sort_values(["to_date", "expiry"]).reset_index(drop=True)
        hist.to_csv(path, index=False)
    elif os.path.exists(path):
        # A history that just became empty means the rows it held are no longer
        # considered comparable. Leaving them on disk would keep publishing a
        # result this function has decided it cannot stand behind.
        os.remove(path)
        print(f"[!] removed {os.path.basename(path)}: no comparable pairs remain")
    return hist


def format_latest(hist) -> list:
    """Printable lines for the most recent comparison, or a note if there is none."""
    if hist is None or hist.empty:
        return ["NET DRIFT: needs a second session's snapshot -- none comparable yet"]
    last_day = hist["to_date"].iloc[-1]
    rows = hist[hist["to_date"] == last_day]
    out = [f"NET DRIFT {rows['from_date'].iloc[0]} -> {last_day}"]
    for _, r in rows.iterrows():
        out.append(
            f"  {r['expiry']} | spot {r['spot_from']:.2f}->{r['spot_to']:.2f} "
            f"| DTE {r['dte_from']:.0f}->{r['dte_to']:.0f} "
            f"| walls {r['d_call']:+.2f}/{r['d_put']:+.2f} flip {r['d_flip']:+.2f}")
        out.append(
            f"     centroid {r['d_centroid_pct']:+.3f}%  =  "
            f"OI {r['oi_driven_pct']:+.3f}%  |  "
            f"mechanical {r['mechanical_pct']:+.3f}%  |  "
            f"IV {r['iv_driven_pct']:+.3f}%  |  "
            f"interaction {r.get('residual_pct', float('nan')):+.3f}%   "
            f"({r['legs_common']} legs in both)")
    return out


if __name__ == "__main__":
    h = update_history()
    print("\n".join(format_latest(h)))
    if not h.empty:
        print(f"\n{len(h)} comparison(s) in {HISTORY_CSV}")
