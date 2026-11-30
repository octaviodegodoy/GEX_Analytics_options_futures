# -*- coding: utf-8 -*-
"""
Test the CVD wall-defense states against forward returns
--------------------------------------------------------
``Indicators/GexWallCVD.mq5`` appends one row per classified closed bar to
``gex_cvd_states.csv``. This reads that log, joins forward bar returns, and asks
the only question that matters: does ABSORB at a wall behave differently from
NO_DEFENSE at the same wall?

Three things it deliberately does the awkward way:

* **Episodes, not bars.** Consecutive bars in the same state at the same wall
  are nearly the same observation -- price sat in the zone for 25 minutes. Only
  the first bar of each run is counted, because treating five bars as five
  independent samples is how a dead signal looks significant.
* **Signed by the state's own claim.** Each state implies a direction (ABSORB
  LONG expects up, TRAP LONG expects down), so returns are flipped to that
  claim. A positive signed mean means the state was right, whichever way.
* **Permutation, not a t-test.** Returns are fat-tailed and the samples are
  small; the reported p-value comes from shuffling state labels, which assumes
  nothing about the distribution. Horizons x states means many comparisons, so
  the output says how many were run.

Usage
-----
    python cvd_state_analysis.py
    python cvd_state_analysis.py --horizons 1,3,6,12 --min-n 20
    python cvd_state_analysis.py --log D:\\somewhere\\gex_cvd_states.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

DEFAULT_LOG = os.path.join(os.environ.get("APPDATA", ""), "MetaQuotes", "Terminal",
                           "Common", "Files", "gex_cvd_states.csv")

# What each state claims will happen next: +1 up, -1 down.
STATE_DIRECTION = {
    1: +1,   # ABSORB LONG      -- sellers absorbed at the put wall
    2: -1,   # NO DEFENSE (dn)  -- put wall giving way
    3: -1,   # TRAP LONG        -- buyers absorbed, expect to fall
    4: +1,   # BOUNCE           -- buyers won
    5: -1,   # ABSORB SHORT     -- buyers absorbed at the call wall
    6: +1,   # NO DEFENSE (up)  -- call wall giving way
    7: +1,   # TRAP SHORT       -- sellers absorbed, expect to rise
    8: -1,   # REJECTION        -- sellers won
}
ABSORB = (1, 5)
NO_DEFENSE = (2, 6)


# ------------------------------------------------------------------- the log
def _read_ragged(path, known_cols) -> pd.DataFrame:
    """Parse the ``;`` log by hand, tolerating a schema change mid-file.

    The indicator appends to whatever is already there, so a build that adds a
    column leaves a file whose header is narrower than its newer rows. Rows are
    padded or labelled against the widest layout seen rather than rejected --
    the bars recorded before the change are still observations.
    """
    with open(path, encoding="latin-1") as fh:
        lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]
    if not lines:
        return pd.DataFrame(columns=known_cols)

    header = [h.strip() for h in lines[0].split(";")]
    rows = [ln.split(";") for ln in lines[1:]]
    if not rows:
        return pd.DataFrame(columns=header)

    widest = max(len(header), max(len(r) for r in rows))
    names = list(header)
    # Name any column the header never knew about, using the canonical list
    # where it lines up so a newer file reads back under the right labels.
    for i in range(len(names), widest):
        names.append(known_cols[i] if i < len(known_cols) else f"col{i}")

    padded = [r + [None] * (widest - len(r)) if len(r) < widest else r[:widest]
              for r in rows]
    df = pd.DataFrame(padded, columns=names)

    grew = sum(1 for r in rows if len(r) > len(header))
    if grew:
        print(f"[i] {grew} of {len(rows)} rows carry columns the header predates "
              f"({', '.join(names[len(header):])}); read anyway")
    for c in df.columns:
        if c in ("time", "symbol", "state_name", "side", "walls_date",
                 "walls_expiry", "level"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def read_log(path=None) -> pd.DataFrame:
    """Parse the indicator's state log. Empty frame when there is nothing yet."""
    path = path or DEFAULT_LOG
    cols = ["time", "symbol", "period_min", "state", "state_name", "side", "wall",
            "flip", "close", "high", "low", "dist", "dP", "dC", "thr", "sp",
            "atr", "cvd", "k", "walls_date", "walls_expiry", "level"]
    if not os.path.exists(path):
        print(f"[i] no state log at {path}")
        print("    Attach GexWallCVD to a chart with InpLogStates = true and let "
              "it run a few sessions.")
        return pd.DataFrame(columns=cols)
    frames = [_read_ragged(path, cols)]
    # The indicator archives its log as <name>.<date>.old whenever the columns
    # change, so history lives across several files. Read them all.
    import glob
    for old in sorted(glob.glob(path + ".*.old")):
        prev = _read_ragged(old, cols)
        if not prev.empty:
            print(f"[i] also reading archived log {os.path.basename(old)} "
                  f"({len(prev)} rows)")
            frames.append(prev)
    df = pd.concat(frames, ignore_index=True, sort=False) if len(frames) > 1 else frames[0]
    # After a schema roll the indicator restarts from an empty file and re-logs
    # bars it had already written, so the live log and its archive overlap. The
    # same bar counted twice would inflate n in exactly the statistic that is
    # already too small to survive it.
    if not df.empty:
        key = [c for c in ("time", "symbol", "period_min", "state") if c in df.columns]
        before = len(df)
        df = df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)
        if len(df) < before:
            print(f"[i] dropped {before - len(df)} bar(s) logged in more than one file")
    if df.empty:
        print(f"[i] state log is empty: {path}")
        return df
    df["time"] = pd.to_datetime(df["time"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    for c in ("state", "period_min"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    # walls_date is written by MQL as YYYY.MM.DD; drift_history uses YYYY-MM-DD.
    if "walls_date" in df.columns:
        df["walls_day"] = pd.to_datetime(df["walls_date"].astype(str).str.replace(".", "-", regex=False),
                                         errors="coerce").dt.date
    if "walls_expiry" not in df.columns:
        df["walls_expiry"] = "-"      # logs written before the expiry was carried
    if "level" not in df.columns:
        df["level"] = "wall"          # before zones existed, every hit was a wall
    df["level"] = df["level"].fillna("wall")
    return df


def to_episodes(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the first bar of each run of the same state at the same wall.

    A run breaks on a change of state or side, or on a gap larger than one bar
    of the logged timeframe -- so a zone re-entered after a few bars away counts
    as a new episode.
    """
    if df.empty:
        return df
    out = []
    for (sym, per), g in df.groupby(["symbol", "period_min"], sort=False):
        g = g.sort_values("time")
        step = pd.Timedelta(minutes=int(per))
        prev_t = prev_state = prev_side = None
        for _, r in g.iterrows():
            contiguous = (prev_t is not None
                          and r["state"] == prev_state
                          and r["side"] == prev_side
                          and (r["time"] - prev_t) <= step * 1.5)
            if not contiguous:
                out.append(r)
            prev_t, prev_state, prev_side = r["time"], r["state"], r["side"]
    eps = pd.DataFrame(out).reset_index(drop=True)
    print(f"[*] {len(df)} logged bars -> {len(eps)} episodes "
          f"(consecutive bars in one state collapsed)")
    return eps


# -------------------------------------------------------------- bar history
def fetch_bars_mt5(symbol, period_min, start, end):
    """Closes for *symbol* between *start* and *end*, indexed by bar time."""
    import MetaTrader5 as mt5
    tf = {1: mt5.TIMEFRAME_M1, 2: mt5.TIMEFRAME_M2, 3: mt5.TIMEFRAME_M3,
          5: mt5.TIMEFRAME_M5, 10: mt5.TIMEFRAME_M10, 15: mt5.TIMEFRAME_M15,
          30: mt5.TIMEFRAME_M30, 60: mt5.TIMEFRAME_H1}.get(int(period_min))
    if tf is None:
        raise ValueError(f"unsupported period: {period_min} minutes")
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    def _as_series(rates):
        if rates is None or len(rates) == 0:
            return pd.Series(dtype=float)
        r = pd.DataFrame(rates)
        r["time"] = pd.to_datetime(r["time"], unit="s")
        return r.set_index("time")["close"].sort_index()

    closes = _as_series(mt5.copy_rates_range(
        symbol, tf, start.to_pydatetime(), end.to_pydatetime()))

    # copy_rates_range only returns what is already synchronised, and says
    # nothing when that is a shorter window than requested. Fall back to
    # counting back from the present, which pulls from the terminal's own
    # cache and triggers the history load.
    if closes.empty or closes.index.min() > start:
        span_bars = int((end - start).total_seconds() // (int(period_min) * 60)) + 50
        want = min(max(span_bars, 500), 50000)
        from_pos = _as_series(mt5.copy_rates_from_pos(symbol, tf, 0, want))
        if not from_pos.empty and (closes.empty or from_pos.index.min() < closes.index.min()):
            closes = from_pos
        if not closes.empty and closes.index.min() > start:
            print(f"[!] {symbol} {period_min}m history starts "
                  f"{closes.index.min()}, after the first episode at {start} -- "
                  f"earlier episodes cannot be scored")

    if closes.empty:
        return closes
    return closes[(closes.index >= start) & (closes.index <= end)]


def forward_returns(eps: pd.DataFrame, bars_for, horizons) -> pd.DataFrame:
    """Add ``fwd_h`` (points) and ``signed_h`` (aligned to the state's claim).

    *bars_for* is called with ``(symbol, period_min, start, end)`` and returns a
    time-indexed close series -- injectable so this is testable without MT5.
    """
    if eps.empty:
        return eps
    eps = eps.copy()
    for h in horizons:
        eps[f"fwd_{h}"] = np.nan
    for (sym, per), g in eps.groupby(["symbol", "period_min"], sort=False):
        step = pd.Timedelta(minutes=int(per))
        pad = step * (max(horizons) + 5)
        closes = bars_for(sym, int(per), g["time"].min() - step, g["time"].max() + pad)
        if closes is None or len(closes) == 0:
            print(f"[!] no bars for {sym} {per}m -- those episodes stay unscored")
            continue
        closes = closes.sort_index()
        times = closes.index
        for idx, r in g.iterrows():
            pos = times.searchsorted(r["time"])
            if pos >= len(times) or times[pos] != r["time"]:
                continue              # the logged bar is not in the history
            base = float(closes.iloc[pos])
            for h in horizons:
                if pos + h < len(times):
                    eps.at[idx, f"fwd_{h}"] = float(closes.iloc[pos + h]) - base
    for h in horizons:
        eps[f"signed_{h}"] = eps[f"fwd_{h}"] * eps["state"].map(STATE_DIRECTION)
    return eps


# --------------------------------------------------------------- drift join
DEFAULT_DRIFT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "drift_history.csv")

DRIFT_COLS = ["d_centroid_pct", "oi_driven_pct", "mechanical_pct",
              "iv_driven_pct", "residual_pct", "spot_from", "spot_to"]


def read_drift_history(path=None) -> pd.DataFrame:
    """Load drift_history.csv, or an empty frame when there is none yet."""
    path = path or DEFAULT_DRIFT
    if not os.path.exists(path):
        print(f"[i] no drift history at {path}")
        print("    Run the report on two separate sessions first.")
        return pd.DataFrame()
    h = pd.read_csv(path)
    if h.empty:
        return h
    h["walls_day"] = pd.to_datetime(h["to_date"], errors="coerce").dt.date
    return h


def join_drift(eps: pd.DataFrame, hist: pd.DataFrame,
               oi_share_threshold: float = 0.5) -> pd.DataFrame:
    """Attach each episode's drift decomposition and a bucket label.

    Matching is by the walls' own date and expiry, both of which the indicator
    copies out of the walls file it was reading -- so an episode is scored
    against the drift of exactly the structure it was judging, not whatever
    else happened to be measured that day.

    Episodes with no matching drift row (the first session of a source, or a
    day the report did not run) are kept and labelled ``no_drift``, because
    dropping them would quietly bias the comparison toward days that happen to
    have history.
    """
    eps = eps.copy()
    for c in DRIFT_COLS:
        eps[c] = np.nan
    eps["drift_bucket"] = "no_drift"
    eps["oi_share"] = np.nan
    if eps.empty or hist is None or hist.empty:
        return eps

    exact = {}
    by_day = {}
    for _, r in hist.iterrows():
        exact[(r["walls_day"], str(r.get("expiry", "")))] = r
        by_day.setdefault(r["walls_day"], []).append(r)

    matched = 0
    for idx, e in eps.iterrows():
        day = e.get("walls_day")
        if pd.isna(day):
            continue
        key = (day, str(e.get("walls_expiry", "-")))
        row = exact.get(key)
        if row is None:
            # No expiry in the log (older rows): fall back to the nearest
            # expiry measured that day, which is what the walls describe.
            same = by_day.get(day, [])
            if not same:
                continue
            row = min(same, key=lambda r: r.get("dte_to", np.inf))
        for c in DRIFT_COLS:
            if c in row:
                eps.at[idx, c] = row[c]
        parts = sum(abs(row.get(c, 0.0) or 0.0)
                    for c in ("oi_driven_pct", "mechanical_pct", "iv_driven_pct"))
        if parts > 0:
            share = abs(row.get("oi_driven_pct", 0.0) or 0.0) / parts
            eps.at[idx, "oi_share"] = share
            eps.at[idx, "drift_bucket"] = ("oi_led" if share >= oi_share_threshold
                                           else "mechanical_led")
        matched += 1

    print(f"[*] drift joined to {matched} of {len(eps)} episodes "
          f"({(eps['drift_bucket'] == 'no_drift').sum()} without history)")
    if matched:
        shares = eps["oi_share"].dropna()
        if len(shares):
            print(f"    OI share of structural move: min {shares.min():.2f} "
                  f"median {shares.median():.2f} max {shares.max():.2f} "
                  f"(bucket cut at {oi_share_threshold:.2f})")
    return eps


def stratified_summary(eps: pd.DataFrame, horizons, min_n=20) -> pd.DataFrame:
    """Signed forward move per state group per drift bucket."""
    rows = []
    eps = eps.copy()
    eps["group"] = np.where(eps["state"].isin(ABSORB), "ABSORB",
                    np.where(eps["state"].isin(NO_DEFENSE), "NO_DEFENSE", "other"))
    for (grp, bucket), g in eps.groupby(["group", "drift_bucket"], sort=True):
        for h in horizons:
            v = g[f"signed_{h}"].dropna()
            rows.append({"group": grp, "drift_bucket": bucket, "horizon": h,
                         "n": len(v),
                         "mean_pts": v.mean() if len(v) else np.nan,
                         "win_rate": (v > 0).mean() if len(v) else np.nan,
                         "enough_n": len(v) >= min_n})
    return pd.DataFrame(rows)


def absorb_by_bucket(eps, horizons, perm=10000) -> pd.DataFrame:
    """Does ABSORB pay better when the walls were genuinely repositioned?"""
    rows = []
    a_all = eps[eps["state"].isin(ABSORB)]
    for h in horizons:
        a = a_all.loc[a_all["drift_bucket"] == "oi_led", f"signed_{h}"].dropna()
        b = a_all.loc[a_all["drift_bucket"] == "mechanical_led", f"signed_{h}"].dropna()
        diff, p = permutation_p(a.values, b.values, n=perm)
        floor = permutation_floor(len(a), len(b), draws=perm)
        rows.append({"horizon": h, "n_oi_led": len(a), "n_mechanical_led": len(b),
                     "oi_led_mean": a.mean() if len(a) else np.nan,
                     "mechanical_led_mean": b.mean() if len(b) else np.nan,
                     "difference": diff, "p_permutation": p,
                     "p_floor": floor,
                     "at_floor": bool(np.isfinite(p) and np.isfinite(floor)
                                      and p <= floor * 1.05)})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- stats
def permutation_floor(n_a, n_b, draws=10000, seed=0):
    """Smallest p this test can return for groups of these sizes.

    Runs the same permutation on perfectly separated samples, so the result is
    the most extreme arrangement available. A p at the floor means the two
    groups merely failed to overlap, which small samples do by chance.
    """
    if n_a < 2 or n_b < 2:
        return float("nan")
    a = [1000.0 + i for i in range(int(n_a))]
    b = [-1000.0 - i for i in range(int(n_b))]
    return permutation_p(a, b, n=draws, seed=seed)[1]


def permutation_p(a, b, n=10000, seed=0):
    """Two-sided p for mean(a) - mean(b) under label shuffling."""
    a = np.asarray([x for x in a if np.isfinite(x)], dtype=float)
    b = np.asarray([x for x in b if np.isfinite(x)], dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    observed = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(observed):
            hits += 1
    return observed, (hits + 1) / (n + 1)


def summarise(eps: pd.DataFrame, horizons, min_n=20) -> pd.DataFrame:
    """Per-state signed forward move at each horizon."""
    rows = []
    for state, g in eps.groupby("state", sort=True):
        name = g["state_name"].iloc[0]
        for h in horizons:
            v = g[f"signed_{h}"].dropna()
            rows.append({
                "state": int(state), "state_name": name, "horizon": h,
                "n": len(v),
                "mean_pts": v.mean() if len(v) else np.nan,
                "median_pts": v.median() if len(v) else np.nan,
                "win_rate": (v > 0).mean() if len(v) else np.nan,
                "enough_n": len(v) >= min_n,
            })
    return pd.DataFrame(rows)


def absorb_vs_no_defense(eps, horizons, perm=10000):
    """The actual question, one row per horizon."""
    rows = []
    for h in horizons:
        a = eps.loc[eps["state"].isin(ABSORB), f"signed_{h}"].dropna()
        b = eps.loc[eps["state"].isin(NO_DEFENSE), f"signed_{h}"].dropna()
        diff, p = permutation_p(a.values, b.values, n=perm)
        floor = permutation_floor(len(a), len(b), draws=perm)
        rows.append({"horizon": h, "n_absorb": len(a), "n_no_defense": len(b),
                     "absorb_mean": a.mean() if len(a) else np.nan,
                     "no_defense_mean": b.mean() if len(b) else np.nan,
                     "difference": diff, "p_permutation": p,
                     "p_floor": floor,
                     "at_floor": bool(np.isfinite(p) and np.isfinite(floor)
                                      and p <= floor * 1.05)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=None, help=f"state log (default: {DEFAULT_LOG})")
    ap.add_argument("--horizons", default="1,3,6,12", help="forward bars, comma separated")
    ap.add_argument("--min-n", type=int, default=20, help="episodes before a row is trusted")
    ap.add_argument("--perm", type=int, default=10000, help="permutation draws")
    ap.add_argument("--drift", default=None,
                    help=f"drift history to stratify by (default: {DEFAULT_DRIFT})")
    ap.add_argument("--oi-share-threshold", type=float, default=0.5,
                    help="OI share of the structural move above which a day "
                         "counts as oi_led (default 0.5)")
    a = ap.parse_args(argv)
    horizons = [int(x) for x in a.horizons.split(",") if x.strip()]

    df = read_log(a.log)
    if df.empty:
        return 1
    eps = to_episodes(df)
    if eps.empty:
        print("[i] no episodes to score yet")
        return 1

    import MetaTrader5 as mt5
    from mt5_connector import MT5Connector
    conn = MT5Connector()
    try:
        eps = forward_returns(eps, fetch_bars_mt5, horizons)
    finally:
        mt5.shutdown()
        del conn

    scored = eps[[f"signed_{h}" for h in horizons]].notna().any(axis=1).sum()
    print(f"[*] {scored} of {len(eps)} episodes scored against bar history")
    print()
    print("PER-STATE SIGNED FORWARD MOVE (points, + means the state was right)")
    s = summarise(eps, horizons, a.min_n)
    print(s.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    thin = s[~s["enough_n"]]
    if not thin.empty:
        print(f"\n[!] {len(thin)} of {len(s)} rows have fewer than {a.min_n} episodes. "
              "Those means are noise, not evidence.")

    print()
    print("ABSORB vs NO_DEFENSE (the question worth asking)")
    cmp = absorb_vs_no_defense(eps, horizons, a.perm)
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(f"\n{len(horizons)} horizons tested, so treat a single p below 0.05 as "
          "one of several looks, not a discovery.")
    if "at_floor" in cmp.columns and cmp["at_floor"].any():
        hit = cmp.loc[cmp["at_floor"], "horizon"].tolist()
        print(f"[!] horizon(s) {hit}: p is at the floor this test can produce "
              "for these group sizes. That means the groups did not overlap, "
              "which small samples manage by chance. It is not evidence.")
    hist = read_drift_history(a.drift)
    eps = join_drift(eps, hist, a.oi_share_threshold)
    if not hist.empty and (eps["drift_bucket"] != "no_drift").any():
        print()
        print("BY DRIFT BUCKET -- were the walls repositioned, or just displaced?")
        st = stratified_summary(eps, horizons, a.min_n)
        print(st.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        print()
        print("ABSORB: oi_led vs mechanical_led")
        ab = absorb_by_bucket(eps, horizons, a.perm)
        print(ab.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
        print("\nSplitting rare touches into buckets compounds the sample problem: "
              "each cell needs its own ~20 episodes, not 20 in total.")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cvd_state_episodes.csv")
    eps.to_csv(out, index=False)
    print(f"\nepisodes written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
