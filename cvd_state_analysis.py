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
def read_log(path=None) -> pd.DataFrame:
    """Parse the indicator's state log. Empty frame when there is nothing yet."""
    path = path or DEFAULT_LOG
    cols = ["time", "symbol", "period_min", "state", "state_name", "side", "wall",
            "flip", "close", "high", "low", "dist", "dP", "dC", "thr", "sp",
            "atr", "cvd", "k", "walls_date"]
    if not os.path.exists(path):
        print(f"[i] no state log at {path}")
        print("    Attach GexWallCVD to a chart with InpLogStates = true and let "
              "it run a few sessions.")
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, sep=";", encoding="latin-1")
    if df.empty:
        print(f"[i] state log is empty: {path}")
        return df
    df["time"] = pd.to_datetime(df["time"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    for c in ("state", "period_min"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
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
    rates = mt5.copy_rates_range(symbol, tf, pd.Timestamp(start).to_pydatetime(),
                                 pd.Timestamp(end).to_pydatetime())
    if rates is None or len(rates) == 0:
        return pd.Series(dtype=float)
    r = pd.DataFrame(rates)
    r["time"] = pd.to_datetime(r["time"], unit="s")
    return r.set_index("time")["close"]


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


# -------------------------------------------------------------------- stats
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
        rows.append({"horizon": h, "n_absorb": len(a), "n_no_defense": len(b),
                     "absorb_mean": a.mean() if len(a) else np.nan,
                     "no_defense_mean": b.mean() if len(b) else np.nan,
                     "difference": diff, "p_permutation": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=None, help=f"state log (default: {DEFAULT_LOG})")
    ap.add_argument("--horizons", default="1,3,6,12", help="forward bars, comma separated")
    ap.add_argument("--min-n", type=int, default=20, help="episodes before a row is trusted")
    ap.add_argument("--perm", type=int, default=10000, help="permutation draws")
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
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cvd_state_episodes.csv")
    eps.to_csv(out, index=False)
    print(f"\nepisodes written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
