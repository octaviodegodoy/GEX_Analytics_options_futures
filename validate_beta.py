"""
Out-of-sample validation of the WIN/BOVA11 hedge ratio
-------------------------------------------------------
Read-only. Answers one question: what beta should hedge_calc use, and how much
variance does it actually remove out of sample?

Two different betas get confused in this project:

* the **level** beta, ``log(WIN) = alpha + beta * log(BOVA11)``, which is what
  ``KalmanPriceMapper`` fits and what maps a strike to an index level;
* the **return** beta, the slope of WIN returns on BOVA11 returns, which is the
  minimum-variance hedge ratio and the only one a delta hedge cares about.

``hedge_calc`` multiplies by beta to convert futures exposure into
ETF-equivalent exposure, so it wants the return beta. It has been taking the
level beta from the Kalman fit, which is a different estimand that happens to
land nearby.

Method: walk forward. Fit on everything before a cut, measure on the block
after it, never the reverse. Hedge effectiveness is the variance removed::

    hedged = r_win - beta * r_bova
    effectiveness = 1 - Var(hedged) / Var(r_win)

A ratio only earns its place by beating beta = 1, which needs no estimation
and cannot overfit.

    python validate_beta.py
    python validate_beta.py --timeframe M5 --folds 12
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def load_aligned(mt5, win_symbol, etf_symbol, timeframe, max_bars=20000):
    """Closes for both symbols on the bars they share."""
    tf = {"M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
          "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1,
          "D1": mt5.TIMEFRAME_D1}[timeframe]

    def closes(sym):
        r = mt5.copy_rates_from_pos(sym, tf, 0, max_bars)
        if r is None or len(r) == 0:
            raise RuntimeError(f"no {timeframe} bars for {sym}: {mt5.last_error()}")
        d = pd.DataFrame(r)
        d["t"] = pd.to_datetime(d["time"], unit="s")
        return d.set_index("t")["close"].sort_index()

    w, b = closes(win_symbol), closes(etf_symbol)
    df = pd.concat({"win": w, "bova": b}, axis=1).dropna()
    return df[(df.win > 0) & (df.bova > 0)]


def returns(df):
    """Log returns, with session breaks dropped.

    A gap between sessions is not a price move either leg could have hedged,
    and including it inflates both variances with the same overnight jump.
    """
    r = pd.DataFrame({
        "win": np.log(df.win).diff(),
        "bova": np.log(df.bova).diff(),
        "day": df.index.normalize(),
    }).dropna()
    same_day = r["day"] == pd.Series(r["day"]).shift()
    return r.loc[same_day.fillna(False), ["win", "bova"]]


def drop_impossible(r, k=8.0, verbose=True):
    """Remove bars where the two legs disagree by an impossible amount.

    BOVA11's M15 history carries at least one bad print: +13.32% in a quarter
    hour on 2026-10-26 while WIN moved +0.86%. An ETF cannot do that while its
    own index future does not, and one such bar is enough to invert a whole
    fold's hedge effectiveness and poison every expanding-window fit after it.

    The test is on the DIFFERENCE between the legs, scaled by its own median
    absolute deviation, so a genuinely violent market move that both legs
    share is kept. Only disagreement is dropped.
    """
    d = r["win"] - r["bova"]
    med = d.median()
    mad = (d - med).abs().median() * 1.4826
    if not np.isfinite(mad) or mad <= 0:
        return r, r.iloc[:0]
    bad = (d - med).abs() > k * mad
    if verbose and bad.any():
        print(f"[!] dropping {int(bad.sum())} of {len(r)} bars where the legs "
              f"disagree by more than {k:g} robust sd ({k * mad * 100:.2f}%):")
        worst = r[bad].assign(diff=d[bad]).reindex(
            d[bad].abs().sort_values(ascending=False).index).head(5)
        for t, x in worst.iterrows():
            print(f"      {t}  WIN {x.win * 100:+.2f}%  BOVA {x.bova * 100:+.2f}%")
    return r[~bad], r[bad]


def ols_beta(r):
    """Minimum-variance hedge ratio: Cov(win, bova) / Var(bova)."""
    v = r["bova"].var()
    return float(r["win"].cov(r["bova"]) / v) if v > 0 else np.nan


def effectiveness(r, beta):
    """Share of WIN return variance removed by hedging at *beta*."""
    if not np.isfinite(beta):
        return np.nan
    hedged = r["win"] - beta * r["bova"]
    v = r["win"].var()
    return float(1.0 - hedged.var() / v) if v > 0 else np.nan


def kalman_level_beta(df):
    """The level beta the project's mapper would produce on this window."""
    try:
        from kalman_price_mapper import KalmanPriceMapper
        m = KalmanPriceMapper()
        # fit() asserts log-prices; handing it linear prices raises
        m.fit(np.log(df.win.to_numpy(float)), np.log(df.bova.to_numpy(float)))
        return float(m.beta)
    except Exception as exc:                       # noqa: BLE001 - reported, not hidden
        print(f"[!] level fit failed: {type(exc).__name__}: {exc}")
        return np.nan


def walk_forward(df, folds, min_train, clean=True):
    """Fit before each cut, measure after it. Never the other way round."""
    r = returns(df)
    if clean:
        r, _ = drop_impossible(r)
    n = len(r)
    if n < min_train + folds * 20:
        raise RuntimeError(f"only {n} usable returns; not enough for {folds} folds")

    edges = np.linspace(min_train, n, folds + 1).astype(int)
    rows = []
    for i in range(folds):
        a, b = edges[i], edges[i + 1]
        if b - a < 10:
            continue
        train, test = r.iloc[:a], r.iloc[a:b]
        b_ols = ols_beta(train)
        # the level fit needs prices, not returns, over the same training span
        b_lvl = kalman_level_beta(df.loc[:train.index[-1]])
        rows.append({
            "fold": i + 1,
            "train_n": len(train), "test_n": len(test),
            "test_from": test.index[0], "test_to": test.index[-1],
            "beta_ols": b_ols,
            "beta_level": b_lvl,      # a DIFFERENT estimand, shown for contrast
            "eff_ols": effectiveness(test, b_ols),
            "eff_one": effectiveness(test, 1.0),
            "eff_level": effectiveness(test, b_lvl),
            "beta_oos": ols_beta(test),       # what the test block itself implies
        })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeframe", default="M15", choices=["M5", "M15", "M30", "H1", "D1"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--min-train", type=int, default=500, help="returns before the first cut")
    ap.add_argument("--etf", default="BOVA11")
    ap.add_argument("--win", default=None, help="WIN contract (default: current)")
    ap.add_argument("--keep-outliers", action="store_true",
                    help="do not drop bars where the legs disagree impossibly")
    a = ap.parse_args(argv)

    import MetaTrader5 as mt5
    from mt5_connector import MT5Connector
    conn = MT5Connector()
    try:
        win_symbol = a.win
        if not win_symbol:
            win_symbol, _ = conn.get_win_symbols()
        df = load_aligned(mt5, win_symbol, a.etf, a.timeframe)
        r = returns(df)
        print(f"{win_symbol} vs {a.etf}, {a.timeframe}: {len(df):,} aligned bars, "
              f"{len(r):,} intraday returns")
        print(f"  {df.index.min()}  ->  {df.index.max()}")

        res = walk_forward(df, a.folds, a.min_train, clean=not a.keep_outliers)
        print()
        print(f"{'fold':>5}{'train':>8}{'test':>7}{'beta_ols':>10}{'beta_lvl':>10}"
              f"{'beta_oos':>10}{'eff_ols':>9}{'eff_1.0':>9}{'eff_lvl':>9}")
        for _, x in res.iterrows():
            print(f"{x.fold:>5.0f}{x.train_n:>8,.0f}{x.test_n:>7,.0f}"
                  f"{x.beta_ols:>10.4f}{x.beta_level:>10.4f}{x.beta_oos:>10.4f}"
                  f"{x.eff_ols:>9.3f}{x.eff_one:>9.3f}{x.eff_level:>9.3f}")

        print()
        print(f"beta (fitted)   mean {res.beta_ols.mean():.4f}   sd {res.beta_ols.std():.4f}"
              f"   range {res.beta_ols.min():.4f}-{res.beta_ols.max():.4f}")
        print(f"beta (realised) mean {res.beta_oos.mean():.4f}   sd {res.beta_oos.std():.4f}"
              f"   range {res.beta_oos.min():.4f}-{res.beta_oos.max():.4f}")
        print()
        print("out-of-sample variance removed        "
              f"{'mean':>8}{'median':>9}{'worst':>9}")
        for label, col in (("fitted return beta", res.eff_ols),
                           ("beta = 1.0", res.eff_one),
                           ("Kalman level beta", res.eff_level)):
            print(f"   {label:<34}{col.mean():>8.3f}{col.median():>9.3f}{col.min():>9.3f}")
        print("   (the level beta is the log-price slope, not a hedge ratio; a raw\n    fit of it is shown only to make the difference visible)")

        gain = res.eff_ols.median() - res.eff_one.median()
        wins = int((res.eff_ols > res.eff_one).sum())
        print()
        print(f"fitting beats beta=1 in {wins} of {len(res)} folds, "
              f"by {gain:+.4f} of variance at the median.")
        if gain <= 0.002:
            print("=> estimating beta buys essentially nothing here. beta = 1.0 is the "
                  "honest default: no fit, nothing to go stale, nothing to overfit.")
        else:
            print("=> the fitted beta earns its place.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())
