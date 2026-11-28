# -*- coding: utf-8 -*-
"""
B3 Options Data Loader
----------------------
Fetches B3 COTAHIST data, classifies call/put, computes Greeks via
Black-Scholes.

Weighting note: the only size figure COTAHIST carries is QUATOT, the quantity
TRADED in the session (exposed here as ``Tit.``). It is NOT open interest --
COTAHIST has no OI field -- so every GEX built from this loader is a
volume-weighted gamma profile, not an OI-weighted one.
"""
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

from bs_greeks import (
    bs_gamma,
    bs_delta,
    implied_vol,
)
from di1_rate_curve import get_rate_for_date, FALLBACK_RATE

# Resolve paths so get_b3_data is importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(1, PARENT_DIR)

from get_b3_data import fetch_b3_historical_file, search_b3_historical_file


def _build_price_map(oi_override):
    """``{TICKER: mid}`` for legs the override quotes on both sides, else empty."""
    if oi_override is None or oi_override.empty or 'mid' not in oi_override.columns:
        return {}
    ov = oi_override[['ticker', 'mid']].dropna()
    ov = ov[ov['mid'] > 0]
    if ov.empty:
        return {}
    return {str(t).strip().upper(): float(m)
            for t, m in zip(ov['ticker'], ov['mid'])}


def _synthesize_unmatched_legs(df, oi_override, spot, missing_tickers):
    """Build rows for export legs COTAHIST never saw, when they can be priced.

    COTAHIST only lists options that traded, so a strike with open interest but
    no trade on the previous session is absent from the chain and would be
    dropped. If the export quotes such a leg we can price it ourselves -- but
    only the export's strike and side are known, not its expiry, so this is
    limited to the case where every matched leg shares ONE expiration and that
    date can be carried over. Legs with no live mid stay dropped: without a
    price there is no IV.

    Returns a DataFrame of new rows (possibly empty).
    """
    if not missing_tickers:
        return pd.DataFrame()
    expiries = pd.to_datetime(pd.Series(df['Expiration'])).dt.normalize().unique()
    if len(expiries) != 1:
        print(f"   [i] {len(missing_tickers)} unmatched leg(s) left out: the chain "
              f"spans {len(expiries)} expiries, so theirs cannot be inferred")
        return pd.DataFrame()

    price_map = _build_price_map(oi_override)
    ov = oi_override.copy()
    ov['_key'] = ov['ticker'].astype(str).str.strip().str.upper()
    ov = ov[ov['_key'].isin(missing_tickers)]
    ov = ov[ov['_key'].map(lambda k: np.isfinite(price_map.get(k, float('nan'))))]
    if ov.empty:
        print(f"   [i] {len(missing_tickers)} unmatched leg(s) left out: no live "
              f"two-sided quote, so no price to invert IV from")
        return pd.DataFrame()

    exp_date = pd.Timestamp(expiries[0]).to_pydatetime()
    dte = max(int(np.busday_count(datetime.now().date(), exp_date.date())), 0)
    T = max(dte / 252.0, 1 / 252)
    r = get_rate_for_date(exp_date)

    rows = []
    for _, leg in ov.iterrows():
        strike = float(leg['strike'])
        opt_type = str(leg['type']).upper()
        px = price_map[leg['_key']]
        if strike <= 0 or px <= 0:
            continue
        iv = implied_vol(px, spot, strike, T, r, opt_type.lower())
        rows.append({
            'Ticker': leg['ticker'],
            'Tipo': opt_type,
            'Strike': strike,
            'Ultimo': px,
            'Price_src': 'rtd_mid',
            'IV': iv,
            'Delta': bs_delta(spot, strike, T, r, iv, opt_type.lower()),
            'Gamma': bs_gamma(spot, strike, T, r, iv),
            'Tit.': float(leg['oi']),
            'Tit_b3_qty': 0.0,
            'VolFin': float(leg.get('volume', 0.0) or 0.0),
            'DTE': dte,
            'Expiration': pd.Timestamp(exp_date),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        print(f"   [+] Recovered {len(out)} leg(s) absent from COTAHIST by pricing "
              f"them off the chain's own book "
              f"({format(out['Tit.'].sum(), ',.0f')} OI)")
    return out


def _apply_oi_override(df, oi_override, spot=None):
    """Replace the traded-quantity weight in ``Tit.`` with real open interest.

    *oi_override* is a DataFrame of ``ticker, oi`` (as produced by
    ``get_b3_data.load_external_oi`` / ``rtd_chain_loader``). Matching is by
    ticker, so only legs the override actually covers survive: mixing true OI
    for one expiry with traded volume for another would make the GEX profile
    meaningless. The original COTAHIST figure is kept in ``Tit_b3_qty`` so the
    two weightings can still be compared.

    Returns ``(df, oi_source)``.
    """
    ov = oi_override.rename(columns={'ticker': 'Ticker'})[['Ticker', 'oi']].copy()
    ov['Ticker'] = ov['Ticker'].astype(str).str.strip().str.upper()
    ov = ov.dropna(subset=['oi']).groupby('Ticker', as_index=False)['oi'].sum()

    keys = df['Ticker'].astype(str).str.strip().str.upper()
    matched_mask = keys.isin(set(ov['Ticker']))
    n_chain, n_matched = len(df), int(matched_mask.sum())
    unmatched_override = sorted(set(ov['Ticker']) - set(keys))

    print(f"[*] OI override: {len(ov)} legs supplied, matched {n_matched}"
          f" of {n_chain} COTAHIST legs by ticker")
    if n_matched == 0:
        print("   [X] No ticker overlap -- keeping COTAHIST traded quantity")
        return df, 'b3_history'
    if unmatched_override:
        print(f"   [!] {len(unmatched_override)} supplied leg(s) absent from COTAHIST"
              f" (no close price, so no IV): {', '.join(unmatched_override[:6])}"
              + (' ...' if len(unmatched_override) > 6 else ''))

    covered = sorted(df.loc[matched_mask, 'Expiration'].unique())
    dropped_exp = sorted(set(df['Expiration'].unique()) - set(covered))
    df = df[matched_mask].copy()
    df['Ticker_key'] = df['Ticker'].astype(str).str.strip().str.upper()
    df = df.merge(ov, left_on='Ticker_key', right_on='Ticker', how='left',
                  suffixes=('', '_ov'))
    df = df.drop(columns=[c for c in ('Ticker_ov', 'Ticker_key') if c in df.columns])
    df['Tit_b3_qty'] = df['Tit.']
    df['Tit.'] = df['oi'].astype(float)
    df = df.drop(columns=['oi'])

    print(f"   Expiries covered: "
          f"{', '.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in covered)}")
    if dropped_exp:
        print(f"   Dropped {len(dropped_exp)} uncovered expiry(ies): "
              f"{', '.join(pd.Timestamp(d).strftime('%Y-%m-%d') for d in dropped_exp)}")

    extra = _synthesize_unmatched_legs(df, oi_override, spot,
                                       set(unmatched_override))
    if not extra.empty:
        df = pd.concat([df, extra], ignore_index=True, sort=False)

    print(f"   GEX weight is now TRUE OPEN INTEREST for {len(df)} legs")
    return df, 'rtd_csv'


def load_b3_options_data(underlying, spot, date=None, oi_override=None):
    """
    Fetch options from B3 historical file and compute Greeks via Black-Scholes.
    Returns DataFrame with columns:
        Ticker, Tipo, Strike, Ultimo, IV, Delta, Gamma, Tit., VolFin

    ``Tit.`` is COTAHIST QUATOT -- contracts traded, not open interest. Pass
    *oi_override* (a ``ticker, oi`` frame from ``rtd_chain_loader`` or
    ``get_b3_data.load_external_oi``) to weight the GEX by real OI instead;
    the chain is then restricted to the legs that override covers.
    """

    raw = fetch_b3_historical_file(date)
    if raw.empty:
        print("[*] Primary fetch returned no data — searching recent business days...")
        raw = search_b3_historical_file(max_attempts=7)
    if raw.empty:
        return pd.DataFrame()

    prefix = underlying[:4].upper()
    call_letters = set('ABCDEFGHIJKL')
    put_letters = set('MNOPQRSTUVWX')

    options = raw[raw['ticker'].str.startswith(prefix, na=False)].copy()
    if options.empty:
        print(f"No options found for {underlying}")
        return pd.DataFrame()

    # Classify call/put from the series letter (5th char of ticker)
    def classify_type(ticker):
        if len(ticker) > 4:
            letter = ticker[4].upper()
            if letter in call_letters:
                return 'CALL'
            elif letter in put_letters:
                return 'PUT'
        return None

    options['Tipo'] = options['ticker'].apply(classify_type)
    options = options.dropna(subset=['Tipo'])

    # Parse expiration and compute time to expiry + DTE (business days)
    now = datetime.now()
    def parse_expiration(exp_str):
        try:
            exp_date = datetime.strptime(str(exp_str).strip(), '%Y%m%d')
            dte = max(int(np.busday_count(now.date(), exp_date.date())), 0)
            T = max(dte / 252.0, 1 / 252)
            return T, dte, exp_date
        except (ValueError, TypeError):
            return 20 / 252, 20, now  # fallback ~1 month bdays

    parsed = options['expiration'].apply(parse_expiration)
    options['T'] = parsed.apply(lambda x: x[0])
    options['DTE'] = parsed.apply(lambda x: x[1])
    options['Expiration'] = parsed.apply(lambda x: x[2])

    # A live mid from the override's own book beats B3's previous close: COTAHIST
    # is only published after the session, so its prices are always D-1.
    price_map = _build_price_map(oi_override)
    if price_map:
        print(f"[*] Live mids available for {len(price_map)} leg(s) from the "
              f"external chain -- IV will come from those, not from D-1 closes")

    ivs, gammas, deltas, rates, prices, price_srcs = [], [], [], [], [], []
    for _, row in options.iterrows():
        opt_type = row['Tipo'].lower()
        strike = float(row['strike'])
        close = float(row['close'])
        T = float(row['T'])
        exp_date = row['Expiration']

        # Per-expiry rate from DI1 spline (falls back to flat SELIC)
        r = get_rate_for_date(exp_date)

        # Price for the IV inversion: live mid if the chain quoted one, else close
        mid = price_map.get(str(row['ticker']).strip().upper(), float('nan'))
        if np.isfinite(mid) and mid > 0:
            px, px_src = float(mid), 'rtd_mid'
        else:
            px, px_src = close, 'b3_close'

        # Implied vol from market price
        if px > 0 and strike > 0:
            iv = implied_vol(px, spot, strike, T, r, opt_type)
        else:
            iv = 0.30

        gammas.append(bs_gamma(spot, strike, T, r, iv))
        deltas.append(bs_delta(spot, strike, T, r, iv, opt_type))
        ivs.append(iv)  # stored as decimal
        rates.append(r)
        prices.append(px)
        price_srcs.append(px_src)

    df = pd.DataFrame({
        'Ticker': options['ticker'].values,
        'Tipo': options['Tipo'].values,
        'Strike': options['strike'].values.astype(float),
        'Ultimo': np.array(prices, dtype=float),
        'Price_src': np.array(price_srcs),
        'IV': np.array(ivs),
        'Delta': np.array(deltas),
        'Gamma': np.array(gammas),
        'Tit.': options['quantity'].values.astype(float),   # QUATOT: contracts traded, NOT open interest
        'VolFin': options['volume'].values.astype(float),
        'DTE': options['DTE'].values.astype(int),
        'Expiration': options['Expiration'].values,
    })


    # ---- Size source: COTAHIST traded quantity, unless overridden with real OI ----
    oi_source = 'b3_history'
    print("[*] Size source: B3_HISTORY traded quantity (QUATOT) -- COTAHIST carries no open interest")
    if oi_override is not None and not oi_override.empty:
        df, oi_source = _apply_oi_override(df, oi_override, spot)
        if df.empty:
            print("   [X] OI override left an empty chain")
            return df

    calls_n = (df['Tipo'] == 'CALL').sum()
    puts_n = (df['Tipo'] == 'PUT').sum()
    dte_dist = df['DTE'].value_counts().sort_index()
    print(f"[*] Built chain: {len(df)} records ({calls_n} calls, {puts_n} puts)")
    print(f"   DTE distribution: {dict(dte_dist.head(5))}")
    print("   GEX weight: " + ("TRUE open interest (external chain)"
          if oi_source == 'rtd_csv'
          else "contracts traded (OI proxy, not true open interest)"))

    # ---- Filter to only the 2 next expiring dates for GEX analysis ----
    today = pd.Timestamp.now().normalize()
    df['Expiration'] = pd.to_datetime(df['Expiration'])
    all_expirations = sorted(df['Expiration'].dt.normalize().unique())
    # Use strictly > today so same-day expiries (already expiring today) are excluded
    future_expirations = [d for d in all_expirations if d > today]
    if not future_expirations:
        future_expirations = all_expirations[-2:] if len(all_expirations) >= 2 else all_expirations

    next_2 = future_expirations[:2]

    if next_2:
        df = df[df['Expiration'].dt.normalize().isin(next_2)].copy()

    print(f"\n[*] 2 NEXT EXPIRING DATES for GEX analysis:")
    for i, exp in enumerate(next_2, 1):
        exp_ts = pd.Timestamp(exp)
        dte = max(int(np.busday_count(today.date(), exp_ts.date())), 0)
        n_opts = len(df[df['Expiration'].dt.normalize() == exp_ts])
        n_calls = len(df[(df['Expiration'].dt.normalize() == exp_ts) & (df['Tipo'] == 'CALL')])
        n_puts = len(df[(df['Expiration'].dt.normalize() == exp_ts) & (df['Tipo'] == 'PUT')])
        print(f"   {i}. {exp_ts.strftime('%Y-%m-%d')} ({dte} BD) — {n_opts} contracts ({n_calls}C / {n_puts}P)")
    if len(next_2) == 0:
        print("   No future expirations found in data!")

    total_after = len(df)
    print(f"[*] Filtered chain: {total_after} records (kept 2 nearest expirations only)")

    return df
