# -*- coding: utf-8 -*-
"""
Kalman Filter — $IND ↔ BOVA11 Price Mapper & Hedge Sizing
----------------------------------------------------------
Provides:
  - KalmanPriceMapper      : Kalman-based dynamic regression IND = α + β·BOVA11
  - build_ind_bova11_mapper: fits the mapper from MT5 historical data
  - calculate_hedge_options : notional-based hedge sizing
  - calculate_delta_neutral_hedge : delta-neutral hedge from live option chain

"""

import numpy as np
import pandas as pd

from constants import PERIODS, SHIFT_PERIODS


# ============================================================
# Kalman Filter — $IND ↔ BOVA11 Price Mapper
# ============================================================
class KalmanPriceMapper:
    """
    Uses a Kalman Filter to dynamically estimate the log-linear relationship
    between $IND (Bovespa index futures) and BOVA11 (Bovespa ETF):

        log(WIN) = alpha + beta * log(BOVA11)

    After fitting on historical data (always in log-price space!), converts BOVA11 prices (e.g. GEX
    strike levels) to their $IND equivalents and vice-versa.

    State vector: [alpha, beta]
    Observation:  log(WIN)_t = [1, log(BOVA11)_t] · [alpha_t, beta_t]' + noise
    """

    def __init__(self,
                 delta: float = 1e-4,
                 observation_noise: float = 100.0,
                 initial_alpha: float = 0.0,
                 initial_beta: float = 1000.0,
                 initial_variance: float = 1e4):
        """
        Parameters
        ----------
        delta : float
            Process noise scalar — controls how fast alpha/beta can drift.
        observation_noise : float
            Measurement noise variance (R). For IND points ~130 000, a
            value around 100–1000 is reasonable.
        initial_alpha : float
            Starting intercept guess.
        initial_beta : float
            Starting slope guess (IND / BOVA11 ≈ 1000).
        initial_variance : float
            Diagonal of the initial state covariance P_0.
        """
        self.delta = delta
        self.R = observation_noise

        # State: [alpha, beta]
        self.state = np.array([initial_alpha, initial_beta], dtype=np.float64)
        self.P = np.eye(2) * initial_variance        # state covariance
        self.Q = np.eye(2) * delta                    # process noise

        # History
        self.alphas: list = []
        self.betas: list = []

    # ── core update ──────────────────────────────────────────
    def update(self, ind_log: float, bova11_log: float):
        """
        Single-step Kalman update with new log-price pair.
        Both arguments must be log-prices (not linear prices).
        """
        assert ind_log < 30 and bova11_log < 10, "update() expects log-prices, not linear prices!"
        H = np.array([1.0, bova11_log])              # observation vector (log BOVA11)

        # Predict
        P_pred = self.P + self.Q

        # Innovation
        y_hat = H @ self.state
        innovation = ind_log - y_hat
        S = H @ P_pred @ H + self.R                     # innovation variance
        # Kalman gain
        K = (P_pred @ H) / S                             # (2,)

        # Update
        self.state = self.state + K * innovation
        self.P = P_pred - np.outer(K, H) @ P_pred

        self.alphas.append(self.state[0])
        self.betas.append(self.state[1])

    # ── batch fit ────────────────────────────────────────────
    def fit(self, ind_prices: np.ndarray, bova11_prices: np.ndarray) -> pd.DataFrame:
        """
        Run the filter over aligned historical arrays.
        CRITICAL: Both arrays MUST be log-prices (not linear prices)!"

        Returns a DataFrame with columns:
            ind, bova11, alpha, beta, ind_estimated, residual
        """
        assert len(ind_prices) == len(bova11_prices), "Series must be same length"
        # Enforce log-price input
        assert np.all(ind_prices < 30) and np.all(bova11_prices < 10), "fit() expects log-prices, not linear prices!"

        self.alphas.clear()
        self.betas.clear()

        for ind_log, bova11_log in zip(ind_prices, bova11_prices):
            self.update(ind_log, bova11_log)

        alphas = np.array(self.alphas)
        betas = np.array(self.betas)
        estimated = alphas + betas * bova11_prices

        return pd.DataFrame({
            'ind': ind_prices,
            'bova11': bova11_prices,
            'alpha': alphas,
            'beta': betas,
            'ind_estimated': estimated,
            'residual': ind_prices - estimated,
        })

    # ── conversion helpers ───────────────────────────────────
    @property
    def alpha(self) -> float:
        return self.state[0]

    @property
    def beta(self) -> float:
        return self.state[1]


    def bova11_to_ind(self, bova11_price: float, log_input: bool = False) -> float:
        """Convert a BOVA11 price to the corresponding $IND price.
        If the Kalman filter was fit on log prices, exponentiate the result to get the actual price.
        Set log_input=True if passing a log price, otherwise pass the actual price.
        """
        if log_input:
            ind_log = self.alpha + self.beta * bova11_price
            return np.exp(ind_log)
        else:
            # If input is price, convert to log, apply, then exponentiate
            ind_log = self.alpha + self.beta * np.log(bova11_price)
            return np.exp(ind_log)

    def ind_to_bova11(self, ind_price: float, log_input: bool = False) -> float:
        """Convert an $IND price to the corresponding BOVA11 price.
        If the Kalman filter was fit on log prices, exponentiate the result to get the actual price.
        Set log_input=True if passing a log price, otherwise pass the actual price.
        """
        if self.beta == 0:
            raise ValueError("beta is zero — filter not fitted yet")
        if log_input:
            bova11_log = (ind_price - self.alpha) / self.beta
            return np.exp(bova11_log)
        else:
            # If input is price, convert to log, apply, then exponentiate
            bova11_log = (np.log(ind_price) - self.alpha) / self.beta
            return np.exp(bova11_log)

    def convert_strikes(self, strikes: np.ndarray) -> np.ndarray:
        """Convert an array of BOVA11 option strikes to $IND equivalents."""
        return self.alpha + self.beta * np.asarray(strikes, dtype=np.float64)


# ============================================================
# Builder — fetch from MT5 and fit
# ============================================================
def build_ind_bova11_mapper(mt5_conn,
                            ind_symbol: str = "WINM26",
                            bova11_symbol: str = "BOVA11",
                            periods: int = PERIODS,
                            delta: float = 1e-4,
                            observation_noise: float = 100.0) -> KalmanPriceMapper:
    """
    Fetch historical daily close prices from MT5 for $IND and BOVA11,
    fit a KalmanPriceMapper, and return it ready for conversions.

    Parameters
    ----------
    mt5_conn : MT5Connector
        An already-initialised MT5 connector.
    ind_symbol : str
        MT5 symbol for the continuous index future (e.g. "WIN$N", "IND$").
    bova11_symbol : str
        MT5 symbol for the ETF.
    periods : int
        Number of historical bars (daily) to use for calibration.
    delta : float
        Kalman process noise.
    observation_noise : float
        Kalman measurement noise.

    Returns
    -------
    KalmanPriceMapper
        Fitted mapper. Call .bova11_to_ind(price) or .ind_to_bova11(price).
    """
    # Use combined current+previous contract data for WIN
    try:
        df_ind, _sym = mt5_conn.get_historical_futures_data("*WIN*", mt5_conn.TIMEFRAME_D1, periods, SHIFT_PERIODS)
    except Exception:
        df_ind = mt5_conn.get_data(ind_symbol, mt5_conn.TIMEFRAME_D1, periods, SHIFT_PERIODS)
    df_bova = mt5_conn.get_data(bova11_symbol, mt5_conn.TIMEFRAME_D1, periods, SHIFT_PERIODS)

    if df_ind is None or df_bova is None:
        raise RuntimeError(
            f"Could not fetch data for {ind_symbol} and/or {bova11_symbol}. "
            "Make sure both symbols are available in MT5 Market Watch."
        )

    # Align on date
    df_ind = df_ind.set_index('time')[['close']].rename(columns={'close': 'ind'})
    df_bova = df_bova.set_index('time')[['close']].rename(columns={'close': 'bova11'})
    merged = df_ind.join(df_bova, how='inner').dropna()

    if len(merged) < 5:
        raise RuntimeError(
            f"Only {len(merged)} overlapping bars -- need at least 5 for "
            "a reliable calibration."
        )


    # Calculate log prices (always fit in log space!)
    merged['ind_log'] = np.log(merged['ind'])
    merged['bova11_log'] = np.log(merged['bova11'])
    merged = merged.dropna(subset=['ind_log', 'bova11_log'])

    # Estimate sensible initial alpha+beta from OLS on last 60 log prices
    lookback = min(60, len(merged))
    # OLS: y = alpha + beta * x, so x = bova11_log, y = ind_log
    ols_coeffs = np.polyfit(
        merged['bova11_log'].values[-lookback:],
        merged['ind_log'].values[-lookback:], 1
    )
    ols_beta = ols_coeffs[0]
    ols_alpha = ols_coeffs[1]

    mapper = KalmanPriceMapper(
        delta=delta,
        observation_noise=observation_noise,
        initial_alpha=ols_alpha,
        initial_beta=ols_beta,
        initial_variance=1e-4,
    )
    # Always fit in log-price space
    results = mapper.fit(
        merged['ind_log'].values,
        merged['bova11_log'].values
    )

    print(f"[KalmanPriceMapper] Fitted on {len(merged)} daily log prices")
    print(f"  Latest alpha = {mapper.alpha:,.6f}  beta = {mapper.beta:,.6f}")
    print(f"  Residual std = {results['residual'].std():,.6f} (log price units)")
    print(f"  Example: BOVA11 log {merged['bova11_log'].iloc[-1]:.6f} -> "
          f"$IND log {mapper.bova11_to_ind(merged['bova11_log'].iloc[-1]):,.6f} "
          f"(actual {merged['ind_log'].iloc[-1]:,.6f})")

    return mapper


# ============================================================
# Intraday 15-min Builder -- auto-select best lookback
# ============================================================
# B3 regular session: ~7 hours = 28 bars of 15 min per day
BARS_PER_DAY_15M = 28

# ── Sanity guards for log-space (IND ≈ 1000 × BOVA11 → log-beta ≈ 1.0) ──
MIN_LOOKBACK_DAYS = 5         # short windows fit intraday noise → unstable beta
MIN_ALIGNED_BARS = 100        # need at least ~3.5 days of overlap to fit reliably
LOG_BETA_MIN = 0.70           # plausible structural log-slope lower bound
LOG_BETA_MAX = 1.30           # plausible structural log-slope upper bound


def _build_candidate_days(max_days: int) -> list:
    """Generate candidate lookback periods up to max_days.

    Always includes a few sensible windows (>= MIN_LOOKBACK_DAYS) plus
    whatever the user sets via PERIODS. Very short windows (1-3 days)
    are excluded because they overfit intraday noise and produce
    unstable log-betas (often 2-3x the true structural ~1.0).
    """
    base = [5, 10, 15, 20, 30]
    candidates = sorted(set([d for d in base if d <= max_days] + [max(max_days, MIN_LOOKBACK_DAYS)]))
    return candidates


def build_ind_bova11_mapper_intraday(
    mt5_conn,
    ind_symbol: str = "WINM26",
    bova11_symbol: str = "BOVA11",
    max_days: int = PERIODS,
    delta: float = 1e-3,
    observation_noise: float = 10.0,
) -> KalmanPriceMapper:
    """
    Fit a KalmanPriceMapper on 15-min bars, automatically selecting the
    lookback period that minimises out-of-sample residual error.

    The candidate lookback periods are generated from PERIODS (constants.py).
    Change PERIODS to control the max lookback tested.

    Strategy
    --------
    For each candidate lookback (up to max_days trading days) we:
      1. Fetch 15-min bars and align timestamps.
      2. Split 80% train / 20% test.
      3. Fit the Kalman filter on train.
      4. Measure mean-absolute-error (MAE) on test (in index points).
      5. Pick the lookback with lowest test MAE.

    Then re-fit the winner on the full period and return the mapper.

    Parameters
    ----------
    max_days : int
        Maximum lookback in trading days to test. Driven by PERIODS in
        constants.py. Default candidates: 1,2,3 and up to max_days.

    Returns
    -------
    KalmanPriceMapper
        Fitted on 15-min bars, ready for bova11_to_ind / ind_to_bova11.
    """
    candidate_days = _build_candidate_days(max_days)
    
    best_mae = np.inf
    best_days = candidate_days[0]
    results_table = []

    for days in candidate_days:
        n_bars = days * BARS_PER_DAY_15M + 10  # small buffer

        # Use combined current+previous contract data for WIN
        try:
            df_ind, _sym = mt5_conn.get_historical_futures_data("*WIN*", mt5_conn.TIMEFRAME_M15, n_bars, SHIFT_PERIODS)
        except Exception:
            df_ind = mt5_conn.get_data(ind_symbol, mt5_conn.TIMEFRAME_M15,
                                       n_bars, SHIFT_PERIODS)
        df_bova = mt5_conn.get_data(bova11_symbol, mt5_conn.TIMEFRAME_M15,
                                    n_bars, SHIFT_PERIODS)

        if df_ind is None or df_bova is None:
            results_table.append((days, n_bars, 0, np.nan, "no data"))
            continue

        # Align on timestamp.
        # NOTE: WIN futures price IS already quoted in index points (~130k-200k);
        # WIN_POINT_VALUE=0.20 BRL/pt is only a P&L multiplier — do NOT scale prices by it.
        df_i = df_ind.set_index('time')[['close']].rename(columns={'close': 'ind'})
        df_b = df_bova.set_index('time')[['close']].rename(columns={'close': 'bova11'})
        merged = df_i.join(df_b, how='inner').dropna()
        merged = merged[(merged['ind'] > 0) & (merged['bova11'] > 0)]

        if len(merged) < max(10, MIN_ALIGNED_BARS):
            results_table.append((days, n_bars, len(merged), np.nan, "too few bars"))
            continue

        # Log prices
        ind_log = np.log(merged['ind'].values)
        bova_log = np.log(merged['bova11'].values)

        # Debug: Print merged DataFrame head and log-price stats
        print(f"[DEBUG] Merged DataFrame shape: {merged.shape}")
        print(f"[DEBUG] Merged DataFrame head:\n{merged.head()}")
        print(f"[DEBUG] ind_log[:5]: {ind_log[:5]}")
        print(f"[DEBUG] bova_log[:5]: {bova_log[:5]}")

        # Train/test split (80/20)
        split = int(len(merged) * 0.8)
        train_ind, test_ind = ind_log[:split], ind_log[split:]
        train_bova, test_bova = bova_log[:split], bova_log[split:]

        # OLS seed -- get BOTH alpha (intercept) and beta (slope) from log-price OLS.
        # CRITICAL: alpha must be seeded too, otherwise initial_alpha=0 forces a huge
        # innovation that pushes beta to absorb log(WIN) ~12 / log(BOVA11) ~5 ~= 2.3.
        lookback = min(60, len(train_ind))
        ols_coeffs = np.polyfit(train_bova[-lookback:], train_ind[-lookback:], 1)
        ols_beta_seed = ols_coeffs[0]
        ols_alpha_seed = ols_coeffs[1]
        print(f"[DEBUG] OLS seed alpha: {ols_alpha_seed:.4f}  beta: {ols_beta_seed:.4f}")

        # Rigid Kalman: tiny process noise + tiny initial covariance keeps the
        # filter anchored near OLS so it cannot drift to implausible betas.
        mapper = KalmanPriceMapper(
            delta=1e-7,
            observation_noise=1e-3,
            initial_alpha=ols_alpha_seed,
            initial_beta=ols_beta_seed,
            initial_variance=1e-4,
        )
        mapper.fit(train_ind, train_bova)

        # Sanity check: log-beta should be ~1.0 (IND ≈ 1000 × BOVA11).
        # If the fit lands far outside the plausible range it overfit noise
        # — reject this candidate so the selector cannot pick it.
        if not (LOG_BETA_MIN <= mapper.beta <= LOG_BETA_MAX):
            results_table.append(
                (days, n_bars, len(merged), np.nan,
                 f"beta={mapper.beta:.2f} OOR")
            )
            continue

        # Evaluate on test -- step through with updates
        errors = []
        for t_ind, t_bova in zip(test_ind, test_bova):
            predicted = mapper.alpha + mapper.beta * t_bova
            error_pts = abs(np.exp(t_ind) - np.exp(predicted))
            errors.append(error_pts)
            mapper.update(t_ind, t_bova)

        mae = np.mean(errors)
        results_table.append((days, n_bars, len(merged), mae, "ok"))

        if mae < best_mae:
            best_mae = mae
            best_days = days

    # Print comparison table
    print(f"\n[KalmanPriceMapper] Intraday 15-min -- lookback selection:")
    print(f"  {'Days':>5s}  {'Bars':>6s}  {'Aligned':>7s}  {'MAE (pts)':>10s}  Status")
    print(f"  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*10}")
    for days, n_bars, n_aligned, mae, status in results_table:
        mae_str = f"{mae:>10.1f}" if np.isfinite(mae) else f"{'N/A':>10s}"
        marker = " <-- BEST" if days == best_days and np.isfinite(mae) else ""
        print(f"  {days:>5d}  {n_bars:>6d}  {n_aligned:>7d}  {mae_str}  {status}{marker}")

    # Re-fit best period on ALL data
    n_bars = best_days * BARS_PER_DAY_15M + 10
    try:
        df_ind, _sym = mt5_conn.get_historical_futures_data("*WIN*", mt5_conn.TIMEFRAME_M15, n_bars, SHIFT_PERIODS)
    except Exception:
        df_ind = mt5_conn.get_data(ind_symbol, mt5_conn.TIMEFRAME_M15,
                                   n_bars, SHIFT_PERIODS)
    df_bova = mt5_conn.get_data(bova11_symbol, mt5_conn.TIMEFRAME_M15,
                                n_bars, SHIFT_PERIODS)

    df_i = df_ind.set_index('time')[['close']].rename(columns={'close': 'ind'})
    df_b = df_bova.set_index('time')[['close']].rename(columns={'close': 'bova11'})
    merged = df_i.join(df_b, how='inner').dropna()
    merged = merged[(merged['ind'] > 0) & (merged['bova11'] > 0)]

    ind_log = np.log(merged['ind'].values)
    bova_log = np.log(merged['bova11'].values)

    lookback = min(60, len(merged))
    ols_coeffs = np.polyfit(bova_log[-lookback:], ind_log[-lookback:], 1)
    seed_beta = ols_coeffs[0]
    seed_alpha = ols_coeffs[1]

    # If OLS seed is implausible (e.g. tiny lookback, broker glitch), fall back
    # to a structural prior derived from the LATEST observed ratio (not a hardcoded 1000x):
    if not (LOG_BETA_MIN <= seed_beta <= LOG_BETA_MAX):
        print(f"  [!] OLS seed beta={seed_beta:.3f} out of range "
              f"[{LOG_BETA_MIN},{LOG_BETA_MAX}] \u2014 falling back to beta=1.0 anchored on latest observed ratio")
        seed_beta = 1.0
        # alpha so that latest log(WIN) = alpha + 1.0 * latest log(BOVA11)
        seed_alpha = float(ind_log[-1] - bova_log[-1])

    # Rigid Kalman: anchor tightly to OLS seed so beta cannot drift.
    final_mapper = KalmanPriceMapper(
        delta=1e-7,
        observation_noise=1e-3,
        initial_alpha=seed_alpha,
        initial_beta=seed_beta,
        initial_variance=1e-4,
    )
    results_df = final_mapper.fit(ind_log, bova_log)

    # Final sanity guard on the fitted log-beta.
    if not (LOG_BETA_MIN <= final_mapper.beta <= LOG_BETA_MAX):
        print(f"  [!] Final fit beta={final_mapper.beta:.3f} out of range \u2014 "
              f"clamping to beta=1.0 anchored on latest observed ratio")
        final_mapper.state[1] = 1.0
        final_mapper.state[0] = float(ind_log[-1] - bova_log[-1])

    print(f"\n  Winner: {best_days} days ({len(merged)} bars of 15-min)")
    print(f"  MAE:    {best_mae:.1f} index points")
    print(f"  alpha = {final_mapper.alpha:,.6f}  beta = {final_mapper.beta:,.6f}")
    print(f"  Residual std = {results_df['residual'].std():,.6f} (log units)")

    return final_mapper


# ============================================================
# WIN <-> BOVA11 Options Hedge Sizing
# ============================================================
WIN_POINT_VALUE = 0.20  # BRL per index point for WIN mini contracts
DEFAULT_LOT_SIZE = 100  # BOVA11 options trade in round lots of 100


def futures_delta_per_bova_point(win_contracts: float,
                                 beta: float,
                                 ind_price: float,
                                 bova11_price: float,
                                 point_value: float = WIN_POINT_VALUE) -> float:
    """BRL change in a WIN position per R$1 change in BOVA11.

    This is the quantity any BOVA11 hedge has to offset::

        dV_win/dS_bova = contracts x point_value x beta x (ind / bova)

    ``point_value x ind/bova`` converts "BRL per index point" into "BRL per R$1
    of BOVA11", and *beta* is the log-regression slope of WIN on BOVA11, so a
    1% move in the ETF is beta% in the future.

    Both factors live on the futures side only. The option leg contributes its
    delta and nothing else, which is why neither cancels out of the ratio -- an
    earlier version of this module claimed beta did, and undersized every hedge
    by roughly two orders of magnitude.
    """
    if bova11_price <= 0:
        raise ValueError("bova11_price must be positive")
    return win_contracts * point_value * beta * (ind_price / bova11_price)



def calculate_hedge_options(mapper: KalmanPriceMapper,
                            win_contracts: int = 1,
                            option_delta: float = 0.50,
                            bova11_price: float = None,
                            ind_price: float = None,
                            beta: float = None,
                            lot_size: int = DEFAULT_LOT_SIZE) -> dict:
    """
    Calculate the number of BOVA11 options needed to hedge WIN mini futures.

    Sizing is done in BRL of sensitivity to a R$1 move in BOVA11.

    The futures leg::

        futures_delta = contracts × WIN_POINT_VALUE × β × (IND / BOVA11)

    The option leg, per share, is simply its delta -- BOVA11 options are
    quoted per share, so a share with delta 0.48 gains R$0.48 per R$1::

        N_shares = futures_delta / |delta|

    Neither β nor the point value cancels: they describe how much index the
    future carries per unit of ETF, which is exactly what the hedge sizes
    against. Options trade in lots of *lot_size*, so an exact hedge is rarely
    available and the residual is returned.

    Parameters
    ----------
    mapper : KalmanPriceMapper
        Fitted Kalman mapper (provides α, β and price conversions).
    win_contracts : int
        Number of WIN mini contracts to hedge.
    option_delta : float
        Delta of the BOVA11 option chosen for the hedge (e.g. 0.50 for ATM,
        -0.30 for OTM put — pass the absolute value).
    beta : float, optional
        Log-regression slope of WIN on BOVA11. Defaults to the mapper's, or
        1.0 when neither is given.
    bova11_price : float, optional
        Current BOVA11 price. If None, derived from ind_price via the mapper.
    ind_price : float, optional
        Current $IND price. If None, derived from bova11_price via the mapper.

    Returns
    -------
    dict with keys:
        n_shares        — exact shares needed (unrounded)
        n_lots          — n_shares / lot_size, rounded to nearest
        n_options       — shares implied by n_lots (what you can actually trade)
        residual_delta  — BRL delta left after trading n_options (0 = perfect)
        futures_delta   — BRL move of the WIN leg per R$1 of BOVA11
        win_notional    — notional of the WIN position in BRL
        beta            — Kalman β used
        ind_price       — $IND price used
        bova11_price    — BOVA11 price used
    """
    if bova11_price is None and ind_price is None:
        raise ValueError("Provide at least one of bova11_price or ind_price")

    if ind_price is None:
        ind_price = mapper.bova11_to_ind(bova11_price)
    if bova11_price is None:
        bova11_price = mapper.ind_to_bova11(ind_price)

    abs_delta = abs(option_delta)
    # Explicit beta lets this be used without a fitted mapper, e.g. when the
    # prices come straight from MT5.
    if beta is None:
        beta = mapper.beta if mapper is not None else 1.0

    if abs_delta <= 0:
        raise ValueError("option_delta must be non-zero")

    win_notional = win_contracts * WIN_POINT_VALUE * ind_price
    futures_delta = futures_delta_per_bova_point(
        win_contracts, beta, ind_price, bova11_price)
    n_shares = futures_delta / abs_delta
    n_lots = int(round(n_shares / lot_size)) if lot_size else 0
    n_options = n_lots * lot_size if lot_size else int(round(n_shares))

    return {
        'n_shares': n_shares,
        'n_lots': n_lots,
        'n_options': n_options,
        'residual_delta': futures_delta - n_options * abs_delta,
        'futures_delta': futures_delta,
        'win_notional': win_notional,
        'beta': beta,
        'ind_price': ind_price,
        'bova11_price': bova11_price,
    }


def calculate_delta_neutral_hedge(mapper: KalmanPriceMapper,
                                  options_df: pd.DataFrame,
                                  spot: float,
                                  win_contracts: int = 1,
                                  side: str = 'put',
                                  max_dte: int = 60,
                                  ind_price: float = None,
                                  beta: float = None,
                                  lot_size: int = DEFAULT_LOT_SIZE) -> dict:
    """
    Estimate the number of BOVA11 options required to make a WIN futures
    position delta-neutral, picking the best candidate from the live chain.

    Everything is expressed as BRL per R$1 move in BOVA11.

        futures_delta_brl = win_contracts × WIN_POINT_VALUE × β × (IND/BOVA11)
        option_delta_brl  = Δ_opt                     (per share, quoted per share)
        N_shares          = -futures_delta_brl / Δ_opt

    β and the point value do NOT cancel -- they are what converts a futures
    contract into ETF-equivalent exposure. At WIN 178,670 and BOVA11 173.81
    one contract moves about R$202 per R$1 of BOVA11, so an ATM option near
    delta 0.48 needs roughly 420 shares, not 2.

    For a long WIN hedged with puts (Δ < 0)  → N > 0  (buy puts)
    For a short WIN hedged with calls (Δ > 0) → N > 0  (buy calls)

    The function selects the option closest to ATM within the requested
    side and DTE window, then returns the quantity and full details.

    Parameters
    ----------
    mapper : KalmanPriceMapper
        Fitted Kalman mapper (used for $IND price conversion in output).
    options_df : pd.DataFrame
        Options chain from load_b3_options_data() — must contain columns
        'Strike', 'Delta', 'Tipo', 'DTE', 'Ticker', 'IV'.
    spot : float
        Current BOVA11 spot price.
    win_contracts : int
        Number of WIN contracts to hedge (positive = long futures).
    side : str
        'put' to hedge a long futures position, 'call' for short futures.
    max_dte : int
        Maximum days-to-expiry filter for candidate options.

    Returns
    -------
    dict with keys:
        n_shares          — exact shares needed (unrounded)
        n_lots            — rounded to whole lots of lot_size
        n_options         — shares implied by n_lots (tradeable size)
        futures_delta     — BRL move of the WIN leg per R$1 of BOVA11
        ticker            — ticker of the selected option
        strike            — strike of the selected option
        option_delta      — BS delta of the selected option
        iv                — implied vol of the selected option
        dte               — days to expiry
        net_delta         — residual delta after hedge (ideally ~0)
        ind_spot          — $IND price corresponding to BOVA11 spot
        ind_strike        — $IND price corresponding to option strike
    """
    tipo = 'PUT' if side.lower() == 'put' else 'CALL'
    candidates = options_df[
        (options_df['Tipo'].str.upper() == tipo) &
        (options_df['DTE'] <= max_dte) &
        (options_df['DTE'] > 0) &
        (options_df['Delta'].abs() > 0.01)
    ].copy()

    if candidates.empty:
        raise ValueError(f"No {tipo} options found with DTE ≤ {max_dte}")

    # Pick strike closest to spot (ATM)
    candidates['dist_to_atm'] = (candidates['Strike'] - spot).abs()
    best = candidates.sort_values('dist_to_atm').iloc[0]

    opt_delta = best['Delta']  # negative for puts, positive for calls

    if ind_price is None:
        if mapper is None:
            raise ValueError("pass ind_price, or a fitted mapper to derive it")
        ind_price = mapper.bova11_to_ind(spot)
    if beta is None:
        beta = mapper.beta if mapper is not None else 1.0

    futures_delta = futures_delta_per_bova_point(win_contracts, beta, ind_price, spot)
    n_shares = abs(futures_delta / opt_delta)
    n_lots = int(round(n_shares / lot_size)) if lot_size else 0
    n_options = n_lots * lot_size if lot_size else int(round(n_shares))

    # Residual BRL delta per R$1 of BOVA11 after the hedge is on.
    net_delta = futures_delta + n_options * opt_delta

    return {
        'n_shares': n_shares,
        'n_lots': n_lots,
        'futures_delta': futures_delta,
        'n_options': n_options,
        'ticker': best['Ticker'],
        'strike': best['Strike'],
        'option_delta': opt_delta,
        'iv': best['IV'],
        'dte': int(best['DTE']),
        'net_delta': net_delta,
        'ind_spot': ind_price,
        'ind_strike': (mapper.bova11_to_ind(best['Strike'])
                       if mapper is not None else float('nan')),
    }


# ============================================================
# Kalman Parameter Grid Search Utility
# ============================================================
def kalman_grid_search(ind_prices, bova11_prices, 
                      delta_grid=None, obs_noise_grid=None, 
                      initial_alpha=0.0, initial_beta=None, initial_variance=1e4):
    """
    Grid search for best Kalman filter noise parameters on given price series.
    Returns a DataFrame with parameter combinations and their residual std.
    """
    if delta_grid is None:
        delta_grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    if obs_noise_grid is None:
        obs_noise_grid = [10, 50, 100, 250, 500, 1000]
    if initial_beta is None:
        # OLS estimate for initial beta
        initial_beta = np.polyfit(bova11_prices, ind_prices, 1)[0]

    results = []
    for delta in delta_grid:
        for obs_noise in obs_noise_grid:
            kf = KalmanPriceMapper(
                delta=delta,
                observation_noise=obs_noise,
                initial_alpha=initial_alpha,
                initial_beta=initial_beta,
                initial_variance=initial_variance,
            )
            df = kf.fit(ind_prices, bova11_prices)
            resid_std = df['residual'].std()
            results.append({
                'delta': delta,
                'observation_noise': obs_noise,
                'residual_std': resid_std,
            })
    return pd.DataFrame(results).sort_values('residual_std')
