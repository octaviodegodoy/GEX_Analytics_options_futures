import os

PERIODS = 3
SHIFT_PERIODS = 0
MAGIC_NUMBER = 345346
GEX_MAGIC_NUMBER = 345347          # Separate magic for GEX pending orders
CALL_OPTION = 0
UNIX_DAYS_IN_SECONDS = 60*60*24
MIN_DAYS_TO_EXPIRY = 35*UNIX_DAYS_IN_SECONDS # 45 days in seconds
ASSET_SYMBOL = ["SIMH3","PCAR3","ROXO34","BOVA11","BBAS3"] # "GOAU4", "BBAS3", "BRAV3", "ITUB4", "BBDC4", "MGLU3", "RAIZ4"
PLOT_GEX = True  # Set to False to skip all GEX chart generation

# --- TRADING MODE SELECTOR ---
# Choose "CONSERVATIVE" for low-risk defaults, "MODERATE" for balanced risk
TRADING_MODE = "CONSERVATIVE"

# --- GEX Order & Monitor Settings (Base) ---
GEX_SEND_ORDERS = False           # Set to True to enable order execution
GEX_ORDER_DEVIATION = 5            # Price deviation allowed (points)
GEX_MONITOR_INTERVAL = 5          # Spot price poll interval in seconds (faster for tighter trailing)
GEX_MONITOR_ENABLED = False       # Set to True to start real-time GEX monitor after analysis

# --- Confirmation & Setup Filters (Fixed across all modes) ---
GEX_REQUIRE_5M_CONFIRMATION = True  # Require 5-minute directional confirmation before entry
GEX_CONFIRMATION_MINUTES = 5        # Confirmation window in minutes
GEX_NEUTRAL_ONLY = False            # Only enter in neutral setup (between walls and near gamma flip)
GEX_NEUTRAL_MAX_FLIP_DISTANCE_PCT = 0.005  # Max distance to flip for neutral setup (0.5%)

# --- PROFILE: CONSERVATIVE (Low risk, smaller size, fewer DCA) ---
_PROFILE_CONSERVATIVE = {
    'order_volume': 1.0,            # Minimum for WIN futures (integer lots only)
    'margin_free_pct': 0.02,        # Use only 2% of free margin as total budget
    'sl_risk_pct': 0.30,            # Stop loss as 30% of margin (tighter)
    'dca_max_orders': 1,            # Only 1 DCA addition (total = initial + 1)
    'min_signal_strength': 2,       # Require full signal strength
    'wall_proximity_pct': 0.005,    # Bracket the wall (±0.5%) so spot can land in zone
    'trailing_activation_pct': 0.30,# Trail at 30% profit
}

# --- PROFILE: MODERATE (Balanced risk, standard sizing) ---
_PROFILE_MODERATE = {
    'order_volume': 1.0,            # Standard initial size
    'margin_free_pct': 0.05,        # Use 15% of free margin as total budget
    'sl_risk_pct': 0.40,            # Stop loss as 40% of margin
    'dca_max_orders': 3,            # Up to 3 DCA additions (total = initial + 3)
    'min_signal_strength': 2,       # Require full signal strength
    'wall_proximity_pct': 0.005,    # Bracket the wall (±0.5%) so spot can land in zone
    'trailing_activation_pct': 0.30,# Trail at 30% profit
}

# --- Apply selected profile ---
_profile = _PROFILE_CONSERVATIVE if TRADING_MODE == "CONSERVATIVE" else _PROFILE_MODERATE

GEX_ORDER_VOLUME = _profile['order_volume']
GEX_MARGIN_FREE_PCT = _profile['margin_free_pct']
GEX_SL_RISK_PCT = _profile['sl_risk_pct']
GEX_DCA_MAX_ORDERS = _profile['dca_max_orders']
GEX_MIN_SIGNAL_STRENGTH = _profile['min_signal_strength']
GEX_WALL_PROXIMITY_PCT = _profile['wall_proximity_pct']
GEX_TRAILING_ACTIVATION_PCT = _profile['trailing_activation_pct']

# --- Risk & Profit Management (Shared) ---
GEX_DCA_LOSS_STEP_PCT = 0.10      # Add new order every 10% margin loss (R$50 steps)
GEX_MIN_SL_POINTS = 300           # Minimum SL distance (points) — floor after DCA compression
GEX_TRAILING_DISTANCE_FACTOR = 0.75 # Trail at 75% of original SL distance once activated
GEX_MAX_DAILY_LOSS_PCT = 0.50     # Halt new entries if daily loss exceeds 50% of budget
GEX_TP_AT_OPPOSITE_WALL = True    # Set TP at opposite GEX wall (call wall for BUY, put wall for SELL)
GEX_TRADE_WINDOW_START = "11:00"  # Earliest entry time (BRT) — skip auction + first-hour noise
GEX_TRADE_WINDOW_END = "16:30"    # Latest entry time (BRT) — skip low-liquidity close
GEX_PRE_TRADE_REFRESH_MIN = 15    # Minutes before trading window to recalculate GEX levels
FUTURES_ROLL_BUFFER_HOURS = 24    # Skip contracts expiring within this many hours (roll to next)

# --- GEX size source -------------------------------------------------------
# Which size figure weights the gamma exposure.
#   "B3_HISTORY" - COTAHIST QUATOT, i.e. contracts TRADED in the session.
#                  COTAHIST has no open-interest field, so this is a proxy.
#   "RTD_CSV"    - true open interest from a two-sided RTD chain export
#                  (the "C. Abertos" columns), read by rtd_chain_loader.
# The two give materially different walls and gamma flips, so the reports
# always print which one produced the numbers.
GEX_OI_SOURCE = "RTD_CSV"

# Two levels up from this folder is the MQL5 root, so the path follows the
# terminal it lives in rather than hard-coding an install id -- the same way
# export_rtd_oi_from_excel.ps1 resolves its output.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MQL5_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

# Written every 5 minutes by the RTD export task (GEX\RTD_OI_Export), so it is
# the freshest open interest available. The hand export from Profit Pro,
# Common/Files/bova11_options_chain.csv, is still readable -- load_external_oi
# sniffs either layout -- and is the fallback if the loop is not running.
GEX_RTD_CHAIN_PATH = os.path.join(_MQL5_ROOT, "Files", "RTD_OI.csv")

# --- Walls export for the MT5 indicator ------------------------------------
# After each run, publish the levels where Indicators/GexWallCVD.mq5 can read
# them, so its CVD wall-defense classification runs against current walls.
# The filename is deliberately NOT walls.csv: something outside this project
# keeps gap data there. Set the indicator's InpWallsFile to gex_walls.csv.
GEX_WRITE_WALLS = True
GEX_WALLS_OUT = os.path.join(
    os.environ.get("APPDATA", ""), "MetaQuotes", "Terminal", "Common",
    "Files", "gex_walls.csv")

# --- Net drift -------------------------------------------------------------
# Each run stores its legs under snapshots/ so the next one can measure how the
# structure moved, split into OI-driven / mechanical (spot + time) / IV-driven.
# Needs two sessions of the same size source before it reports anything.
GEX_WRITE_SNAPSHOT = True

# --- Delta-neutral hedged orders -------------------------------------------
# When True, every WIN order the GEX monitor sends (entries and DCA adds) is
# paired with a BOVA11 option leg sized to cancel its delta: long WIN buys
# puts, short WIN buys calls. The leg is chosen exactly as hedge_calc.py
# chooses it -- legs XP offers in MT5, |delta| inside 0.02..0.75, sized by the
# symbol's own volume step, cheapest to cross -- and the options are only ever
# BOUGHT, so the hedge cannot add unlimited risk.
#
# Order of operations, so an unhedged position never stands:
#   1. plan the hedge (read-only); if no acceptable leg, the WIN order is not sent
#   2. send the WIN order
#   3. buy the option leg, fill-or-kill
#   4. if that fails and GEX_HEDGE_UNWIND_ON_FAIL, close the WIN order just opened
# Hedge legs are closed when their WIN side has no GEX position left (stop,
# target, end of window). The hedge is set at entry and NOT rebalanced as
# option delta drifts with spot.
# Has no effect unless GEX_SEND_ORDERS and GEX_MONITOR_ENABLED are also True.
GEX_DELTA_NEUTRAL_HEDGE = False
GEX_HEDGE_MAGIC_NUMBER = 345348     # separate magic so hedge legs are identifiable
GEX_HEDGE_MAX_SPREAD_PCT = 10.0     # refuse a leg whose bid-ask exceeds this % of mid
GEX_HEDGE_MAX_DTE = 60              # furthest option expiry to hedge with (days)
GEX_HEDGE_DEVIATION = 5             # option price deviation allowed (points of R$0.01)
GEX_HEDGE_UNWIND_ON_FAIL = True     # close the WIN order if its hedge does not fill

# --- Hedging WIN orders placed by hand ---------------------------------------
# manual_hedge_watcher.py applies the same hedge to WIN positions you open from
# the MT5 window (magic 0). It has to be running: drag it from the Navigator
# (Scripts) onto any chart, or run  python manual_hedge_watcher.py.
# GEX_DELTA_NEUTRAL_HEDGE is its on switch: while it is False the watcher only
# logs what it would buy (a dry run); set it True to send the option orders.
# It does not depend on GEX_SEND_ORDERS or GEX_MONITOR_ENABLED.
# Your order is already filled when the watcher sees it, so it cannot refuse to
# send it; if no acceptable leg exists or the leg does not fill:
#   "warn"  - keep your position, log it as UNHEDGED, retry every RETRY_S seconds
#   "close" - close your WIN position
# Legs are sold when you close the WIN position, and trimmed in proportion when
# you close part of it. Positions already open when the watcher starts are left
# alone unless GEX_MANUAL_HEDGE_INCLUDE_EXISTING (or --include-existing).
GEX_MANUAL_HEDGE_MAGIC = 345349     # own magic: the monitor never closes these legs
GEX_MANUAL_HEDGE_MAGICS = (0,)      # WIN positions with these magics count as manual
GEX_MANUAL_HEDGE_ON_FAIL = "warn"   # "warn" or "close"
GEX_MANUAL_HEDGE_RETRY_S = 60       # seconds between attempts on an unhedged position
GEX_MANUAL_HEDGE_POLL_S = 2         # how often the watcher checks positions
GEX_MANUAL_HEDGE_INCLUDE_EXISTING = False  # also hedge positions open at start
