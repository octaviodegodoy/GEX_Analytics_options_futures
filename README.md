# Options GEX Analytics

BOVA11 — B3 Brazilian options via COTAHIST + OI proxy

## What it does

- Global and range-based Put/Call Ratio
- IV skew (OTM puts vs OTM calls)
- Notional by strike (volume financeiro)
- Gamma Exposure (Customer/Dealer)
- Call/Put walls and Gamma Flip
- $IND ↔ BOVA11 Kalman regression & delta-neutral hedge sizing

## GEX size source — traded volume vs real open interest

Gamma exposure is `gamma x spot^2 x size x sign`, and there are two candidates
for *size*. They produce materially different walls and gamma flips, so every
report states which one it used.

| Source | `GEX_OI_SOURCE` | What `size` is | Where it comes from |
|---|---|---|---|
| COTAHIST | `B3_HISTORY` (default) | contracts **traded** in the session (QUATOT) | the daily B3 file, downloaded automatically |
| RTD chain | `RTD_CSV` | **true open interest** (`C. Abertos`) | a two-sided chain export you save yourself |

COTAHIST has no open-interest field at all, so `B3_HISTORY` is a volume proxy
— a one-session snapshot of flow, not of accumulated positioning. Measured on
the 2026-12-04 BOVA11 weekly with spot at 173.81, swapping only the weight:

| | traded qty | true OI |
|---|---|---|
| call wall | 174 | 180 |
| put wall | 172 | 172 |
| gamma flip | 173.98 | 159.19 |
| PCR | 0.84 | 0.32 |

Traded volume puts spot *on* the flip (transition zone); real OI puts it 14
points above one (settled positive gamma). Opposite playbooks, so pick
deliberately rather than by default.

### Using real open interest

Export the chain from your RTD sheet to the path in `GEX_RTD_CHAIN_PATH`
(default `%APPDATA%/MetaQuotes/Terminal/Common/Files/bova11_options_chain.csv`),
keeping the layout the sheet produces — `;` separated, calls to the left of
`Strike`, puts to the right, with the `C. Abertos` columns present:

```
Ativo;Volume;C. Abertos;Bid;Ask;Strike;Bid;Ask;C. Abertos;Volume;Ativo
BOVAL174W1;3.84M;4M;0.00;0.00;174.00;0.00;0.00;318k;679.43k;BOVAX174W1
```

Then either flip `GEX_OI_SOURCE = "RTD_CSV"` in `constants.py`, or run:

```
python daily_bova11_gex_report.py --oi-source rtd
python daily_bova11_gex_report.py --oi-source rtd --chain path\to\chain.csv
```

Three things to know about this path:

- **Matching is by ticker**, so the chain is cut down to the legs your export
  actually covers, and uncovered expiries are dropped rather than silently
  falling back to traded volume for them. One export of one weekly gives a
  one-expiry profile, and the run prints which expiries survived.
- **Implied vol comes from the freshest price available, per leg.** Where the
  export quotes both sides, IV is inverted from that mid; otherwise it falls
  back to B3's previous close. Every run says which, e.g. `Implied vol from 87
  leg(s) from the chain's live mid, 3 from B3's previous close`. This matters
  because the export can be refreshed during the session while COTAHIST cannot
  — an after-hours export has no quotes at all, so those runs are fresh
  positioning on a D-1 vol surface.
- **Legs absent from COTAHIST are recovered only if the export quotes them.**
  COTAHIST lists only options that traded, so a strike with open interest but
  no trade is missing from it. With a live two-sided quote such a leg can be
  priced from the export itself and is added back; with no quote there is no
  IV and it stays out. Recovery also requires every matched leg to share one
  expiry, since the export does not carry expiration dates and a multi-expiry
  chain gives nothing to carry over. The run reports which case applied.
- **The export rounds large figures.** `k`/`M` suffixes mean an OI printed as
  `6M` is only known to +/- 500,000. The reader records that half-step per leg
  and lists every value whose rounding exceeds 1%, because a rounded strike
  that happens to dominate the gamma total deserves a second look.

Run `python test_rtd_chain_loader.py` to check the reader against your own
export.

## Testing the CVD wall-defense states

`GexWallCVD.mq5` now appends one row per classified closed bar to
`gex_cvd_states.csv`, with the state and every input that produced it:

```
time;symbol;period_min;state;state_name;side;wall;flip;close;high;low;
dist;dP;dC;thr;sp;atr;cvd;k;walls_date
```

Nothing in the indicator looks forward — it records the decision and its
inputs. Forward returns are joined offline:

```
python cvd_state_analysis.py
python cvd_state_analysis.py --horizons 1,3,6,12 --min-n 20
```

Three choices in that script matter more than the output:

- **Episodes, not bars.** Price sitting in a wall zone for five bars logs five
  rows, and they are nearly one observation. Only the first bar of each run is
  counted; a run breaks on a change of state or side, or a gap of more than one
  bar. Counting the bars instead is how a dead signal clears a significance
  test.
- **Signed by the state's own claim.** Each state predicts a direction —
  ABSORB LONG expects up, TRAP LONG expects down — so returns are flipped to
  that claim and a positive mean means the state was right, whichever way it
  pointed.
- **Permutation, not a t-test.** p comes from shuffling the state labels, which
  assumes nothing about the return distribution. The script says how many
  horizons it tested, because testing four and reporting the best one is not a
  result.

The headline comparison is ABSORB against NO_DEFENSE at the same walls. That is
the claim worth falsifying: if a defended wall and an undefended one are
followed by the same move, the classification is decoration.

### Stratifying by net drift

The two halves meet here. Each logged bar carries the `walls_date` and
`walls_expiry` of the walls file the indicator was reading, and `drift_history`
carries the decomposition for that same date and expiry — so every episode can
be labelled with how its walls came to be where they were:

| bucket | meaning |
|---|---|
| `oi_led` | most of that session's structural move was real repositioning |
| `mechanical_led` | the walls mostly slid because spot and time moved |
| `no_drift` | no comparable snapshot — kept and labelled, never dropped |

The split is by the OI share of the move,
`|oi_driven| / (|oi_driven| + |mechanical| + |iv_driven|)`, cut at
`--oi-share-threshold` (0.5 by default; the run prints the observed min, median
and max so the cut can be judged rather than assumed).

Then the question the whole pipeline exists to answer:

```
ABSORB: oi_led vs mechanical_led
 horizon  n_oi_led  n_mechanical_led  oi_led_mean  mechanical_led_mean  difference  p_permutation
```

If ABSORB pays better when the walls were genuinely repositioned, drift is a
real conviction filter and worth sizing on. If the two buckets look the same,
drift is interesting but not tradeable and CVD stands alone. Either answer is
worth having, and neither is available by reasoning about dealer hedging.

Matching is on date *and* expiry, so an episode is scored against the drift of
exactly the structure it was judging. A log written before `walls_expiry`
existed falls back to the nearest expiry measured that day, which is what the
walls describe.

One warning the script repeats: splitting already-rare wall touches into drift
buckets compounds the sample problem. Each cell needs its own ~20 episodes, not
20 between them, so realistically this table is a quarter away from saying
anything — and it may never reach significance even if the effect is real.

Expect this to take a while to be answerable. Wall touches with a strong CVD
reading are rare — perhaps a handful a week — so a month of logging may
still leave fewer than the ~20 episodes per state the script asks for before it
stops flagging a row as noise. On zero data it says so and exits rather than
printing a table.

Logging is controlled by `InpLogStates` and `InpLogFile` on the indicator, and
the log lands beside the walls file (`Common\Files` while `InpUseCommon` is
true). The indicator remembers the newest row already written for that symbol
and timeframe, so a recompile or a history reload does not duplicate rows.

## Net drift — what actually moved

A wall at 174 yesterday and 180 today has not necessarily been rebuilt. Spot
moved, a session came off T, and the vol surface shifted; any of those slide the
gamma profile without a contract changing hands. Reading repositioning into that
is the easy mistake, so each run stores its legs under `snapshots/` and the next
run re-prices the same structure with one input changed at a time:

| term | what is held, what is changed |
|---|---|
| `oi_driven_pct` | **today's OI**, yesterday's spot/T/IV — real repositioning |
| `mechanical_pct` | yesterday's OI, **today's spot and T** — the frame moved |
| `iv_driven_pct` | yesterday's OI and spot/T, **today's IV** — the surface moved |
| `d_centroid_pct` | all of it, the total move of the |GEX|-weighted centroid |

Output, on real 12-04 legs against a previous session:

```
NET DRIFT 2026-11-27 -> 2026-11-28
  2026-12-04 | spot 171.81->173.81 | DTE 5->4 | walls +6.00/+2.00 flip +1.42
     centroid +0.654%  =  OI +0.265%  |  mechanical +0.404%  |  IV +0.000%
     |  interaction -0.015%   (90 legs in both)
```

The call wall appears to have jumped six points. Under a third of the centroid's
move is anyone repositioning — most of it is spot being two points higher with a
day less to run. That is the whole reason to compute this.

`interaction` is the gap between the three one-at-a-time terms and the total.
Gamma is non-linear in spot, T and IV, so they do not add exactly; the remainder
is reported rather than hidden, and a large one means the causes are entangled
and the split should not be read too literally.

Two comparisons are only made between snapshots of the **same expiry** and the
**same size source**. Holding a volume-weighted profile against an OI-weighted
one would show a huge fake "OI-driven" move on the day you switched sources.

History accumulates in `drift_history.csv`, one row per expiry per session pair.
`snapshots/` also archives the raw export it was built from, which is the format
`Scripts/gex_plot.py` reads, so that plotting front-end can work off the same
history. Both paths are ignored by git — they are local research data.

```
python daily_bova11_gex_report.py --oi-source rtd   # snapshot + drift, if a prior one exists
python daily_bova11_gex_report.py --no-snapshot     # skip it
python gex_drift.py                                 # recompute the history and print the latest
```

The first run on a given source says so rather than inventing a baseline:

```
NET DRIFT: needs a second session's snapshot -- none comparable yet
```

## Handing the levels to MT5

`MQL5/Indicators/GexWallCVD.mq5` plots session CVD from aggressor-flagged ticks
and, inside a band around each wall, classifies whether the wall is being
defended — ABSORB / NO_DEFENSE / TRAP / BOUNCE. It needs the walls in a
`key;value` file, and every run of the report publishes one:

```
Walls published for GexWallCVD.mq5 -> ...\Terminal\Common\Files\gex_walls.csv
```

```
date;2026.11.28
call_wall;180.00
put_wall;172.00
flip;159.19
oi_call;180.00
oi_put;160.00
spot;173.81
expiry;2026-12-04
weight;open interest (RTD chain)
```

On the indicator, set **`InpWallsFile` = `gex_walls.csv`** and leave
`InpUseCommon` true. The filename is deliberately not the indicator's own
default of `walls.csv`, because something outside this project keeps gap data
in that file; writing there would break it.

Control it with `GEX_WRITE_WALLS` / `GEX_WALLS_OUT` in `constants.py`, or per
run:

```
python daily_bova11_gex_report.py --oi-source rtd      # publishes OI-weighted walls
python daily_bova11_gex_report.py --walls-out D:\levels.csv
python daily_bova11_gex_report.py --no-walls
```

Whichever source you ran with is what gets published, and the `weight` key
records which — so the chart's walls and the report always agree, and the file
says why they are where they are.

Four details of the indicator's contract that `walls_export` exists to respect:

- **Levels stay in BOVA11 reais.** The indicator scales them to WIN itself,
  using the live WIN/BOVA11 ratio. Do not pre-convert.
- **`oi_call` / `oi_put` are strikes**, the heaviest call above spot and put
  below it, not contract counts. They are drawn as price lines, so a count
  there would land off the chart.
- **`call_wall` and `put_wall` must both be positive.** `LoadWalls` returns
  false otherwise, and then every bar classifies as `ST_NONE` while the CVD
  line keeps plotting — it fails silently, which is why the writer refuses to
  emit a zero.
- **`date` gates the classification.** It is parsed with `StringToTime`, must be
  `YYYY.MM.DD`, and bars before it are skipped. A future date switches the
  states off.

In the Strategy Tester, generated ticks carry no aggressor flags, so the
classifier falls back to the tick rule. Treat the wall-defense states as a
live-session signal.

## Requirements

**Python 3.10** (64-bit) — required by MetaTrader 5. The MT5 Python integration only supports the **64-bit** build. Install it from [python.org](https://www.python.org/downloads/release/python-3100/) and make sure "Add Python to PATH" is checked.

### Dependencies

```
pip install numpy pandas scipy matplotlib requests MetaTrader5
```

If `daily_bova11_gex_report.py` exits with a missing dependency error, install the full set above.

| Package | Purpose |
|---|---|
| `numpy` | Array operations, Greeks computation |
| `pandas` | DataFrames for option chains and COTAHIST data |
| `scipy` | Black-Scholes pricing (stats, optimize) |
| `matplotlib` | GEX and notional charts |
| `requests` | Downloading B3 COTAHIST files |
| `MetaTrader5` | Live market data and order execution via MT5 terminal |

### MetaTrader 5 setup

1. Install MetaTrader 5 and log in to a broker account.
2. In MT5, go to **Tools → Options → Expert Advisors** and enable **Allow Algo Trading**.
3. Place this project folder under your MT5 `Scripts` directory (e.g. `MQL5/Scripts/GEX_Analytics_options_futures`).
4. Run from a terminal or from within MT5's integrated Python environment.

### Daily report (quick run)

```
python daily_bova11_gex_report.py
```

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Main analysis & entry point (`analyze_options` + `main`) |
| `bs_greeks.py` | Black-Scholes pricing, Greeks, implied vol |
| `gex_utils.py` | Gamma flip detection |
| `gex_plots.py` | All matplotlib charts (notional, Friday GEX, all-expiry GEX) |
| `b3_options_loader.py` | B3 COTAHIST data fetch, call/put classification, Greek computation |
| `kalman_price_mapper.py` | Kalman filter $IND ↔ BOVA11 mapping & delta-neutral hedge sizing |
| `constants.py` | Shared constants (`ASSET_SYMBOL`, `PERIODS`, etc.) |
| `mt5_connector.py` | MetaTrader 5 data connector |

## Practical usage — Intraday $IND trading

### Best days to run

| Day | All-expiry GEX reliability | Friday-only GEX | Best use |
|---|---|---|---|
| **Monday** | Most reliable | Plan weekly hedges | Set the week's key levels |
| **Tuesday** | Very reliable | Confirm Monday's levels | Validate / adjust positions |
| **Wednesday** | Good | Weekly gamma building | Mid-week check |
| **Thursday** | Degrading | High gamma, unstable | Watch for pin risk |
| **Friday** | Noisy | Expiration gamma spike | Intraday only |

**Mon/Tue** give the most reliable GEX levels — the full gamma profile is intact after Friday's expiry clears out. By Thursday/Friday, short-dated gamma dominates and walls become unstable; lean on the Friday-specific GEX section instead.

### Recommended intraday timeframe: 15-minute bars

- Dealer hedging rebalances are visible at this granularity.
- Clean wall tests: call wall = resistance, put wall = support.
- Drop to **5-min** if spot is within ±0.5% of the gamma flip (transition zone).

### Session workflow

1. **Pre-market (09:00 BRT):** Run the script → note `$IND` call wall, put wall, gamma flip.
2. **10:00–11:30:** First 6 fifteen-minute bars — price discovery vs GEX levels.
3. **Wall touch on 15-min close** → mean-reversion entry (positive gamma regime: spot below flip).
4. **Wall break on 15-min close** → trend continuation (negative gamma regime: spot above flip).
5. **14:00–16:00:** Strongest dealer hedging flow period; 15-min signals at GEX levels are most reliable.

### Gamma regime quick reference

**Spot Price Relative to Gamma Flip for Trading:**

The gamma flip is the threshold where dealer hedging transitions from stabilizing to destabilizing. The recommended strategy is:

- **Buy below gamma flip:** When spot < gamma flip, market makers are net short gamma, and hedging is pro-cyclical (amplifies moves). This is a regime where buying (long positions) is favored, as price action tends to be more volatile and can trend upward after sharp moves.
- **Sell above gamma flip:** When spot > gamma flip, market makers are net long gamma, and hedging is counter-cyclical (dampens moves). This is a regime where selling (short positions) is favored, as price action tends to revert and volatility is dampened.

**Key Insight:** The gamma flip (or zero gamma level) is the dividing line for regime-based trading. Traders buy below and sell above this level to align with the prevailing volatility and dealer hedging behavior.

| Regime         | Condition                | Dealer behavior         | Strategy                                                      |
|---------------|--------------------------|-------------------------|---------------------------------------------------------------|
| Positive gamma| Spot above gamma flip    | Dealers dampen moves    | Sell above gamma flip (mean-reversion, short rallies)          |
| Negative gamma| Spot below gamma flip    | Dealers amplify moves   | Buy below gamma flip (trend or reversal after sharp moves)     |
| Transition zone| Spot within ±0.5% of flip| Unstable                | Reduce size, use 5-min confirmation                            |

**Key levels:**
- **Gamma flip:** Buy below gamma flip, sell above gamma flip.
- **Call wall:** Sell/short at call wall (resistance).
- **Put wall:** Buy/long at put wall (support).
