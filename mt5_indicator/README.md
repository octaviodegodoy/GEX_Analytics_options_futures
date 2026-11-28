# MT5 indicators

Source snapshots of the chart side of this project, kept here so they are
versioned and backed up with the Python that feeds them.

| file | reads | writes |
|---|---|---|
| `GexWallCVD.mq5` | `gex_walls.csv` (from `daily_bova11_gex_report.py`) | `gex_cvd_states.csv`, scored by `cvd_state_analysis.py` |
| `GEX_Walls.mq5` | — | — |

## These are copies, not the live files

MetaTrader only compiles and runs what is in `MQL5\Indicators\`. Nothing keeps
the two in step, so they drift apart unless the copy is refreshed deliberately.

To deploy a change made here, or to set up a fresh terminal:

1. Copy the `.mq5` into `<terminal data folder>\MQL5\Indicators\`
2. Compile it — F7 in MetaEditor, or
   `"C:\Program Files\<your MT5>\MetaEditor64.exe" /compile:<path to the .mq5>`
3. Attach it to a chart; inputs are set per instance, not by the source default

Going the other way, after editing the live file in MetaEditor, copy it back
here and commit, or the change exists only inside the terminal folder.

`.ex5` binaries are not tracked: they are build output, they cannot be
decompiled back to source, and they are rebuilt by step 2.

## GexWallCVD inputs worth knowing

- `InpWallsFile` — defaults to `gex_walls.csv`. Not the indicator's original
  `walls.csv`, because something outside this project keeps gap data in that
  name. `InpUseCommon` true means `Terminal\Common\Files`.
- `InpLogStates` — appends one row per classified closed bar to `InpLogFile`.
  Leave it on; the states are unproven and the log is the only way to test them.
- `InpAlerts` — alerts on ABSORB only, on the closed bar.

The wall-defense states need live aggressor-flagged ticks. Generated ticks in
the Strategy Tester carry no flags, so the classifier falls back to the tick
rule there and the states are not comparable to live ones.
