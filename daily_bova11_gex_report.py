
import math
import logging
import os
import sys
from datetime import datetime

try:
    import MetaTrader5 as mt5
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError as exc:
    missing = getattr(exc, "name", None) or str(exc)
    raise SystemExit(
        "Missing required dependency: {missing}. "
        "Install packages: MetaTrader5, numpy, pandas, matplotlib."
        .format(missing=missing)
    ) from exc

import b3_options_loader
import get_b3_data
import rtd_chain_loader
import walls_export
import gex_drift
from constants import (GEX_OI_SOURCE, GEX_RTD_CHAIN_PATH,
                       GEX_WRITE_WALLS, GEX_WALLS_OUT, GEX_WRITE_SNAPSHOT)
from gex_utils import compute_weekly_walls, find_gamma_flip
from gex_zones import select_significant_zones as _select_significant_zones
from mt5_connector import MT5Connector

# Anchor every output to the script's own folder. MetaTrader runs Python with
# its working directory set to the terminal's install folder under Program
# Files, which is read-only, so a relative path dies there with EACCES while
# behaving perfectly from a shell.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- LOGGING SETUP ---
log_dir = os.path.join(SCRIPT_DIR, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"gex_report_{datetime.now().strftime('%Y%m%d')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def _resolve_bova11_spot(mt5_conn: MT5Connector) -> float:
    info = mt5.symbol_info("BOVA11")
    if info is not None:
        bid = float(getattr(info, "bid", 0.0) or 0.0)
        ask = float(getattr(info, "ask", 0.0) or 0.0)
        last = float(getattr(info, "last", 0.0) or 0.0)
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
        if last > 0:
            return last

    daily = mt5_conn.get_data("BOVA11", mt5.TIMEFRAME_D1, 1, 0)
    if daily is not None and not daily.empty:
        return float(daily.iloc[-1]["close"])
    return float("nan")


def _multiday_only_open_interest(underlying="BOVA11", oi_csv_path=None, multiday_days=5, spot=None, tickers=None):
    multiday = get_b3_data.fetch_multiday_volume(underlying, num_days=multiday_days)
    if multiday.empty:
        return pd.DataFrame(columns=["ticker", "oi", "oi_source"])

    result = multiday[["ticker", "accumulated_volume"]].copy()
    result = result.rename(columns={"accumulated_volume": "oi"})
    result["oi_source"] = f"multiday_volume_{multiday_days}d"
    return result


def _build_top_strikes(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    work = df.copy()
    work["is_put"] = work["Tipo"].str.upper().str.contains("PUT")
    # Contracts traded per side (COTAHIST QUATOT), not open interest.
    work["call_qty"] = np.where(~work["is_put"], work["Tit."], 0.0)
    work["put_qty"] = np.where(work["is_put"], work["Tit."], 0.0)

    top = work.groupby("Strike", as_index=False).agg(
        GEX_customer=("GEX_customer", "sum"),
        call_qty=("call_qty", "sum"),
        put_qty=("put_qty", "sum"),
    )
    top["abs_gex"] = top["GEX_customer"].abs()
    top["bias"] = np.where(top["GEX_customer"] >= 0, "CALL", "PUT")
    top = top.sort_values(["abs_gex", "Strike"], ascending=[False, True]).head(top_n)
    return top[["Strike", "GEX_customer", "bias", "call_qty", "put_qty"]]


def _resolve_oi_override(oi_source: str, chain_path: str):
    """Build the OI override frame for *oi_source*, or None for COTAHIST.

    Returns ``(override_or_None, requested_mode)``. A requested RTD source
    that cannot be read falls back to COTAHIST rather than failing the run,
    because a volume-weighted profile is still useful and the printed header
    will say which one was used.
    """
    if str(oi_source).upper() != "RTD_CSV":
        return None, "B3_HISTORY"
    logger.info(f"OI source requested: RTD_CSV -- {chain_path}")
    # load_external_oi sniffs the layout, so this accepts either the two-sided
    # Profit Pro export or the long CSV the Excel RTD loop writes.
    override = get_b3_data.load_external_oi(chain_path)
    if override.empty:
        logger.warning("RTD chain unusable -- falling back to COTAHIST traded quantity")
        return None, "B3_HISTORY"
    return override, "RTD_CSV"


def _compute_report(spot: float, oi_source: str = None, chain_path: str = None) -> dict:
    oi_source = oi_source or GEX_OI_SOURCE
    chain_path = chain_path or GEX_RTD_CHAIN_PATH
    override, oi_mode = _resolve_oi_override(oi_source, chain_path)
    df = b3_options_loader.load_b3_options_data("BOVA11", spot, oi_override=override)
    # The loader falls back on its own if the override matched nothing.
    if override is not None and "Tit_b3_qty" not in df.columns:
        oi_mode = "B3_HISTORY"
    weight_label = ("open interest (RTD chain)" if oi_mode == "RTD_CSV"
                    else "contracts TRADED (COTAHIST QUATOT)")
    size_noun = "open interest" if oi_mode == "RTD_CSV" else "traded quantity"

    # Which prices the implied vols were inverted from. A live two-sided book
    # in the external chain is today's; a COTAHIST close is the prior session's.
    _src = (df["Price_src"].value_counts().to_dict()
            if "Price_src" in df.columns else {})
    _live, _stale = int(_src.get("rtd_mid", 0)), int(_src.get("b3_close", 0))
    if _live and _stale:
        iv_label = (f"{_live} leg(s) from the chain's live mid, "
                    f"{_stale} from B3's previous close")
    elif _live:
        iv_label = f"all {_live} leg(s) from the chain's live mid"
    else:
        iv_label = f"all {_stale} leg(s) from B3's previous close (D-1)"

    if df.empty:
        logger.error(f"No BOVA11 options data returned for mode {oi_mode}")
        raise RuntimeError(f"No BOVA11 options data returned for mode {oi_mode}")

    # --- DATA QUALITY CHECKS ---
    warnings = []
    # 1. Check for missing strikes (large gaps)
    strikes = sorted(df['Strike'].unique())
    if len(strikes) > 1:
        gaps = [b - a for a, b in zip(strikes[:-1], strikes[1:])]
        max_gap = max(gaps)
        if max_gap > 2 * np.median(gaps):
            warnings.append(f"WARNING: Large gap detected in strikes (max gap: {max_gap:.2f})")

    # 2. Check for stale data (no options with today's expiration or recent business day)
    today = pd.Timestamp.now().normalize()
    if not any(pd.to_datetime(df['Expiration']).dt.normalize() >= today):
        warnings.append("WARNING: No options with expiration >= today (data may be stale)")

    # 3. Check for suspicious OI/volume (all zeros or extreme outliers)
    if (df['Tit.'] == 0).all():
        warnings.append(f"WARNING: All {size_noun} (Tit.) values are zero!")
    if (df['VolFin'] == 0).all():
        warnings.append("WARNING: All volume (VolFin) values are zero!")
    if df['Tit.'].max() > 10 * (df['Tit.'].median() if df['Tit.'].median() > 0 else 1):
        warnings.append(f"WARNING: Extreme {size_noun} outlier detected "
                        "(max much greater than median)")
    if df['VolFin'].max() > 10 * (df['VolFin'].median() if df['VolFin'].median() > 0 else 1):
        warnings.append("WARNING: Extreme volume outlier detected (max much greater than median)")

    # 4. Check for low number of strikes or contracts
    if len(strikes) < 5:
        warnings.append(f"WARNING: Very few strikes found ({len(strikes)})")
    if len(df) < 10:
        warnings.append(f"WARNING: Very few option contracts found ({len(df)})")

    sign = np.where(df["Tipo"].str.upper().str.contains("PUT"), -1.0, 1.0)
    df["GEX_customer"] = df["Gamma"] * (spot ** 2) * df["Tit."] * sign

    weekly = compute_weekly_walls(df, spot)
    combined_parts = [wk["gex_by_strike"] for wk in weekly if not wk["gex_by_strike"].empty]
    if combined_parts:
        combined = pd.concat(combined_parts, ignore_index=True)
        combined = combined.groupby("Strike", as_index=False)["GEX_customer"].sum().sort_values("Strike")
    else:
        combined = df.groupby("Strike", as_index=False)["GEX_customer"].sum().sort_values("Strike")

    above = combined[combined["Strike"] >= spot]
    below = combined[combined["Strike"] <= spot]
    call_wall = float(above.loc[above["GEX_customer"].idxmax(), "Strike"]) if not above.empty else float("nan")
    put_wall = float(below.loc[below["GEX_customer"].abs().idxmax(), "Strike"]) if not below.empty else float("nan")
    gamma_flip = float(find_gamma_flip(df, spot))

    resist_zones, support_zones = _select_significant_zones(combined, spot, top_n=3, zone_pct=0.04)
    top_strikes = _build_top_strikes(df, top_n=10)

    calls = df[df["Tipo"].str.upper().str.contains("CALL")]
    puts = df[df["Tipo"].str.upper().str.contains("PUT")]
    # NB: Tit. is COTAHIST QUATOT (contracts traded), so these totals and the
    # ratio below are volume-based -- they are not open-interest figures.
    total_call_qty = float(calls["Tit."].sum())
    total_put_qty = float(puts["Tit."].sum())
    pcr = total_put_qty / total_call_qty if total_call_qty > 0 else float("nan")

    peak_idx = combined["GEX_customer"].abs().idxmax()
    peak_strike = float(combined.loc[peak_idx, "Strike"])
    peak_gex = float(combined.loc[peak_idx, "GEX_customer"])

    # Peak-size strikes, which the MT5 indicator draws as their own lines.
    oi_call_strike, oi_put_strike = walls_export.peak_size_strikes(df, spot)
    # Nearest significant strikes: what the CVD classifier can actually reach.
    zone_call, zone_put = walls_export.nearest_zone_strikes(
        resist_zones, support_zones, spot)
    nearest_expiry = weekly[0]["friday_str"] if weekly else None

    return {
        "oi_mode": oi_mode,
        "weight_label": weight_label,
        "iv_label": iv_label,
        "oi_call_strike": oi_call_strike,
        "oi_put_strike": oi_put_strike,
        "zone_call": zone_call,
        "zone_put": zone_put,
        "nearest_expiry": nearest_expiry,
        "legs": df,
        "chain_path": chain_path if oi_mode == "RTD_CSV" else None,
        "spot": float(spot),
        "chain_rows": int(len(df)),
        "call_wall": call_wall,
        "put_wall": put_wall,
        "gamma_flip": gamma_flip,
        "total_gex": float(combined["GEX_customer"].sum()),
        "peak_strike": peak_strike,
        "peak_gex": peak_gex,
        "total_call_qty": total_call_qty,
        "total_put_qty": total_put_qty,
        "pcr": pcr,
        "weekly": weekly,
        "resist_zones": resist_zones,
        "support_zones": support_zones,
        "top_strikes": top_strikes,
        "warnings": warnings,
    }


def _fmt_num(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:,.2f}"


def _fmt_pct(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.4f}"


def _print_report(report: dict) -> None:
    logger.info(f"{'=' * 90}")
    logger.info(f"BOVA11 DAILY GEX REPORT -- {report['oi_mode']}")
    logger.info(f"GEX weighted by {report.get('weight_label', 'contracts TRADED (COTAHIST QUATOT)')}")
    if report.get("iv_label"):
        logger.info(f"Implied vol from {report['iv_label']}")
    logger.info(f"{'=' * 90}")
    logger.info(f"Spot           : {_fmt_num(report['spot'])}")
    logger.info(f"Chain Rows     : {report['chain_rows']}")
    logger.info(f"Call Wall      : {_fmt_num(report['call_wall'])}")
    logger.info(f"Put Wall       : {_fmt_num(report['put_wall'])}")
    logger.info(f"Gamma Flip     : {_fmt_num(report['gamma_flip'])}")
    logger.info(f"Nearest zones  : call {_fmt_num(report.get('zone_call'))}"
                f"  put {_fmt_num(report.get('zone_put'))}")
    logger.info(f"Total GEX      : {_fmt_num(report['total_gex'])}")
    logger.info(f"Peak Strike    : {_fmt_num(report['peak_strike'])}")
    logger.info(f"Peak GEX       : {_fmt_num(report['peak_gex'])}")
    _is_oi = report.get("oi_mode") == "RTD_CSV"
    _call_lbl = "Call OI" if _is_oi else "Call Qty Traded"
    _put_lbl = "Put OI" if _is_oi else "Put Qty Traded"
    _pcr_lbl = "PCR (OI)" if _is_oi else "PCR (volume)"
    logger.info(f"{_call_lbl:<15}: {_fmt_num(report['total_call_qty'])}")
    logger.info(f"{_put_lbl:<15}: {_fmt_num(report['total_put_qty'])}")
    logger.info(f"{_pcr_lbl:<15}: {_fmt_pct(report['pcr'])}")
    # Print any data quality warnings
    if 'warnings' in report and report['warnings']:
        logger.warning("DATA QUALITY WARNINGS:")
        for w in report['warnings']:
            logger.warning(f"- {w}")

    # --- GEX BY STRIKE PLOT ---
    try:
        strikes = report['top_strikes']['Strike'].values if not report['top_strikes'].empty else []
        gex = report['top_strikes']['GEX_customer'].values if not report['top_strikes'].empty else []
        if len(strikes) > 0 and len(gex) > 0:
            plt.figure(figsize=(10, 6))
            plt.bar(strikes, gex, color=np.where(np.array(gex) > 0, 'royalblue', 'tomato'))
            plt.axhline(0, color='black', linewidth=0.8)
            if np.isfinite(report.get('gamma_flip', float('nan'))):
                plt.axvline(report['gamma_flip'], color='purple', linestyle='--', label='Gamma Flip')
            if np.isfinite(report.get('call_wall', float('nan'))):
                plt.axvline(report['call_wall'], color='green', linestyle=':', label='Call Wall')
            if np.isfinite(report.get('put_wall', float('nan'))):
                plt.axvline(report['put_wall'], color='red', linestyle=':', label='Put Wall')
            plt.title(f"BOVA11 GEX by Strike ({report['oi_mode']})")
            plt.xlabel('Strike')
            plt.ylabel('Customer GEX')
            plt.legend()
            plt.tight_layout()
            plot_path = os.path.join(
                SCRIPT_DIR, f"bova11_gex_by_strike_{report['oi_mode'].lower()}.png")
            plt.savefig(plot_path)
            plt.close()
            logger.info(f"GEX by strike plot saved as {plot_path}")
    except Exception as e:
        logger.error(f"[Plotting Error] {e}")

    print("\nTOP CUSTOMER GEX STRIKES (qty = "
          + ("open interest)" if report.get("oi_mode") == "RTD_CSV"
             else "contracts traded, not OI)"))
    print(report["top_strikes"].to_string(index=False, formatters={
        "Strike": lambda v: f"{float(v):.2f}",
        "GEX_customer": lambda v: f"{float(v):,.2f}",
        "call_qty": lambda v: f"{float(v):,.0f}",
        "put_qty": lambda v: f"{float(v):,.0f}",
    }))

    print("\nWEEKLY WALLS")
    for wk in report["weekly"]:
        print(
            f"- {wk['label']} {wk['friday_str']} | DTE {wk['dte']} | "
            f"CW {_fmt_num(wk['call_wall'])} | PW {_fmt_num(wk['put_wall'])} | "
            f"Flip {_fmt_num(wk['gamma_flip'])} | Total GEX {_fmt_num(wk['total_gex'])}"
        )

    print("\nRESISTANCE ZONES")
    if report["resist_zones"] is not None and not report["resist_zones"].empty:
        print(report["resist_zones"][["Strike", "GEX_customer"]].to_string(index=False, formatters={
            "Strike": lambda v: f"{float(v):.2f}",
            "GEX_customer": lambda v: f"{float(v):,.2f}",
        }))
    else:
        print("NONE")

    print("\nSUPPORT ZONES")
    if report["support_zones"] is not None and not report["support_zones"].empty:
        print(report["support_zones"][["Strike", "GEX_customer"]].to_string(index=False, formatters={
            "Strike": lambda v: f"{float(v):.2f}",
            "GEX_customer": lambda v: f"{float(v):,.2f}",
        }))
    else:
        print("NONE")


def _record_drift(report: dict, opts: dict) -> None:
    """Store this session's legs, then report the move since the last one.

    Never fatal, for the same reason as the walls hand-off: the analysis has
    already printed.
    """
    if opts.get("no_snapshot") or not GEX_WRITE_SNAPSHOT:
        return
    legs = report.get("legs")
    if legs is None or legs.empty:
        return
    try:
        path = gex_drift.write_snapshot(
            legs, report["spot"], report["oi_mode"],
            weight_label=report.get("weight_label"),
            chain_path=report.get("chain_path"))
        logger.info(f"Snapshot stored -> {path}")
        hist = gex_drift.update_history()
        for line in gex_drift.format_latest(hist):
            logger.info(line)
    except Exception as exc:                      # noqa: BLE001 - never fatal
        logger.warning(f"Drift not recorded: {exc}")


def _publish_walls(report: dict, opts: dict) -> None:
    """Write the levels where GexWallCVD.mq5 reads them.

    Never fatal: the report has already printed by this point, and a failed
    hand-off to the chart should not look like a failed analysis.
    """
    if opts.get("no_walls") or not (opts.get("walls_out") or GEX_WRITE_WALLS):
        return
    path = opts.get("walls_out") or GEX_WALLS_OUT
    try:
        written = walls_export.write_walls_file(
            path,
            call_wall=report["call_wall"],
            put_wall=report["put_wall"],
            flip=report["gamma_flip"],
            oi_call=report.get("oi_call_strike"),
            oi_put=report.get("oi_put_strike"),
            zone_call=report.get("zone_call"),
            zone_put=report.get("zone_put"),
            spot=report["spot"],
            expiry=report.get("nearest_expiry"),
            weight=report.get("weight_label"),
        )
    except ValueError as exc:
        logger.warning(f"Walls file not written: {exc}")
        return
    except OSError as exc:
        logger.warning(f"Walls file not written to {path}: {exc}")
        return
    logger.info(f"Walls published for GexWallCVD.mq5 -> {written}")
    logger.info("   (set the indicator's InpWallsFile to "
                f"'{os.path.basename(written)}', InpUseCommon = true)")


def _parse_args(argv) -> dict:
    """``--oi-source b3|rtd`` and ``--chain <path>`` override constants.py."""
    opts = {"oi_source": None, "chain_path": None,
            "walls_out": None, "no_walls": False, "no_snapshot": False}
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--oi-source", "--oi_source") and i + 1 < len(argv):
            val = argv[i + 1].strip().upper()
            opts["oi_source"] = {"RTD": "RTD_CSV", "RTD_CSV": "RTD_CSV",
                                 "B3": "B3_HISTORY",
                                 "B3_HISTORY": "B3_HISTORY"}.get(val, val)
            i += 2
            continue
        if arg == "--chain" and i + 1 < len(argv):
            opts["chain_path"] = argv[i + 1]
            i += 2
            continue
        if arg in ("--walls-out", "--walls_out") and i + 1 < len(argv):
            opts["walls_out"] = argv[i + 1]
            i += 2
            continue
        if arg == "--no-walls":
            opts["no_walls"] = True
            i += 1
            continue
        if arg == "--no-snapshot":
            opts["no_snapshot"] = True
            i += 1
            continue
        if arg in ("-h", "--help"):
            print("usage: daily_bova11_gex_report.py "
                  "[--oi-source b3|rtd] [--chain <csv>] "
                  "[--walls-out <csv> | --no-walls] [--no-snapshot]")
            raise SystemExit(0)
        logger.warning(f"ignoring unknown argument: {arg}")
        i += 1
    return opts


def main(argv=None) -> None:
    opts = _parse_args(list(argv if argv is not None else sys.argv[1:]))
    mt5_conn = MT5Connector()
    try:
        spot = _resolve_bova11_spot(mt5_conn)
        if not np.isfinite(spot) or spot <= 0:
            logger.error("Could not resolve BOVA11 spot price")
            raise RuntimeError("Could not resolve BOVA11 spot price")

        report = _compute_report(spot, opts["oi_source"], opts["chain_path"])
        _print_report(report)
        _publish_walls(report, opts)
        _record_drift(report, opts)
    except Exception as e:
        logger.exception(f"[FATAL ERROR] {e}")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()