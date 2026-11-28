# -*- coding: utf-8 -*-
"""Edge cases for the RTD chain reader

Run:  .venv/Scripts/python.exe test_rtd_chain_loader.py
Needs a real RTD export at GEX_RTD_CHAIN_PATH; exits non-zero on any failure.

Covers: number parsing: number parsing, format sniffing, long-format
regression, and the missing-file fallback in the report."""
import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rtd_chain_loader import (parse_display_number, looks_like_rtd_chain,
                              parse_rtd_chain, rtd_chain_as_external_oi)
import get_b3_data
import daily_bova11_gex_report as rep

fails = []
def check(name, got, want):
    ok = (got == want) or (isinstance(want, float) and isinstance(got, float)
                           and np.isclose(got, want))
    print(("  ok   " if ok else "  FAIL ") + f"{name}: got {got!r}, want {want!r}")
    if not ok:
        fails.append(name)

print("1. parse_display_number")
for text, val, half in [("5.23k", 5230.0, 5.0), ("1.79M", 1790000.0, 5000.0),
                        ("6M", 6000000.0, 500000.0), ("250", 250.0, 0.5),
                        ("17.50", 17.5, 0.005), ("166k", 166000.0, 500.0),
                        ("", 0.0, 0.0), ("0.00", 0.0, 0.005)]:
    v, h = parse_display_number(text)
    check(f"value({text!r})", v, val)
    check(f"half({text!r})", h, half)
v, h = parse_display_number("n/a")
check("value('n/a') is nan", bool(np.isnan(v)), True)

print("\n2. format sniffing")
RTD = os.path.join(os.environ["APPDATA"], "MetaQuotes", "Terminal", "Common",
                   "Files", "bova11_options_chain.csv")
check("real RTD export detected", looks_like_rtd_chain(RTD), True)

tmp = tempfile.mkdtemp()
long_csv = os.path.join(tmp, "long_oi.csv")
with open(long_csv, "w", encoding="latin-1") as fh:
    fh.write("ticker,oi,strike,type\nBOVAL174W1,4123456,174.00,CALL\n"
             "BOVAX172W1,318222,172.00,PUT\n")
check("long format NOT detected as RTD", looks_like_rtd_chain(long_csv), False)
check("missing file NOT detected as RTD",
      looks_like_rtd_chain(os.path.join(tmp, "nope.csv")), False)

print("\n3. load_external_oi routes both layouts")
rtd_out = get_b3_data.load_external_oi(RTD)
check("RTD -> rows", len(rtd_out), 136)
check("RTD -> oi_source", rtd_out["oi_source"].iloc[0], "rtd_chain_csv")
long_out = get_b3_data.load_external_oi(long_csv)
check("long -> rows", len(long_out), 2)
check("long -> exact oi preserved", float(long_out["oi"].iloc[0]), 4123456.0)

print("\n4. fetch_open_interest priority-1 still honoured")
foi = get_b3_data.fetch_open_interest("BOVA11", oi_csv_path=RTD)
check("fetch_open_interest -> rows", len(foi), 136)
check("fetch_open_interest -> columns", list(foi.columns), ["ticker", "oi", "oi_source"])

print("\n5. report falls back when the chain is missing")
override, mode = rep._resolve_oi_override("RTD_CSV", os.path.join(tmp, "nope.csv"))
check("missing chain -> no override", override, None)
check("missing chain -> B3_HISTORY", mode, "B3_HISTORY")
override, mode = rep._resolve_oi_override("B3_HISTORY", RTD)
check("b3 requested -> no override", override, None)
override, mode = rep._resolve_oi_override("RTD_CSV", RTD)
check("rtd requested -> override present", override is not None and len(override), 136)
check("rtd requested -> RTD_CSV", mode, "RTD_CSV")

print("\n6. CLI parsing")
check("--oi-source rtd", rep._parse_args(["--oi-source", "rtd"])["oi_source"], "RTD_CSV")
check("--oi-source b3", rep._parse_args(["--oi-source", "b3"])["oi_source"], "B3_HISTORY")
check("--chain path", rep._parse_args(["--chain", "x.csv"])["chain_path"], "x.csv")
check("no args", rep._parse_args([])["oi_source"], None)

print("\n7. zero-OI legs survive parsing without poisoning totals")
chain = parse_rtd_chain(RTD, verbose=False)
check("no NaN OI", int(chain["oi"].isna().sum()), 0)
check("zero-OI legs present", bool((chain["oi"] == 0).any()), True)
check("low-precision flagged on 180C",
      bool(chain.loc[chain.ticker == "BOVAL180W1", "oi_low_precision"].iloc[0]), True)
check("low-precision NOT flagged on 145C (exact 250)",
      bool(chain.loc[chain.ticker == "BOVAL145W1", "oi_low_precision"].iloc[0]), False)

print("\n8. live quotes -> mid, and only when both sides are there")
two_sided = os.path.join(tmp, "chain_live.csv")
with open(two_sided, "w", encoding="latin-1") as fh:
    fh.write("Ativo;Volume;C. Abertos;Bid;Ask;Strike;Bid;Ask;C. Abertos;Volume;Ativo\n")
    # 174: both sides quoted on the call, both on the put
    fh.write("BOVAL174W1;3.84M;4M;2.94;3.06;174.00;2.32;2.42;318k;679.43k;BOVAX174W1\n")
    # 176: call quoted one-sided (no ask), put not quoted at all
    fh.write("BOVAL176W1;592.22k;463k;1.80;0.00;176.00;0.00;0.00;25k;627.52k;BOVAX176W1\n")
live = rtd_chain_as_external_oi(two_sided, verbose=False)
mids = dict(zip(live.ticker, live["mid"]))
check("two-sided call -> mid", mids["BOVAL174W1"], 3.0)
check("two-sided put -> mid", mids["BOVAX174W1"], 2.37)
check("one-sided call -> no mid", bool(np.isnan(mids["BOVAL176W1"])), True)
check("unquoted put -> no mid", bool(np.isnan(mids["BOVAX176W1"])), True)

print("\n9. _build_price_map only offers legs with a usable mid")
import b3_options_loader as b3l
pm = b3l._build_price_map(live)
check("price map size", len(pm), 2)
check("price map keyed upper-case", pm.get("BOVAL174W1"), 3.0)
check("after-hours chain -> empty price map",
      len(b3l._build_price_map(rtd_chain_as_external_oi(RTD, verbose=False))), 0)
check("no override -> empty price map", len(b3l._build_price_map(None)), 0)

print("\n10. recovery of COTAHIST-absent legs is guarded")
import pandas as pd
base = pd.DataFrame({
    "Ticker": ["BOVAL174W1"], "Tipo": ["CALL"], "Strike": [174.0],
    "Ultimo": [3.0], "Price_src": ["rtd_mid"], "IV": [0.30], "Delta": [0.5],
    "Gamma": [0.1], "Tit.": [4e6], "VolFin": [0.0], "DTE": [4],
    "Expiration": [pd.Timestamp("2026-12-04")],
})
# BOVAX174W1 is in the chain above and absent from `base` -> recoverable
got = b3l._synthesize_unmatched_legs(base, live, 173.81, {"BOVAX174W1"})
check("quoted missing leg recovered", len(got), 1)
if len(got):
    check("recovered leg priced from the book", float(got["Ultimo"].iloc[0]), 2.37)
    check("recovered leg marked rtd_mid", got["Price_src"].iloc[0], "rtd_mid")
    check("recovered leg carries its OI", float(got["Tit."].iloc[0]), 318000.0)
    check("recovered leg has no B3 quantity", float(got["Tit_b3_qty"].iloc[0]), 0.0)
# unquoted leg cannot be priced -> stays out
check("unquoted missing leg NOT recovered",
      len(b3l._synthesize_unmatched_legs(base, live, 173.81, {"BOVAX176W1"})), 0)
# ambiguous expiry -> refuse to guess
two_exp = pd.concat([base, base.assign(Ticker="BOVAL180X1",
                                       Expiration=pd.Timestamp("2026-12-11"))],
                    ignore_index=True)
check("two expiries -> no recovery",
      len(b3l._synthesize_unmatched_legs(two_exp, live, 173.81, {"BOVAX174W1"})), 0)
check("nothing missing -> no recovery",
      len(b3l._synthesize_unmatched_legs(base, live, 173.81, set())), 0)

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
