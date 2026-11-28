# -*- coding: utf-8 -*-
"""Checks for the walls file handed to MQL5/Indicators/GexWallCVD.mq5.

Run:  .venv/Scripts/python.exe test_walls_export.py

Everything here encodes a rule from the indicator's own LoadWalls / EvalBar, so
a failure means the chart would silently stop classifying rather than complain.
Exits non-zero on any failure.
"""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import walls_export as we

fails = []


def check(name, got, want):
    ok = (got == want) or (isinstance(want, float) and isinstance(got, float)
                           and np.isfinite(got) and np.isfinite(want)
                           and np.isclose(got, want))
    print(("  ok   " if ok else "  FAIL ") + f"{name}: got {got!r}, want {want!r}")
    if not ok:
        fails.append(name)


tmp = tempfile.mkdtemp()

print("1. payload matches the indicator's parsing contract")
body = we.build_walls_payload(call_wall=180.0, put_wall=172.0, flip=159.19,
                              oi_call=180.0, oi_put=160.0, spot=173.81,
                              expiry="2026-12-04", weight="open interest (RTD chain)",
                              date="2026-11-28")
lines = body.strip().splitlines()
check("every line is key;value", all(len(l.split(";")) == 2 for l in lines), True)
check("date is YYYY.MM.DD", bool(re.match(r"^date;\d{4}\.\d{2}\.\d{2}$", lines[0])), True)
check("no thousands separators", "," in body, False)
check("ascii only", body.isascii(), True)
check("trailing newline", body.endswith("\n"), True)
kv = dict(l.split(";") for l in lines)
check("call_wall value", kv["call_wall"], "180.00")
check("flip value", kv["flip"], "159.19")

print("\n2. round-trips through a LoadWalls-equivalent reader")
p = we.write_walls_file(os.path.join(tmp, "gex_walls.csv"),
                        call_wall=180.0, put_wall=172.0, flip=159.19,
                        oi_call=180.0, oi_put=160.0, date="2026-11-28")
got = we.parse_walls_file(p)
check("loaded", got["loaded"], True)
check("call_wall", got["call_wall"], 180.0)
check("put_wall", got["put_wall"], 172.0)
check("flip", got["flip"], 159.19)
check("oi_put", got["oi_put"], 160.0)

print("\n3. refuses what LoadWalls would reject")
for bad in ({"call_wall": 0.0, "put_wall": 172.0},
            {"call_wall": 180.0, "put_wall": 0.0},
            {"call_wall": float("nan"), "put_wall": 172.0},
            {"call_wall": None, "put_wall": 172.0}):
    try:
        we.build_walls_payload(flip=1.0, **bad)
        check(f"rejects {bad}", "accepted", "ValueError")
    except ValueError:
        check(f"rejects call={bad['call_wall']!r} put={bad['put_wall']!r}", True, True)

print("\n4. a non-finite flip degrades to 0 rather than writing 'nan'")
body = we.build_walls_payload(call_wall=180.0, put_wall=172.0, flip=float("nan"))
check("flip;0", "flip;0" in body, True)
check("no nan in payload", "nan" in body.lower(), False)

print("\n5. missing file reads as not-loaded")
check("missing -> loaded False",
      we.parse_walls_file(os.path.join(tmp, "nope.csv"))["loaded"], False)

print("\n6. peak_size_strikes picks strikes, on the right side of spot")
df = pd.DataFrame({
    "Tipo": ["CALL", "CALL", "CALL", "PUT", "PUT", "PUT"],
    "Strike": [174.0, 180.0, 185.0, 172.0, 160.0, 150.0],
    "Tit.": [4e6, 6e6, 1e5, 3.75e5, 8e5, 1e3],
})
oi_call, oi_put = we.peak_size_strikes(df, 173.81)
check("oi_call = heaviest call above spot", oi_call, 180.0)
check("oi_put = heaviest put below spot", oi_put, 160.0)
# a call BELOW spot must not win the call line
df2 = pd.DataFrame({"Tipo": ["CALL", "CALL", "PUT"], "Strike": [150.0, 180.0, 172.0],
                    "Tit.": [9e9, 1.0, 1.0]})
check("call below spot ignored", we.peak_size_strikes(df2, 173.81)[0], 180.0)
check("empty frame -> nan",
      bool(np.isnan(we.peak_size_strikes(pd.DataFrame(), 173.81)[0])), True)
# all-zero size on one side yields nan rather than an arbitrary strike
df3 = pd.DataFrame({"Tipo": ["CALL", "PUT"], "Strike": [180.0, 172.0], "Tit.": [0.0, 5.0]})
check("zero-size calls -> nan", bool(np.isnan(we.peak_size_strikes(df3, 173.81)[0])), True)

print("\n7. the write is atomic and leaves no temp files behind")
d = os.path.join(tmp, "atomic")
os.makedirs(d, exist_ok=True)
we.write_walls_file(os.path.join(d, "gex_walls.csv"), call_wall=1.0, put_wall=2.0, flip=0)
check("only the target file exists", sorted(os.listdir(d)), ["gex_walls.csv"])
try:
    we.write_walls_file(os.path.join(d, "gex_walls.csv"), call_wall=0.0, put_wall=2.0, flip=0)
except ValueError:
    pass
check("failed write leaves no .tmp", sorted(os.listdir(d)), ["gex_walls.csv"])

print("\n8. default lands in Common/Files, where FILE_COMMON reads")
dp = we.default_walls_path()
check("basename", os.path.basename(dp), "gex_walls.csv")
check("under Common/Files", os.path.join("Terminal", "Common", "Files") in dp, True)
check("not the gap file", os.path.basename(dp) == "walls.csv", False)

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
