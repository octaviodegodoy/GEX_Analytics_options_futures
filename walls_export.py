# -*- coding: utf-8 -*-
"""
Walls file export for the MT5 side
----------------------------------
Writes the GEX levels in the ``key;value`` form that
``MQL5/Indicators/GexWallCVD.mq5`` parses, so the indicator can draw the walls
and run its CVD wall-defense classification against them.

Contract with the indicator (``LoadWalls`` / ``EvalBar``), all of it load-bearing:

* ``FileOpen(..., FILE_CSV, ';')`` -- semicolon separated, one ``key;value`` per
  line, ASCII, and decimals written with ``.`` since ``StringToDouble`` expects it.
* Recognised keys are ``date``, ``call_wall``, ``put_wall``, ``flip``,
  ``oi_call``, ``oi_put``. Anything else is read and ignored, so extra keys are
  safe and worth adding for provenance.
* **Levels are in the underlying's own currency** (BOVA11 R$). The indicator
  scales them to WIN itself with the live WIN/BOVA11 ratio, so do not convert.
* ``oi_call`` / ``oi_put`` are **strikes**, not contract counts: the peak-size
  call strike above spot and put strike below it. The indicator draws them as
  price lines, so a contract count there would put a line off the chart.
* ``zone_call`` / ``zone_put`` are the NEAREST significant strikes either side
  of spot, as opposed to the heaviest. Under OI weighting the walls land on
  far round strikes, several percent away, which no intraday proximity band
  can reach; these give the CVD classifier levels price actually trades into.
* ``call_wall`` and ``put_wall`` must both be > 0 or ``LoadWalls`` returns false
  and every bar classifies as ST_NONE.
* ``date`` is parsed with ``StringToTime``, so it must be ``YYYY.MM.DD``, and
  the indicator ignores every bar before it (``time[i] < g_wallsDate``). Writing
  a future date silently disables the classification.

The default filename is ``gex_walls.csv`` rather than the indicator's own
default of ``walls.csv``, because something outside this project already keeps
gap data in ``walls.csv``. Point ``InpWallsFile`` at ``gex_walls.csv`` once and
it will stay pointed.
"""
import os
import tempfile
from datetime import datetime

import numpy as np

DEFAULT_WALLS_FILENAME = "gex_walls.csv"

# Keys GexWallCVD.mq5 actually looks at, in the order we write them.
_INDICATOR_KEYS = ("date", "call_wall", "put_wall", "flip", "oi_call", "oi_put",
                   "zone_call", "zone_put")


def default_walls_path() -> str:
    """``Terminal/Common/Files/gex_walls.csv`` -- where the indicator reads with FILE_COMMON."""
    return os.path.join(os.environ.get("APPDATA", ""), "MetaQuotes", "Terminal",
                        "Common", "Files", DEFAULT_WALLS_FILENAME)


def _fmt(value) -> str:
    """Plain decimal, no thousands separator, as StringToDouble needs."""
    if value is None:
        return "0"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(f):
        return "0"
    return f"{f:.2f}"


def peak_size_strikes(df, spot):
    """``(oi_call, oi_put)``: the heaviest call strike above spot and put strike below it.

    Weighted by whatever ``Tit.`` currently holds -- real open interest under
    ``--oi-source rtd``, contracts traded otherwise. Either is NaN when that
    side has no strikes on its side of spot.
    """
    if df is None or df.empty:
        return float("nan"), float("nan")
    tipo = df["Tipo"].astype(str).str.upper()
    calls = df[~tipo.str.contains("PUT") & (df["Strike"] > spot)]
    puts = df[tipo.str.contains("PUT") & (df["Strike"] < spot)]
    oi_call = oi_put = float("nan")
    if not calls.empty:
        g = calls.groupby("Strike")["Tit."].sum()
        if g.max() > 0:
            oi_call = float(g.idxmax())
    if not puts.empty:
        g = puts.groupby("Strike")["Tit."].sum()
        if g.max() > 0:
            oi_put = float(g.idxmax())
    return oi_call, oi_put


def nearest_zone_strikes(resist_zones, support_zones, spot):
    """``(zone_call, zone_put)``: the closest significant strike each side of spot.

    Takes the frames the report already builds. Nearest, not heaviest -- the
    heaviest is what ``call_wall``/``put_wall`` already carry, and under OI
    weighting that is usually too far away to trade against.
    """
    def nearest(frame, above):
        if frame is None or getattr(frame, "empty", True):
            return float("nan")
        s = frame["Strike"].astype(float)
        side = s[s > spot] if above else s[s < spot]
        if side.empty:
            return float("nan")
        return float(side.iloc[(side - spot).abs().argsort().iloc[0]])
    return nearest(resist_zones, True), nearest(support_zones, False)


def build_walls_payload(call_wall, put_wall, flip, oi_call=None, oi_put=None,
                        date=None, spot=None, expiry=None, weight=None,
                        zone_call=None, zone_put=None) -> str:
    """Render the file body. Raises ValueError if the indicator would reject it."""
    for name, value in (("call_wall", call_wall), ("put_wall", put_wall)):
        if value is None or not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(
                f"{name}={value!r} would make LoadWalls return false and leave "
                "every bar as ST_NONE")

    when = date or datetime.now()
    if isinstance(when, str):
        date_str = when.replace("-", ".")
    else:
        date_str = when.strftime("%Y.%m.%d")

    rows = [
        ("date", date_str),
        ("call_wall", _fmt(call_wall)),
        ("put_wall", _fmt(put_wall)),
        ("flip", _fmt(flip)),
        ("oi_call", _fmt(oi_call)),
        ("oi_put", _fmt(oi_put)),
        ("zone_call", _fmt(zone_call)),
        ("zone_put", _fmt(zone_put)),
    ]
    # Provenance: ignored by LoadWalls, but it makes the file self-describing
    # when someone opens it wondering which weighting produced these levels.
    if spot is not None:
        rows.append(("spot", _fmt(spot)))
    if expiry:
        rows.append(("expiry", str(expiry)))
    if weight:
        rows.append(("weight", str(weight)))
    rows.append(("written", datetime.now().strftime("%Y.%m.%d %H:%M:%S")))
    return "\n".join(f"{k};{v}" for k, v in rows) + "\n"


def write_walls_file(path=None, **kwargs) -> str:
    """Write the walls file atomically and return the path.

    Atomic because the indicator may read it on any tick; a half-written file
    would load as zeros and silently switch the classification off.
    """
    path = path or default_walls_path()
    payload = build_walls_payload(**kwargs)
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder or None, prefix=".walls_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="ascii", newline="\n") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def parse_walls_file(path) -> dict:
    """Read a walls file the way ``LoadWalls`` does, for verification.

    Returns the parsed keys plus ``loaded``, mirroring the indicator's
    ``call > 0 && put > 0`` acceptance test.
    """
    out = {}
    if not os.path.exists(path):
        return {"loaded": False, "error": "missing"}
    with open(path, encoding="latin-1") as fh:
        text = fh.read()
    for token_line in text.splitlines():
        if not token_line.strip():
            continue
        parts = token_line.split(";")
        if len(parts) < 2:
            continue
        key, val = parts[0].strip(), parts[1].strip()
        if key in ("date", "expiry", "weight", "written"):
            out[key] = val
        else:
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
    out["loaded"] = bool(out.get("call_wall", 0) > 0 and out.get("put_wall", 0) > 0)
    return out


if __name__ == "__main__":
    print(f"default path: {default_walls_path()}")
    print()
    print(build_walls_payload(call_wall=180.0, put_wall=172.0, flip=159.19,
                              oi_call=180.0, oi_put=172.0, spot=173.81,
                              expiry="2026-12-04", weight="open interest (RTD chain)"),
          end="")
