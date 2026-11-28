# -*- coding: utf-8 -*-
"""
RTD Options Chain Loader
------------------------
Reads the two-sided options-chain export produced by the broker/RTD
spreadsheet (calls on the left, puts on the right, one row per strike) and
returns it in the long ``ticker, oi`` form the rest of the project expects.

This is the project's only source of **true open interest**. COTAHIST, which
``b3_options_loader`` uses, carries no OI field at all -- its size figure is
QUATOT, the quantity traded in the session. The two give materially different
gamma profiles, so which one is in play must always be stated.

Export quirks this handles
--------------------------
* ``;`` delimited, latin-1 encoded.
* Duplicate header names: ``Ativo;Volume;C. Abertos;Bid;Ask;Strike;Bid;Ask;C.
  Abertos;Volume;Ativo``. Columns left of ``Strike`` are the call side, those
  right of it the put side.
* Display-formatted numbers with ``k``/``M`` suffixes (``5.23k``, ``1.79M``,
  ``6M``), so large values arrive rounded. Each parsed figure carries the
  half-step implied by its significant digits, and ``oi_low_precision`` marks
  the ones where that rounding exceeds 1% of the value -- a ``6M`` OI could be
  anything from 5.5M to 6.5M, which matters when one strike dominates the
  gamma total.
* Zero bid/ask when captured outside trading hours. Quotes are not used here;
  implied vol still comes from B3 closing prices.
"""
import os
import re
import unicodedata

import numpy as np
import pandas as pd

CALL_LETTERS = set("ABCDEFGHIJKL")
PUT_LETTERS = set("MNOPQRSTUVWX")

# Header cell -> canonical field name
_FIELD_ALIASES = {
    "ativo": "ticker",
    "codigo": "ticker",
    "volume": "volume",
    "cabertos": "oi",
    "contratosabertos": "oi",
    "posicaoaberta": "oi",
    "oi": "oi",
    "bid": "bid",
    "compra": "bid",
    "ask": "ask",
    "venda": "ask",
    "strike": "strike",
    "exercicio": "strike",
}

_NUM_RE = re.compile(r"^(-?)(\d+(?:\.\d+)?)\s*([kKmM]?)$")
_SUFFIX_MULT = {"": 1.0, "k": 1e3, "m": 1e6}


def _norm(cell: str) -> str:
    """Strip accents, punctuation and case from a header cell."""
    s = unicodedata.normalize("NFKD", str(cell or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def parse_display_number(text):
    """Parse a display-formatted figure such as ``5.23k`` or ``6M``.

    Returns ``(value, half_step)``, where *half_step* is the largest amount the
    printed value could be off by given its significant digits -- 0.5e6 for
    ``6M``, 5e3 for ``1.79M``, 0.5 for ``250``. ``(nan, nan)`` if unparseable.
    """
    s = str(text or "").strip().replace(",", "")
    if not s:
        return 0.0, 0.0
    m = _NUM_RE.match(s)
    if not m:
        return float("nan"), float("nan")
    neg, mantissa, suffix = m.groups()
    mult = _SUFFIX_MULT[suffix.lower()]
    value = float(mantissa) * mult
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    half_step = 0.5 * (10.0 ** -decimals) * mult
    return (-value if neg else value), half_step


def _classify(ticker: str):
    """CALL / PUT from the B3 series letter (5th character), else None."""
    t = str(ticker or "").strip().upper()
    if len(t) < 5:
        return None
    letter = t[4]
    if letter in CALL_LETTERS:
        return "CALL"
    if letter in PUT_LETTERS:
        return "PUT"
    return None


def _map_header(header, delimiter):
    """Locate the strike column and map each side's columns to canonical names.

    Returns ``(strike_idx, call_cols, put_cols)`` where the two dicts are
    ``{field: column index}``.
    """
    norm = [_norm(c) for c in header]
    try:
        strike_idx = norm.index("strike")
    except ValueError:
        strike_idx = next((i for i, c in enumerate(norm)
                           if _FIELD_ALIASES.get(c) == "strike"), -1)
    if strike_idx < 0:
        raise ValueError(
            "no 'Strike' column in header: %s" % (delimiter.join(map(str, header)),))

    call_cols, put_cols = {}, {}
    for i, c in enumerate(norm):
        field = _FIELD_ALIASES.get(c)
        if field is None or field == "strike":
            continue
        side = call_cols if i < strike_idx else put_cols
        side.setdefault(field, i)   # first occurrence on each side wins
    return strike_idx, call_cols, put_cols


def looks_like_rtd_chain(filepath: str) -> bool:
    """True if *filepath* is a two-sided RTD chain rather than a long ticker,oi CSV."""
    try:
        with open(filepath, encoding="latin-1") as fh:
            header = fh.readline()
    except OSError:
        return False
    if not header:
        return False
    norm = [_norm(c) for c in re.split(r"[;,\t]", header)]
    has_strike = "strike" in norm
    # The giveaway: an OI or Ativo column on BOTH sides of Strike.
    if not has_strike:
        return False
    si = norm.index("strike")
    left = {_FIELD_ALIASES.get(c) for c in norm[:si]}
    right = {_FIELD_ALIASES.get(c) for c in norm[si + 1:]}
    return bool({"oi", "ticker"} & left) and bool({"oi", "ticker"} & right)


def parse_rtd_chain(filepath: str, verbose: bool = True) -> pd.DataFrame:
    """Read a two-sided RTD chain export into long form.

    Returns one row per option leg with columns:
        ticker, type (CALL/PUT), strike, oi, oi_half_step,
        oi_low_precision, volume, bid, ask, oi_source

    Bid/ask are passed through for callers that want to invert implied vol
    from a live book rather than from B3's previous close.
    Empty DataFrame if the file is missing or unreadable.
    """
    cols = ["ticker", "type", "strike", "oi", "oi_half_step",
            "oi_low_precision", "volume", "bid", "ask", "oi_source"]
    if not os.path.exists(filepath):
        print("   [X] RTD chain not found: %s" % filepath)
        return pd.DataFrame(columns=cols)

    with open(filepath, encoding="latin-1") as fh:
        text = fh.read()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        print("   [X] RTD chain is empty: %s" % filepath)
        return pd.DataFrame(columns=cols)

    delimiter = max(";,\t", key=lambda d: lines[0].count(d))
    header = lines[0].split(delimiter)
    strike_idx, call_cols, put_cols = _map_header(header, delimiter)

    def cell(parts, idx):
        return parts[idx] if idx is not None and idx < len(parts) else ""

    records, skipped = [], 0
    for ln in lines[1:]:
        parts = ln.split(delimiter)
        try:
            strike = float(str(cell(parts, strike_idx)).strip().replace(",", "."))
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not np.isfinite(strike) or strike <= 0:
            skipped += 1
            continue

        for side, side_cols in (("CALL", call_cols), ("PUT", put_cols)):
            ticker = str(cell(parts, side_cols.get("ticker"))).strip()
            if not ticker:
                continue
            oi, half = parse_display_number(cell(parts, side_cols.get("oi")))
            vol, _ = parse_display_number(cell(parts, side_cols.get("volume")))
            bid, _ = parse_display_number(cell(parts, side_cols.get("bid")))
            ask, _ = parse_display_number(cell(parts, side_cols.get("ask")))
            # Trust the series letter over the column's side when they disagree.
            records.append({
                "ticker": ticker,
                "type": _classify(ticker) or side,
                "strike": strike,
                "oi": oi,
                "oi_half_step": half,
                "oi_low_precision": bool(np.isfinite(half) and oi > 0
                                         and half / oi > 0.01),
                "volume": vol,
                "bid": bid,
                "ask": ask,
                "oi_source": "rtd_chain_csv",
            })

    df = pd.DataFrame(records, columns=cols)
    if df.empty:
        print("   [X] RTD chain parsed to zero legs: %s" % filepath)
        return df

    mismatched = sum(1 for r in records
                     if _classify(r["ticker"]) not in (None, r["type"]))
    if verbose:
        calls = df[df["type"] == "CALL"]
        puts = df[df["type"] == "PUT"]
        print("   [OK] RTD chain: %d legs over %d strikes (%dC / %dP) from %s"
              % (len(df), df["strike"].nunique(), len(calls), len(puts),
                 os.path.basename(filepath)))
        print("        OI source: TRUE open interest (C. Abertos), total "
              "%s calls / %s puts" % (format(calls["oi"].sum(), ",.0f"),
                                      format(puts["oi"].sum(), ",.0f")))
        if skipped:
            print("        %d row(s) skipped (no usable strike)" % skipped)
        if mismatched:
            print("        %d leg(s) re-sided from the ticker's series letter"
                  % mismatched)
        if (df["bid"].fillna(0) == 0).all() and (df["ask"].fillna(0) == 0).all():
            print("        all bid/ask are zero -- snapshot taken with the "
                  "market closed; IV still comes from B3 closes")
        low = df[df["oi_low_precision"]]
        if not low.empty:
            print("        [!] %d leg(s) rounded in the export to >1%% of value:"
                  % len(low))
            for _, r in low.sort_values("oi", ascending=False).head(6).iterrows():
                print("            %-14s %-4s K=%7.2f  OI %s +/- %s"
                      % (r["ticker"], r["type"], r["strike"],
                         format(r["oi"], ",.0f"), format(r["oi_half_step"], ",.0f")))
    return df


def rtd_chain_as_external_oi(filepath: str, verbose: bool = True) -> pd.DataFrame:
    """Parse an RTD chain into the shape ``load_external_oi`` returns.

    Adds ``mid``, the midpoint where both sides are quoted and NaN otherwise,
    so an intraday export can price its own legs.
    """
    df = parse_rtd_chain(filepath, verbose=verbose)
    if df.empty:
        return pd.DataFrame(columns=["ticker", "oi", "strike", "type", "oi_source"])
    out = df[["ticker", "oi", "strike", "type", "volume", "bid", "ask",
              "oi_source"]].copy()
    out = out[out["oi"].notna()]
    # Mid price, only where BOTH sides are quoted. A one-sided or empty book
    # gives no usable mid, and a captured-after-hours export has neither.
    both = (out["bid"] > 0) & (out["ask"] > 0) & out["bid"].notna() & out["ask"].notna()
    out["mid"] = np.where(both, (out["bid"] + out["ask"]) / 2.0, np.nan)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.environ.get("APPDATA", ""), "MetaQuotes", "Terminal", "Common",
        "Files", "bova11_options_chain.csv")
    chain = parse_rtd_chain(path)
    if not chain.empty:
        print()
        print(chain.head(12).to_string(index=False))
