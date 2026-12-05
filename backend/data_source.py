"""Single source of data for the backtester: Yahoo Finance OHLCV, universes, external
score CSVs, engineered features and (when credentials are set) Dhan data. The tester
(alpha_engine.py) imports everything it needs from here.

Public API - other modules should get data only through these:
  get_data(universe, start, end, ...)  -> {tickers, ohlcv, fields, mask, universe_meta, status}
  fetch_benchmark(universe, dates)     -> index level series
  field_catalog()                      -> {native, engineered, docs} of the fields currently served
  configure_dhan(id, token)            -> enable Dhan fields without environment variables
                                          (normally: DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN in backend/.env)
  python data_source.py [UNIVERSE]     -> warm every cache from the command line"""

import ast
import glob
import importlib.util
import json
import os
import re
import time
import warnings
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
try:
    import yfinance as yf
except ImportError:
    # Allows offline/synthetic regression tests to run in minimal environments.
    # Live data requests fail fast with an actionable dependency message.
    yf = None

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

CONFIG = {
    "history_years": 10,   # rolling window kept continuous by history_window()/refresh_history()
    "cache_dir": str(Path(__file__).resolve().parent / "data_cache"),
    "universe_dir": str(Path(__file__).resolve().parent / "universes"),
    "external_scores_dir": str(Path(__file__).resolve().parent / "external_scores"),
    "default_universe": "NIFTY50",
}


BENCHMARK_TICKERS = {
    "NIFTY50": "^NSEI",
    "NIFTY100": "^CNX100",
    "TOP250": "^NSEI",   # no direct broad index proxy fetched by default — documented limitation, see Section Z
    "TOP500": "^NSEI",
}

os.makedirs(CONFIG["cache_dir"], exist_ok=True)
os.makedirs(CONFIG["universe_dir"], exist_ok=True)
os.makedirs(CONFIG["external_scores_dir"], exist_ok=True)

_DATA_VERSION = 0
def bump_data_version():
    """Call after any data refresh so the expression cache invalidates."""
    global _DATA_VERSION
    _DATA_VERSION += 1
    return _DATA_VERSION


def data_version():
    """Current value of the data-version counter (a plain `from` import would freeze it)."""
    return _DATA_VERSION


YF_REFRESH_SECONDS = 3600   # a cached Yahoo series is not re-checked more often than this


def history_window(today=None) -> tuple:
    """(start, end) of the rolling history the backtester is served: the last
    CONFIG["history_years"] years up to today. Computed per call, so a long-running server
    never works from the date it started on."""
    end = pd.Timestamp(today or datetime.today()).normalize()
    start = end - pd.DateOffset(years=CONFIG["history_years"])
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


# --- Exported from notebook cell 5 ---


def to_yf_ticker(ticker: str) -> str:
    t = ticker.strip().upper()
    if not t.endswith(".NS") and not t.endswith(".BO") and not t.startswith("^"):
        t = t + ".NS"
    return t


def _cache_path(ticker: str) -> str:
    safe = ticker.replace("/", "_").replace("^", "IDX_")
    return os.path.join(CONFIG["cache_dir"], f"{safe}.parquet")


def _download_yf(yf_ticker: str, start, end) -> pd.DataFrame:
    """Adjusted daily OHLCV for [start, end] (inclusive), or an empty frame."""
    exclusive_end = (pd.Timestamp(end).normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(yf_ticker, start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                      end=exclusive_end, progress=False, auto_adjust=True, timeout=10)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns={"Open": "open", "High": "high", "Low": "low",
                               "Close": "close", "Volume": "volume"})
    raw = raw[["open", "high", "low", "close", "volume"]]
    raw.index.name = "date"
    return raw


def _top_up(yf_ticker: str, cached: pd.DataFrame, end):
    """Append the days after the cache's last row. Prices are split/dividend adjusted, so a
    corporate action since the last download rewrites old history; the overlap with the cached
    tail is compared and None is returned (caller re-downloads everything) if it moved."""
    new = _download_yf(yf_ticker, cached.index.max() - pd.Timedelta(days=7), end)
    if new.empty:
        return cached
    overlap = new.index.intersection(cached.index)
    if len(overlap) and not np.allclose(new.loc[overlap, "close"], cached.loc[overlap, "close"], rtol=1e-3):
        return None
    return pd.concat([cached[cached.index < new.index.min()], new])


def fetch_ohlcv_single(ticker: str, start: str, end: str, force_refresh: bool = False) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("Live OHLCV fetching requires yfinance. Install dependencies from requirements.txt.")
    if not (importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet")):
        raise RuntimeError("OHLCV parquet caching requires pyarrow or fastparquet. Install dependencies from requirements.txt.")
    yf_ticker = to_yf_ticker(ticker)
    path = _cache_path(yf_ticker)

    if os.path.exists(path) and not force_refresh:
        cached = pd.read_parquet(path)
        cached.index = pd.to_datetime(cached.index)
        if not cached.empty and cached.index.min() <= pd.offsets.BDay().rollforward(pd.Timestamp(start).normalize()):
            if (cached.index.max() >= pd.offsets.BDay().rollback(pd.Timestamp(end).normalize())
                    or time.time() - os.path.getmtime(path) < YF_REFRESH_SECONDS):
                return cached.loc[start:end]
            topped = _top_up(yf_ticker, cached, end)
            if topped is not None:
                if len(topped) != len(cached):
                    topped.to_parquet(path)
                    bump_data_version()
                else:
                    os.utime(path)          # nothing newer exists yet: don't ask again for a while
                return topped.loc[start:end]

    raw = _download_yf(yf_ticker, start, end)
    if raw.empty:
        return raw
    raw.to_parquet(path)
    return raw.loc[start:end]


def get_ohlcv(tickers, start: str = None, end: str = None, force_refresh: bool = False, progress=None) -> dict:
    window_start, window_end = history_window()
    start, end = start or window_start, end or window_end

    per_ticker = {}
    tickers = list(tickers)
    for index, t in enumerate(tickers):
        if progress:
            progress(f"Loading market data ({index + 1}/{len(tickers)})")
        try:
            df = fetch_ohlcv_single(t, start, end, force_refresh=force_refresh)
            if not df.empty:
                per_ticker[t] = df
        except Exception as e:
            print(f"[get_ohlcv] failed for {t}: {e}")

    if not per_ticker:
        raise RuntimeError("No data fetched for any ticker in the requested universe.")

    fields = {}
    for col in ["open", "high", "low", "close", "volume"]:
        wide = pd.DataFrame({t: df[col] for t, df in per_ticker.items()}).sort_index()
        fields[col] = wide
    if force_refresh:
        bump_data_version()
    return fields


def fetch_benchmark(universe_name: str, dates: pd.DatetimeIndex) -> pd.Series:
    """Real index level (not a synthetic equal-weight proxy) via the mapped
    ^NSEI / ^CNX100 yfinance ticker, reindexed to the working date grid."""
    ticker = BENCHMARK_TICKERS.get(universe_name.upper())
    if ticker is None:
        return None
    df = fetch_ohlcv_single(ticker, str(dates.min().date()), str(dates.max().date()))
    if df.empty:
        return None
    return df["close"].reindex(dates)


# --- Exported from notebook cell 7 ---


_FALLBACK_NIFTY50 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC",
    "SBIN", "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK", "BAJFINANCE",
    "ASIANPAINT", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "NESTLEIND",
    "WIPRO", "ONGC", "NTPC", "POWERGRID", "M&M", "TATAMOTORS", "TATASTEEL",
    "ADANIENT", "ADANIPORTS", "COALINDIA", "BAJAJFINSV", "HCLTECH",
    "INDUSINDBK", "GRASIM", "JSWSTEEL", "TECHM", "DRREDDY", "CIPLA",
    "EICHERMOT", "BRITANNIA", "DIVISLAB", "HEROMOTOCO", "BPCL", "SBILIFE",
    "HDFCLIFE", "APOLLOHOSP", "TATACONSUM", "UPL", "SHREECEM", "BAJAJ-AUTO",
    "HINDALCO",
]


def _load_universe_csv(name: str, required: bool = False, fallback=None) -> list:
    """Loads a universe constituents CSV. If `required` is True, a missing
    file raises FileNotFoundError with an explicit message rather than
    silently substituting a smaller or different universe (Section 6 of the
    hardening pass) — this is the path used for NIFTY100 and the
    TOP250/TOP500 base pool. If `fallback` is given instead (NIFTY50 only),
    a missing file falls back to a bundled, explicitly-marked-as-not-current
    list, with a printed warning."""
    path = os.path.join(CONFIG["universe_dir"], f"{name.lower()}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        col = "ticker" if "ticker" in df.columns else df.columns[0]
        return sorted(df[col].dropna().astype(str).str.upper().unique().tolist())
    if required:
        raise FileNotFoundError(
            f"{name.upper()} requires a real constituents file at {path} (one 'ticker' column, "
            f"one ticker per row). This universe does NOT fall back to a smaller or different "
            f"universe when the file is missing — that would silently misrepresent what was "
            f"actually backtested. Add the file and retry."
        )
    if fallback is not None:
        print(f"[universe] {path} not found — using bundled fallback list for {name} "
              f"(NOT guaranteed current; drop a real {name.lower()}.csv into {CONFIG['universe_dir']}).")
        return fallback
    raise FileNotFoundError(f"Universe file not found: {path}")


def load_static_universe(name: str) -> list:
    name = name.upper()
    if name == "NIFTY50":
        return _load_universe_csv("nifty50", fallback=_FALLBACK_NIFTY50)
    if name == "NIFTY100":
        # No fallback: NIFTY100 must never silently become NIFTY50 or any
        # other list. A missing nifty100.csv is a hard error (Section 6.1).
        return _load_universe_csv("nifty100", required=True)
    raise ValueError(f"Unknown static universe: {name}")


def _base_pool_for_ranked_universe() -> list:
    # No fallback to NIFTY100: TOP250/TOP500 must never silently rank a
    # smaller pool and claim to be TOP250/TOP500 (Section 6.2). A missing
    # nifty500.csv is a hard error.
    return _load_universe_csv("nifty500", required=True)


def build_ranked_universe_mask(close: pd.DataFrame, market_cap: pd.DataFrame, top_n: int,
                                rebalance: str = "M") -> pd.DataFrame:
    dates = close.index
    rebal_dates = sorted(pd.Series(dates, index=dates).resample(rebalance).last().dropna().values)
    mask = pd.DataFrame(False, index=dates, columns=close.columns)

    membership = None
    next_rebal_idx = 0
    for d in dates:
        if next_rebal_idx < len(rebal_dates) and d >= rebal_dates[next_rebal_idx]:
            asof = rebal_dates[next_rebal_idx]
            if asof in market_cap.index:
                row = market_cap.loc[asof].dropna()
                membership = set(row.sort_values(ascending=False).head(top_n).index)
            next_rebal_idx += 1
        if membership:
            cols = [c for c in mask.columns if c in membership]
            mask.loc[d, cols] = True
    return mask


def build_static_universe_mask(close: pd.DataFrame, tickers: list) -> pd.DataFrame:
    cols = [c for c in close.columns if c in set(tickers)]
    mask = pd.DataFrame(False, index=close.index, columns=close.columns)
    mask[cols] = close[cols].notna()
    return mask


def get_universe_tickers(name: str) -> list:
    name = name.upper()
    if name in ("NIFTY50", "NIFTY100"):
        return load_static_universe(name)
    if name in ("TOP250", "TOP500"):
        return _base_pool_for_ranked_universe()
    raise ValueError(f"Unknown universe: {name}. Expected one of NIFTY50, NIFTY100, TOP250, TOP500.")


def get_universe(name: str, close: pd.DataFrame, market_cap: pd.DataFrame = None,
                  rebalance: str = "M") -> tuple:
    """Returns (mask, metadata).

    Metadata distinguishes three DIFFERENT concepts that are easy to
    conflate (Section 6.3 of the hardening pass):
      1. historical re-ranking   -- membership is recomputed at each
         rebalance rather than frozen to today's list (TOP250/TOP500 do
         this; NIFTY50/NIFTY100 do not)
      2. point-in-time constituents -- membership AND the data used to rank
         it (e.g. market cap) are both genuinely as-of-that-date. This
         notebook does NOT achieve this for TOP250/TOP500: market cap is
         historical close x CURRENT shares outstanding, not historical
         market cap, so point_in_time is False even though re-ranking
         happens.
      3. survivorship-free -- the candidate pool itself includes securities
         that have since been delisted. This notebook never achieves this:
         yfinance only exposes currently-listed tickers, so
         survivorship_bias_risk is True for every universe here.
    """
    name = name.upper()
    if name in ("NIFTY50", "NIFTY100"):
        mask = build_static_universe_mask(close, load_static_universe(name))
        meta = {
            "name": name, "construction_method": "fallback/static/current-list membership (not re-ranked)",
            "rebalance_frequency": "N/A (static list)",
            "point_in_time": False,
            "survivorship_bias_risk": True,
            "notes": "Static list applies uniformly across the whole date range. Whether loaded from "
                     "a provided CSV or the bundled fallback, it reflects a SINGLE snapshot of "
                     "membership (typically 'current'), not genuine historical point-in-time "
                     "membership -- historical index changes before/after that snapshot are not "
                     "represented. Supply a truly historical constituents-over-time file to fix this "
                     "(this notebook's simple one-CSV-per-universe format doesn't support that).",
        }
        return mask, meta
    if name in ("TOP250", "TOP500"):
        top_n = 250 if name == "TOP250" else 500
        if market_cap is None:
            raise ValueError(f"{name} requires a market_cap matrix — build one via "
                              f"build_market_cap_matrix() first.")
        mask = build_ranked_universe_mask(close, market_cap, top_n, rebalance)
        meta = {
            "name": name,
            "construction_method": f"top {top_n} by market cap (historical close x CURRENT shares "
                                    f"outstanding), re-ranked {rebalance}",
            "rebalance_frequency": rebalance,
            "point_in_time": False,  # historical re-ranking != point-in-time market cap (see docstring)
            "survivorship_bias_risk": True,
            "notes": "Historical re-ranking: YES -- membership is recomputed at each rebalance from "
                     "that date's own market cap, not frozen to today's top-N. Point-in-time: NO -- "
                     "the market cap used is historical CLOSE multiplied by CURRENTLY retrieved shares "
                     "outstanding (yfinance has no historical share-count history), so a stock's "
                     "ranking in 2019 can be distorted by a 2024 share count (buybacks, splits, "
                     "issuance). Survivorship-free: NO -- the candidate pool only contains tickers "
                     "yfinance still lists today, so anything delisted during the backtest window is "
                     "absent from the pool in every period, not just at the end.",
        }
        return mask, meta
    raise ValueError(f"Unknown universe: {name}")


def get_universe_mask(name: str, close: pd.DataFrame, market_cap: pd.DataFrame = None) -> pd.DataFrame:
    """Backward-compatible wrapper around get_universe() -- kept from v1's interface."""
    mask, _ = get_universe(name, close, market_cap)
    return mask


def fetch_shares_outstanding(tickers) -> dict:
    out = {}
    for t in tickers:
        try:
            info = yf.Ticker(to_yf_ticker(t)).fast_info
            shares = getattr(info, "shares", None) or info.get("shares", None)
            if shares:
                out[t] = shares
        except Exception as e:
            print(f"[shares_outstanding] failed for {t}: {e}")
    return out


def build_market_cap_matrix(close: pd.DataFrame, shares_outstanding: dict) -> pd.DataFrame:
    cols = [c for c in close.columns if c in shares_outstanding]
    return close[cols].mul(pd.Series(shares_outstanding)[cols], axis=1)


# --- Exported from notebook cell 9 ---


EXTERNAL_FIELD_METADATA = {}

def load_external_score(csv_path: str, field_name: str, dates: pd.DatetimeIndex,
                         tickers: list) -> tuple:
    """Returns (wide_dataframe, metadata_dict). Validates the CSV schema
    explicitly rather than trusting it silently. Column rules:
      - 'ticker' and 'value' are always required.
      - a date column is required: 'available_date' if present (preferred --
        the date the score becomes tradable/known), else 'date' (treated as
        already being the tradable/known date). If BOTH 'event_date' and
        'available_date' are present, 'available_date' is used for
        alignment -- 'event_date' is informational only and is never used to
        place the score in time."""
    raw = pd.read_csv(csv_path)

    if "ticker" not in raw.columns:
        raise ValueError(f"External score file {csv_path} is missing a required 'ticker' column.")
    if "value" not in raw.columns:
        raise ValueError(f"External score file {csv_path} is missing a required 'value' column.")

    if "available_date" in raw.columns:
        date_col = "available_date"
    elif "date" in raw.columns:
        date_col = "date"
    else:
        raise ValueError(f"External score file {csv_path} must have a 'date' or 'available_date' "
                          f"column (an 'event_date' column alone is not enough -- it doesn't say "
                          f"when the score was actually knowable).")

    if raw["ticker"].isna().any():
        raise ValueError(f"External score file {csv_path} contains empty/missing ticker values.")
    raw["ticker"] = raw["ticker"].astype(str).str.strip().str.upper()
    if (raw["ticker"] == "").any():
        raise ValueError(f"External score file {csv_path} contains empty ticker values.")

    try:
        raw[date_col] = pd.to_datetime(raw[date_col])
    except Exception as e:
        raise ValueError(f"External score file {csv_path}: could not parse '{date_col}' as dates: {e}")
    if raw[date_col].isna().any():
        raise ValueError(f"External score file {csv_path}: some '{date_col}' values failed to parse.")

    if not pd.api.types.is_numeric_dtype(raw["value"]):
        coerced = pd.to_numeric(raw["value"], errors="coerce")
        if coerced.isna().all():
            raise ValueError(f"External score file {csv_path}: 'value' column is not numeric.")
        n_bad = coerced.isna().sum() - raw["value"].isna().sum()
        if n_bad > 0:
            print(f"[external_scores] {csv_path}: {n_bad} 'value' entries were non-numeric and became NaN.")
        raw["value"] = coerced

    n_dupes = int(raw.duplicated(subset=["ticker", date_col]).sum())
    if n_dupes:
        print(f"[external_scores] {csv_path}: {n_dupes} duplicate ticker/{date_col} rows found -- "
              f"keeping the last occurrence (deterministic).")

    wide = raw.pivot_table(index=date_col, columns="ticker", values="value", aggfunc="last")
    wide = wide.reindex(index=dates, columns=tickers)

    meta = {
        "source_file": os.path.basename(csv_path),
        "availability_column": date_col,
        "used_event_date_for_alignment": False,  # always False by construction -- see docstring
        "date_range": (str(raw[date_col].min().date()), str(raw[date_col].max().date())) if len(raw) else None,
        "n_rows": int(len(raw)), "n_duplicate_rows": n_dupes,
    }
    return wide, meta


def register_external_scores(fields: dict, dates: pd.DatetimeIndex, tickers: list,
                              scores_dir: str = None) -> dict:
    scores_dir = scores_dir or CONFIG["external_scores_dir"]
    if not os.path.isdir(scores_dir):
        return fields
    for fname in os.listdir(scores_dir):
        if not fname.endswith(".csv"):
            continue
        field_name = os.path.splitext(fname)[0]
        try:
            wide, meta = load_external_score(os.path.join(scores_dir, fname), field_name, dates, tickers)
            fields[field_name] = wide
            EXTERNAL_FIELD_METADATA[field_name] = meta
            print(f"[external_scores] registered field '{field_name}' from {fname} "
                  f"(aligned on '{meta['availability_column']}')")
        except Exception as e:
            print(f"[external_scores] failed to load {fname}: {e}")
    if fields:
        bump_data_version()
    return fields


# --- Engineered features ---


def rsi(close, window):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(high, low, close, window):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).stack(), (high - prev_close).abs().stack(), (low - prev_close).abs().stack(),
    ], axis=1).max(axis=1).unstack()
    return tr.rolling(window).mean()


def macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - signal_line


def compute_features(ohlcv: dict) -> dict:
    close, high, low, volume = ohlcv["close"], ohlcv["high"], ohlcv["low"], ohlcv["volume"]
    f = {}
    for w in (5, 20, 60):
        f[f"momentum_{w}"] = close / close.shift(w) - 1
    for w in (5, 20, 60):
        f[f"volatility_{w}"] = close.pct_change().rolling(w).std()
    f["rsi_7"] = rsi(close, 7)
    f["rsi_14"] = rsi(close, 14)
    f["atr_14"] = atr(high, low, close, 14)
    for w in (20, 50, 200):
        f[f"sma_{w}"] = close.rolling(w).mean()
    for w in (9, 20, 50):
        f[f"ema_{w}"] = close.ewm(span=w, adjust=False).mean()
    f["macd"] = macd(close)
    for w in (20, 60):
        f[f"volume_ratio_{w}"] = volume / volume.rolling(w).mean()
    return f


# ===========================================================================
# Dhan (DhanHQ v2) data: intraday-derived, futures, options and scrip-master fields
#
# Enabled only when DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN are set (or configure_dhan()
# is called). Without credentials none of these fields exist or are advertised.
# Everything below that touches the network goes through DhanClient, so it can be
# faked in tests. NOT yet verified against the live API (no credentials were available
# when this was written): the derivative calls pass the underlying equity's security id
# with expiryCode 0/1 (_fetch_futures), rolling options use 30-day chunks, and daily/
# intraday candles are assumed to share the epoch format of the original Colab script.
# ===========================================================================

DHAN_BASE_URL = "https://api.dhan.co/v2"
DHAN_SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"
DHAN_INTRADAY_INTERVAL = "5"        # minutes; rv_5m / rskew_5m are named for it
DHAN_OPTION_INTERVAL = "60"
DHAN_CHUNK_DAYS = {"daily": 1000, "intraday": 90, "options": 30}   # per-request date span
DHAN_DATASETS = ("master", "intraday", "futures", "options")
DHAN_MAX_GAP_DAYS = 2      # up to this many missing trading days in a row are bridged with the last Dhan value
DHAN_FALLBACK_AFTER = 3    # this many or more missing days in a row: price/volume fields switch to Yahoo
DHAN_REFRESH_SECONDS = 3600  # a ticker already checked this recently (for this end date) is not re-requested
_DHAN_OVERRIDE = {}


def configure_dhan(client_id: str, access_token: str):
    """Set credentials in code (e.g. Colab userdata) instead of environment variables."""
    _DHAN_OVERRIDE.update(client_id=client_id, access_token=access_token)


def _dhan_credentials():
    return (_DHAN_OVERRIDE.get("client_id") or os.environ.get("DHAN_CLIENT_ID", ""),
            _DHAN_OVERRIDE.get("access_token") or os.environ.get("DHAN_ACCESS_TOKEN", ""))


def dhan_enabled() -> bool:
    return all(_dhan_credentials())


def dhan_datasets() -> tuple:
    """Subset of DHAN_DATASETS to load; DHAN_DATASETS=intraday,futures narrows it
    (options history is by far the slowest to download)."""
    wanted = [d.strip() for d in os.environ.get("DHAN_DATASETS", "").split(",") if d.strip()]
    return tuple(d for d in DHAN_DATASETS if not wanted or d in wanted)


class DhanClient:
    """Thin DhanHQ v2 client: auth headers, rate-limit pauses, one retry policy."""

    def __init__(self, client_id: str, access_token: str, transport=None):
        self.http = httpx.Client(
            base_url=DHAN_BASE_URL, timeout=30, transport=transport,
            headers={"Content-Type": "application/json", "access-token": access_token,
                     "client-id": client_id})

    def _post(self, path: str, payload: dict, pause: float = 0.35) -> dict:
        for attempt in range(3):
            resp = self.http.post(path, json=payload)
            if resp.status_code in (401, 403):
                raise PermissionError(f"Dhan rejected the credentials (HTTP {resp.status_code}) - "
                                      f"check DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN (access tokens expire).")
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            break
        time.sleep(pause)  # stay under Dhan's data-API rate limit
        return resp.json()

    def daily(self, security_id, segment, instrument, start, end, oi=False, expiry_code=0):
        raw = self._post("/charts/historical", {
            "securityId": str(security_id), "exchangeSegment": segment, "instrument": instrument,
            "expiryCode": expiry_code, "oi": oi, "fromDate": start, "toDate": end})  # toDate is exclusive
        return _dhan_frame(raw)

    def intraday(self, security_id, segment, instrument, start, end):
        raw = self._post("/charts/intraday", {
            "securityId": str(security_id), "exchangeSegment": segment, "instrument": instrument,
            "interval": DHAN_INTRADAY_INTERVAL, "oi": False, "fromDate": start, "toDate": end})
        return _dhan_frame(raw)

    def rolling_option(self, security_id, strike, option_type, start, end):
        raw = self._post("/charts/rollingoption", {
            "exchangeSegment": "NSE_FNO", "interval": DHAN_OPTION_INTERVAL,
            "securityId": str(security_id), "instrument": "OPTSTK", "expiryFlag": "MONTH",
            "expiryCode": "1", "strike": strike, "drvOptionType": option_type,
            "requiredData": ["close", "iv", "volume", "oi", "spot"],
            "fromDate": start, "toDate": end}, pause=0.5)
        side = "ce" if option_type == "CALL" else "pe"
        return _dhan_frame((raw.get("data") or {}).get(side))


def _dhan_frame(raw) -> pd.DataFrame:
    """Column-oriented Dhan payload -> DataFrame with an IST `timestamp` column."""
    if not isinstance(raw, dict) or "timestamp" not in raw:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    return df.sort_values("timestamp").reset_index(drop=True)


def _session_date(df: pd.DataFrame) -> pd.Series:
    return df["timestamp"].dt.tz_localize(None).dt.normalize()


def _chunks(start, end, days: int):
    """Contiguous [from, to) date windows covering start..end inclusive."""
    a, stop = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    while a < stop:
        b = min(a + pd.Timedelta(days=days), stop)
        yield a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")
        a = b


def _fetch_all(call, start, end, days):
    frames = [f for f in (call(a, b) for a, b in _chunks(start, end, days)) if not f.empty]
    return pd.concat(frames).drop_duplicates("timestamp") if frames else pd.DataFrame()


# --- Raw collapses: API bars -> one row per session date -------------------------------

def collapse_intraday(bars: pd.DataFrame) -> pd.DataFrame:
    """5-minute bars -> daily raw fields. Session is 09:15-15:30 IST; bar timestamps are
    bar starts, so the first 30 minutes are bars before 09:45 and the last 60 start at 14:30+."""
    if bars.empty:
        return pd.DataFrame()
    b = bars.sort_values("timestamp").copy()
    day = _session_date(b)
    minute = b["timestamp"].dt.hour * 60 + b["timestamp"].dt.minute
    first30, last60 = minute < 9 * 60 + 45, minute >= 14 * 60 + 30
    vol = b["volume"].astype(float)
    r = np.log(b["close"]).groupby(day).diff()           # within-day returns only
    total = vol.groupby(day).sum()
    rv = (r ** 2).groupby(day).sum(min_count=1)
    out = pd.DataFrame({
        "intraday_open": b["open"].groupby(day).first(),
        "intraday_close": b["close"].groupby(day).last(),
        "intraday_volume": total,
        "vwap": ((b["high"] + b["low"] + b["close"]) / 3 * vol).groupby(day).sum() / total.where(total > 0),
        "px_first30": b["close"].where(first30).groupby(day).last(),
        "px_last60": b["open"].where(last60).groupby(day).first(),
        "volume_first30": vol.where(first30, 0).groupby(day).sum(),
        "volume_last60": vol.where(last60, 0).groupby(day).sum(),
        "upvol": vol.where(b["close"] > b["open"], 0).groupby(day).sum(),
        "rv_5m": rv,
        "rskew_5m": np.sqrt(r.groupby(day).count()) * (r ** 3).groupby(day).sum(min_count=1) / rv.where(rv > 0) ** 1.5,
    })
    out.index.name = "date"
    return out


def _daily_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame.empty or column not in frame:
        return pd.Series(dtype=float)
    return frame.assign(date=_session_date(frame)).drop_duplicates("date", keep="last").set_index("date")[column]


def _fetch_intraday(client, info, start, end):
    bars = _fetch_all(lambda a, b: client.intraday(info["equity_id"], "NSE_EQ", "EQUITY", a, b),
                      start, end, DHAN_CHUNK_DAYS["intraday"])
    return collapse_intraday(bars)


def _fetch_futures(client, info, start, end):
    # shortcut: derivative candles are requested by the UNDERLYING's security id plus
    # expiryCode (0 = current month, 1 = next); confirm against the live API.
    def series(segment, instrument, expiry, oi):
        return _fetch_all(lambda a, b: client.daily(info["equity_id"], segment, instrument, a, b, oi, expiry),
                          start, end, DHAN_CHUNK_DAYS["daily"])
    spot, cur, nxt = (series("NSE_EQ", "EQUITY", 0, False),
                      series("NSE_FNO", "FUTSTK", 0, True),
                      series("NSE_FNO", "FUTSTK", 1, True))
    out = pd.DataFrame({
        "dhan_close": _daily_series(spot, "close"),
        "fut_close": _daily_series(cur, "close"), "fut_volume": _daily_series(cur, "volume"),
        "fut_oi": _daily_series(cur, "open_interest"),
        "fut_close_next": _daily_series(nxt, "close"), "fut_oi_next": _daily_series(nxt, "open_interest"),
    })
    out.index.name = "date"
    return out


OPTION_LEGS = {"atm_call": ("ATM", "CALL"), "atm_put": ("ATM", "PUT"),
               "otm_call": ("ATM+1", "CALL"), "otm_put": ("ATM-1", "PUT")}


def collapse_option_leg(bars: pd.DataFrame) -> pd.DataFrame:
    """Hourly rolling-option bars -> daily: last close/iv/oi/spot, summed volume."""
    if bars.empty:
        return pd.DataFrame()
    day = _session_date(bars)
    g = bars.groupby(day)
    return pd.DataFrame({"close": g["close"].last(), "iv": g["iv"].last(), "oi": g["oi"].last(),
                         "volume": g["volume"].sum(), "spot": g["spot"].last()})


def _fetch_options(client, info, start, end):
    out = {}
    for name, (strike, kind) in OPTION_LEGS.items():
        leg = collapse_option_leg(_fetch_all(
            lambda a, b: client.rolling_option(info["equity_id"], strike, kind, a, b),
            start, end, DHAN_CHUNK_DAYS["options"]))
        if leg.empty:
            continue
        for col in (["iv"] if name.startswith("otm") else ["close", "iv", "oi", "volume"]):
            out[f"{name}_{col}"] = leg[col]
        if name == "atm_call":
            out["opt_spot"] = leg["spot"]
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df


_DHAN_FETCHERS = {"intraday": _fetch_intraday, "futures": _fetch_futures, "options": _fetch_options}


# --- Incremental per-ticker cache -------------------------------------------------------

def _dhan_cache_paths(dataset: str, ticker: str):
    folder = os.path.join(CONFIG["cache_dir"], "dhan")
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, f"{dataset}_{re.sub(r'[^A-Za-z0-9_-]', '_', ticker)}")
    return base + ".parquet", base + ".json"


class _DhanSkipped(Exception):
    """Raised by the fetch guard once Dhan has rejected the token in this run (cache-only from then on)."""


def _dhan_cached(dataset, ticker, start, end, fetch) -> pd.DataFrame:
    """Daily rows for start..end from the per-ticker cache, downloading only what it lacks, so
    a rolling 10-year window costs one small request per day (the front day just falls out of
    the slice). If the download fails the cached rows are returned as they are and
    complete_dhan_fields decides how to treat the gap. The recorded coverage ends at the last
    day that actually has data, so days Dhan was missing are retried on the next run; a ticker
    with no data at all is recorded as covered and not re-requested."""
    parquet, meta_path = _dhan_cache_paths(dataset, ticker)
    have, from_, covered_from, recent = pd.DataFrame(), pd.Timestamp(start), start, False
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
        if pd.Timestamp(meta["start"]) <= pd.Timestamp(start):
            if os.path.exists(parquet):
                have = pd.read_parquet(parquet)
            from_ = max(pd.Timestamp(start), pd.Timestamp(meta["end"]))
            covered_from = meta["start"]
            # Last data day is behind `end` (weekend, today's bar not out): don't ask again every run.
            recent = (time.time() - meta.get("checked", 0) < DHAN_REFRESH_SECONDS
                      and pd.Timestamp(end) <= pd.Timestamp(meta.get("checked_end", "1900-01-01")))
    df = have
    if from_ < pd.Timestamp(end) and not recent:
        try:
            new = fetch(from_.strftime("%Y-%m-%d"), end)
        except _DhanSkipped:
            new = None
        except Exception as e:
            print(f"[dhan] {dataset} refresh failed for {ticker}; using cached rows: {e}")
            new = None
        if new is not None:
            df = pd.concat([have, new]) if not have.empty else new
            if not df.empty:
                df.index = pd.to_datetime(df.index)
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df.to_parquet(parquet)
            covered_end = min(df.index.max(), pd.Timestamp(end)).strftime("%Y-%m-%d") if not df.empty else end
            with open(meta_path, "w") as fh:
                json.dump({"start": covered_from, "end": covered_end,
                           "checked": time.time(), "checked_end": end}, fh)
            if not df.equals(have):
                bump_data_version()
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index)
    return df.loc[start:end]


# --- Scrip master -> instrument ids and static contract attributes -----------------------

_MASTER_COLS = {"EXCH_ID", "SEGMENT", "SECURITY_ID", "INSTRUMENT", "UNDERLYING_SECURITY_ID",
                "UNDERLYING_SYMBOL", "DISPLAY_NAME", "SYMBOL_NAME", "SERIES", "LOT_SIZE",
                "SM_EXPIRY_DATE", "TICK_SIZE", "SM_FREEZE_QTY", "MTF_LEVERAGE"}


def load_scrip_master() -> pd.DataFrame:
    """NSE equity + stock-futures rows of Dhan's scrip master. One small dated snapshot is
    kept per day, which slowly builds the point-in-time history Dhan does not publish."""
    folder = os.path.join(CONFIG["cache_dir"], "dhan")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"scrip_master_{datetime.today():%Y%m%d}.csv")
    if not os.path.exists(path):
        try:
            raw = pd.read_csv(DHAN_SCRIP_MASTER_URL, usecols=lambda c: c in _MASTER_COLS, low_memory=False)
            raw = raw[(raw["EXCH_ID"] == "NSE") & raw["INSTRUMENT"].isin(["EQUITY", "FUTSTK"])]
            raw.to_csv(path, index=False)
        except Exception as e:
            older = sorted(glob.glob(os.path.join(folder, "scrip_master_*.csv")))
            if not older:
                raise
            print(f"[dhan] scrip master download failed ({e}); using {os.path.basename(older[-1])}")
            path = older[-1]
    return pd.read_csv(path, low_memory=False)


def resolve_dhan_instruments(master: pd.DataFrame, tickers, today=None) -> dict:
    """ticker -> {equity_id, lot_size, freeze_qty, tick_size, mtf_leverage}. Tickers with no
    NSE EQ row are omitted. Lot size and freeze quantity come from the nearest stock future."""
    today = pd.Timestamp(today or datetime.today()).normalize()
    symbol = master["UNDERLYING_SYMBOL"].astype(str).str.upper().str.strip()
    eq = master[(master["INSTRUMENT"] == "EQUITY") & (master["SEGMENT"] == "E")
                & (master["SERIES"].astype(str).str.upper() == "EQ")]
    fut = master[master["INSTRUMENT"] == "FUTSTK"].assign(_exp=lambda d: pd.to_datetime(d["SM_EXPIRY_DATE"], errors="coerce"))
    fut = fut[fut["_exp"] >= today].sort_values("_exp")
    out = {}
    for t in tickers:
        rows = eq[symbol.loc[eq.index] == t.upper()]
        if rows.empty:
            continue
        row = rows.iloc[0]
        f = fut[symbol.loc[fut.index] == t.upper()]
        f = f.iloc[0] if not f.empty else None
        out[t] = {"equity_id": int(row["SECURITY_ID"]), "tick_size": row.get("TICK_SIZE"),
                  "mtf_leverage": row.get("MTF_LEVERAGE"),
                  "lot_size": None if f is None else f.get("LOT_SIZE"),
                  "freeze_qty": None if f is None else f.get("SM_FREEZE_QTY")}
    return out


# --- Raw field catalog (name -> meaning), grouped by the dataset that produces it --------

DHAN_RAW_FIELDS = {
    "master": {
        "lot_size": "F&O lot size of the nearest stock future (today's scrip-master snapshot applied to all dates).",
        "tick_size": "Tick size as published in Dhan's scrip master (today's snapshot; unit as published).",
        "freeze_qty": "Exchange freeze quantity per order (today's snapshot applied to all dates).",
        "mtf_leverage": "Dhan margin-trading leverage multiple (today's snapshot applied to all dates).",
    },
    "intraday": {
        "intraday_open": "First 5-minute bar's open (Dhan price scale; use only with other Dhan-sourced fields).",
        "intraday_close": "Last 5-minute bar's close (Dhan price scale).",
        "intraday_volume": "Sum of 5-minute bar volumes.",
        "vwap": "Volume-weighted average price from 5-minute bars, typical price (H+L+C)/3 per bar (Dhan price scale).",
        "px_first30": "Close of the last bar in the first 30 minutes (09:15-09:45 IST).",
        "px_last60": "Open of the first bar of the last 60 minutes (from 14:30 IST).",
        "volume_first30": "Volume traded in the first 30 minutes.",
        "volume_last60": "Volume traded from 14:30 IST to the close.",
        "upvol": "Volume on 5-minute bars that closed above their open.",
        "rv_5m": "Realized variance: sum of squared 5-minute log returns within the day.",
        "rskew_5m": "Realized skewness of 5-minute returns within the day.",
    },
    "futures": {
        "dhan_close": "Dhan's daily equity close (same price scale as the fut_* fields; may differ from adjusted `close`).",
        "fut_close": "Current-month stock-future close.",
        "fut_volume": "Current-month stock-future volume.",
        "fut_oi": "Current-month stock-future open interest.",
        "fut_close_next": "Next-month stock-future close.",
        "fut_oi_next": "Next-month stock-future open interest.",
    },
    "options": {
        "atm_call_close": "Daily last price of the at-the-money call (current monthly expiry).",
        "atm_put_close": "Daily last price of the at-the-money put.",
        "atm_call_iv": "ATM call implied volatility as published by Dhan.",
        "atm_put_iv": "ATM put implied volatility as published by Dhan.",
        "otm_call_iv": "Implied volatility of the call one strike above ATM.",
        "otm_put_iv": "Implied volatility of the put one strike below ATM.",
        "atm_call_oi": "ATM call open interest (daily last).",
        "atm_put_oi": "ATM put open interest (daily last).",
        "atm_call_volume": "ATM call volume (daily sum).",
        "atm_put_volume": "ATM put volume (daily sum).",
        "opt_spot": "Underlying spot as reported with the option data (same scale as the option fields).",
    },
}

# name -> (needs, formula over the field dict, meaning). Built only when every input exists.
DHAN_ENGINEERED = {
    "ret_intraday": (("intraday_open", "intraday_close"), lambda f: f["intraday_close"] / f["intraday_open"] - 1,
                     "Open-to-close return from Dhan bars."),
    "ret_overnight": (("intraday_open", "intraday_close"), lambda f: f["intraday_open"] / f["intraday_close"].shift(1) - 1,
                      "Prior close to today's open return (Dhan bars; unadjusted data shows false gaps on split days)."),
    "ret_first30": (("px_first30", "intraday_open"), lambda f: f["px_first30"] / f["intraday_open"] - 1,
                    "Return over the first 30 minutes."),
    "ret_last60": (("px_last60", "intraday_close"), lambda f: f["intraday_close"] / f["px_last60"] - 1,
                   "Return over the last 60 minutes."),
    "vwap_dev": (("vwap", "intraday_close"), lambda f: f["intraday_close"] / f["vwap"] - 1,
                 "Close relative to VWAP; positive = closed above the day's VWAP."),
    "volume_open30_share": (("volume_first30", "intraday_volume"), lambda f: f["volume_first30"] / f["intraday_volume"].where(f["intraday_volume"] > 0),
                            "Share of the day's volume in the first 30 minutes."),
    "volume_close60_share": (("volume_last60", "intraday_volume"), lambda f: f["volume_last60"] / f["intraday_volume"].where(f["intraday_volume"] > 0),
                             "Share of the day's volume in the last 60 minutes."),
    "upvol_ratio": (("upvol", "intraday_volume"), lambda f: f["upvol"] / f["intraday_volume"].where(f["intraday_volume"] > 0),
                    "Share of volume traded on up bars (buying-pressure proxy)."),
    "lot_notional": (("lot_size", "close"), lambda f: f["lot_size"] * f["close"],
                     "One F&O lot's rupee value (lot_size x close)."),
    "fut_basis": (("fut_close", "dhan_close"), lambda f: f["fut_close"] / f["dhan_close"] - 1,
                  "Current-month future over spot minus 1 (same-source prices). Jumps when the contract rolls."),
    "fut_basis_next": (("fut_close_next", "dhan_close"), lambda f: f["fut_close_next"] / f["dhan_close"] - 1,
                       "Next-month future over spot minus 1."),
    "fut_calendar_spread": (("fut_close", "fut_close_next"), lambda f: f["fut_close_next"] / f["fut_close"] - 1,
                            "Next-month over current-month future minus 1."),
    "fut_oi_chg_5": (("fut_oi",), lambda f: f["fut_oi"] / f["fut_oi"].shift(5).where(lambda s: s > 0) - 1,
                     "5-day relative change in current-month open interest."),
    "fut_oi_ratio_20": (("fut_oi",), lambda f: f["fut_oi"] / f["fut_oi"].rolling(20).mean(),
                        "Open interest relative to its 20-day average."),
    "fut_roll_ratio": (("fut_oi", "fut_oi_next"), lambda f: f["fut_oi_next"] / (f["fut_oi"] + f["fut_oi_next"]).where(lambda s: s > 0),
                       "Next-month share of open interest; rises toward 1 in expiry week as positions roll."),
    "fut_oi_to_volume": (("fut_oi", "fut_volume"), lambda f: f["fut_oi"] / f["fut_volume"].where(f["fut_volume"] > 0),
                         "Open interest per unit of futures volume."),
    "atm_iv": (("atm_call_iv", "atm_put_iv"), lambda f: (f["atm_call_iv"] + f["atm_put_iv"]) / 2,
               "Average of ATM call and put implied volatility."),
    "iv_skew": (("otm_put_iv", "otm_call_iv"), lambda f: f["otm_put_iv"] - f["otm_call_iv"],
                "Implied vol of the put one strike below ATM minus the call one strike above."),
    "iv_skew_atm": (("atm_put_iv", "atm_call_iv"), lambda f: f["atm_put_iv"] - f["atm_call_iv"],
                    "ATM put IV minus ATM call IV (put-call parity gap)."),
    "pcr_oi": (("atm_put_oi", "atm_call_oi"), lambda f: f["atm_put_oi"] / f["atm_call_oi"].where(f["atm_call_oi"] > 0),
               "ATM put open interest over ATM call open interest."),
    "pcr_volume": (("atm_put_volume", "atm_call_volume"), lambda f: f["atm_put_volume"] / f["atm_call_volume"].where(f["atm_call_volume"] > 0),
                   "ATM put volume over ATM call volume."),
    "straddle_pct": (("atm_call_close", "atm_put_close", "opt_spot"), lambda f: (f["atm_call_close"] + f["atm_put_close"]) / f["opt_spot"],
                     "ATM straddle price as a fraction of spot: the option market's implied move to expiry."),
}

NATIVE_FIELDS = ["open", "high", "low", "close", "volume"]
ENGINEERED_FIELDS = (
    [f"momentum_{w}" for w in (5, 20, 60)] + [f"volatility_{w}" for w in (5, 20, 60)]
    + ["rsi_7", "rsi_14", "atr_14"] + [f"sma_{w}" for w in (20, 50, 200)]
    + [f"ema_{w}" for w in (9, 20, 50)] + ["macd"] + [f"volume_ratio_{w}" for w in (20, 60)]
)


def _core_docs() -> dict:
    docs = {"open": "Adjusted daily open.", "high": "Adjusted daily high.", "low": "Adjusted daily low.",
            "close": "Adjusted daily close.", "volume": "Daily share volume.",
            "rsi_7": "7-day RSI.", "rsi_14": "14-day RSI.", "atr_14": "14-day average true range (price units).",
            "macd": "MACD line minus signal line (12/26/9)."}
    for w in (5, 20, 60):
        docs[f"momentum_{w}"] = f"close / close {w} days ago - 1."
        docs[f"volatility_{w}"] = f"Standard deviation of daily returns over {w} days."
    for w in (20, 50, 200):
        docs[f"sma_{w}"] = f"{w}-day simple moving average of close."
    for w in (9, 20, 50):
        docs[f"ema_{w}"] = f"{w}-day exponential moving average of close."
    for w in (20, 60):
        docs[f"volume_ratio_{w}"] = f"Volume over its {w}-day average."
    return docs


def field_catalog() -> dict:
    """What the engine can serve right now: {native, engineered, docs}. Dhan fields are
    listed only when credentials are configured and the dataset that builds them is on."""
    native, engineered, docs = list(NATIVE_FIELDS), list(ENGINEERED_FIELDS), _core_docs()
    if dhan_enabled():
        for dataset in dhan_datasets():
            for name, doc in DHAN_RAW_FIELDS[dataset].items():
                native.append(name)
                docs[name] = doc
        have = set(native)
        for name, (needs, _fn, doc) in DHAN_ENGINEERED.items():
            if have.issuperset(needs):
                engineered.append(name)
                docs[name] = doc
    return {"native": native, "engineered": engineered, "docs": docs}


# --- Assembly --------------------------------------------------------------------------

def get_dhan_fields(tickers, dates: pd.DatetimeIndex, progress=None, client=None, status: dict = None) -> dict:
    """Raw Dhan matrices (date x ticker, aligned to `dates`) as far as Dhan and the cache can
    serve them. A ticker or dataset that fails is simply missing here. Once the token is
    rejected or Dhan cannot be reached, the rest of the run is served from the cache without
    further requests, and `status["problem"]` says why."""
    if client is None:
        client = DhanClient(*_dhan_credentials())
    datasets = dhan_datasets()
    start, end = str(dates.min().date()), str(dates.max().date())
    tickers = list(tickers)
    per = {name: {} for name in _DHAN_FETCHERS}
    info = resolve_dhan_instruments(load_scrip_master(), tickers)
    rejected = []

    def guarded(name, t):
        def run(a, b):
            if rejected:
                raise _DhanSkipped()
            try:
                return _DHAN_FETCHERS[name](client, info[t], a, b)
            except (PermissionError, httpx.TransportError) as e:
                rejected.append(e)
                problem = str(e) if isinstance(e, PermissionError) else f"Dhan could not be reached ({type(e).__name__})."
                if status is not None:
                    status["problem"] = problem
                print(f"[dhan] {problem} Serving cached data only for the rest of this run.")
                raise
        return run

    for i, t in enumerate(tickers):
        if progress:
            progress(f"Loading Dhan data ({i + 1}/{len(tickers)})")
        if t not in info:
            print(f"[dhan] no NSE equity row in the scrip master for {t}; skipped")
            continue
        for name in _DHAN_FETCHERS:
            if name in datasets:
                df = _dhan_cached(name, t, start, end, guarded(name, t))
                if not df.empty:
                    per[name][t] = df
    fields = {}
    for frames in per.values():
        for col in {c for df in frames.values() for c in df.columns}:
            fields[col] = pd.DataFrame({t: df[col] for t, df in frames.items() if col in df}) \
                .reindex(index=dates, columns=tickers)
    if "master" in datasets:
        for col, key in (("lot_size", "lot_size"), ("tick_size", "tick_size"),
                         ("freeze_qty", "freeze_qty"), ("mtf_leverage", "mtf_leverage")):
            row = pd.Series({t: pd.to_numeric(pd.Series([info[t][key]]), errors="coerce").iloc[0]
                             for t in tickers if t in info}, dtype=float)
            fields[col] = pd.DataFrame(np.tile(row.reindex(tickers).to_numpy(), (len(dates), 1)),
                                       index=dates, columns=tickers)
    return fields


def compute_dhan_features(fields: dict) -> dict:
    """Engineered Dhan features; each is built only if all its inputs were loaded."""
    return {name: fn(fields) for name, (needs, fn, _doc) in DHAN_ENGINEERED.items()
            if all(n in fields for n in needs)}


def _yahoo_equivalents(ohlcv: dict) -> dict:
    """Raw Dhan fields that Yahoo data can stand in for. Yahoo prices are split/dividend
    adjusted and the VWAP is the (H+L+C)/3 approximation, so these are a stopgap, not a match."""
    return {"intraday_open": ohlcv["open"], "intraday_close": ohlcv["close"], "dhan_close": ohlcv["close"],
            "intraday_volume": ohlcv["volume"], "vwap": (ohlcv["high"] + ohlcv["low"] + ohlcv["close"]) / 3}


def _nan_runs(m: pd.DataFrame) -> pd.DataFrame:
    """Length of the run of consecutive NaN rows each NaN cell belongs to (0 for non-NaN)."""
    def run(col):
        v = col.to_numpy()
        group = np.cumsum(np.r_[True, v[1:] != v[:-1]])
        size = pd.Series(v).groupby(group).transform("size").to_numpy()
        return pd.Series(np.where(v, size, 0), index=col.index)
    return m.isna().apply(run)


def complete_dhan_fields(raw: dict, ohlcv: dict, status: dict = None) -> dict:
    """Turn whatever Dhan served into a full set of matrices, one per field the catalog advertises.
    - a run of 1..DHAN_MAX_GAP_DAYS missing trading days (today's bar not out yet, a one-day
      hole) is bridged with the last Dhan value; a gap at the very front of the window with
      nothing before it stays NaN
    - a run of DHAN_FALLBACK_AFTER or more missing days is replaced by Yahoo data for the fields
      Yahoo can supply (price, volume, VWAP approximation); other fields stay NaN there
    - a field Dhan supplied nothing for becomes an all-NaN matrix (or all-Yahoo, if it has an
      equivalent), so an expression using it evaluates instead of failing.
    When `status` is given, each field that took Yahoo values is appended to status["yahoo"]."""
    nan = pd.DataFrame(np.nan, index=ohlcv["close"].index, columns=ohlcv["close"].columns)
    yahoo = _yahoo_equivalents(ohlcv)
    out = {}
    for dataset in dhan_datasets():
        for name in DHAN_RAW_FIELDS[dataset]:
            m = raw.get(name, nan)
            if dataset != "master":
                run = _nan_runs(m)
                m = m.where(~(m.isna() & (run <= DHAN_MAX_GAP_DAYS)), m.ffill())
                if name in yahoo:
                    fill = m.isna() & (run >= DHAN_FALLBACK_AFTER) & yahoo[name].notna()
                    if status is not None and fill.any().any():
                        days = fill.index[fill.any(axis=1)]
                        status["yahoo"].append({"field": name, "first": str(days[0].date()), "last": str(days[-1].date()),
                                                "tickers": int(fill.any(axis=0).sum())})
                    m = m.mask(fill, yahoo[name])
            out[name] = m
    return out


def build_fields(ohlcv: dict, tickers, include_external_scores: bool = True, progress=None, status: dict = None) -> dict:
    """The one place the tester gets its field matrices from: OHLCV, engineered
    indicators, Dhan raw + engineered fields (if enabled), external score CSVs.
    If `status` is given and Dhan is enabled, status["dhan"] describes where Dhan data was
    missing (see data_notices)."""
    fields = dict(compute_features(ohlcv))
    fields.update(ohlcv)
    dates, columns = ohlcv["close"].index, list(ohlcv["close"].columns)
    if dhan_enabled():
        dhan = {"problem": None, "yahoo": [], "last_date": str(dates.max().date()), "n_tickers": len(columns)}
        if status is not None:
            status["dhan"] = dhan
        try:
            raw = get_dhan_fields(columns, dates, progress, status=dhan)
        except Exception as e:
            print(f"[dhan] could not load Dhan data ({e}); falling back to Yahoo where possible")
            dhan["problem"] = f"Dhan data could not be loaded ({e})"
            raw = {}
        fields.update(complete_dhan_fields(raw, ohlcv, status=dhan))
        fields.update(compute_dhan_features(fields))
    if include_external_scores:
        fields = register_external_scores(fields, dates, tickers)
    return fields


def data_notices(status: dict, expression: str, start: str, end: str) -> list:
    """User-facing warnings about Yahoo (YF) data standing in for Dhan data, limited to the
    fields `expression` actually uses (directly or through an engineered Dhan field) and to
    the backtest window. A gap of up to DHAN_MAX_GAP_DAYS days is bridged silently, so a
    notice only appears once Dhan has been missing for DHAN_FALLBACK_AFTER days or more.
    "YF" is spelled that way on purpose: the frontend rewrites "Yahoo Finance" to a generic phrase."""
    dhan = (status or {}).get("dhan")
    if not dhan or not dhan["yahoo"]:
        return []
    try:
        names = {n.id for n in ast.walk(ast.parse(expression, mode="eval")) if isinstance(n, ast.Name)}
        names |= {raw for n in names if n in DHAN_ENGINEERED for raw in DHAN_ENGINEERED[n][0]}
    except SyntaxError:
        names = None   # cannot tell which fields are used: warn about all of them
    used = [e for e in dhan["yahoo"]
            if (names is None or e["field"] in names) and e["first"] <= end and e["last"] >= start]
    if not used:
        return []
    first, last = max(min(e["first"] for e in used), start), min(max(e["last"] for e in used), end)
    fields = ", ".join(sorted(e["field"] for e in used))
    symbols = f"{max(e['tickers'] for e in used)} of {dhan['n_tickers']} symbols"
    caveat = ("Some mismatches are possible: YF prices are split/dividend adjusted and its VWAP is approximate, "
              "and Dhan-only futures and options fields have no values on those days.")
    if end >= dhan["last_date"] and any(e["last"] >= dhan["last_date"] for e in used):
        why = "Dhan is not connected" if dhan["problem"] else "Dhan has no recent data"
        return [f"{why}, so YF is the fallback for {fields} from {first} to {last} ({symbols}). {caveat}"]
    return [f"YF supplied {fields} from {first} to {last} ({symbols}), where Dhan had no data. {caveat}"]


def get_data(universe: str, start: str, end: str, *, ohlcv: dict = None, fields: dict = None,
             universe_mask_and_meta: tuple = None, market_cap: pd.DataFrame = None, benchmark: pd.Series = None,
             include_external_scores: bool = True, progress=None) -> dict:
    """Everything a backtest needs in one call:
    {tickers, ohlcv, fields, mask, universe_meta, benchmark, status}.
    Price history is loaded from at least the start of the rolling window (history_window()),
    or one year before `start` for older requests, so indicators are warm on day one.
    Any piece passed in (tests, cached runs) is used as-is instead of being fetched; the
    benchmark is None when it cannot be loaded (the run then reports it as unavailable)."""
    tickers = (list(ohlcv["close"].columns) if ohlcv is not None and universe_mask_and_meta is not None
               else get_universe_tickers(universe))
    if ohlcv is None:
        warmup = min(pd.Timestamp(history_window()[0]), pd.Timestamp(start) - pd.Timedelta(days=365))
        ohlcv = get_ohlcv(tickers, start=str(warmup.date()), end=end, progress=progress)
    mask, universe_meta = (get_universe(universe, ohlcv["close"], market_cap=market_cap)
                           if universe_mask_and_meta is None else universe_mask_and_meta)
    if benchmark is None:
        try:
            benchmark = fetch_benchmark(universe, ohlcv["close"].index)
        except Exception as e:
            print(f"[benchmark] unavailable: {e}")
    else:
        benchmark = benchmark.reindex(ohlcv["close"].index)
    status = {}
    if fields is None:
        fields = build_fields(ohlcv, tickers, include_external_scores=include_external_scores, progress=progress, status=status)
    return {"tickers": tickers, "ohlcv": ohlcv, "fields": fields, "mask": mask, "universe_meta": universe_meta,
            "benchmark": benchmark, "status": status}


# --- What the other modules ask the data layer (so none of them reaches into providers) ---

def field_names() -> list:
    """Every field name an expression may use right now (core + Dhan if enabled)."""
    catalog = field_catalog()
    return catalog["native"] + catalog["engineered"]


def field_docs() -> dict:
    """Field name -> one-line meaning, in catalog order: what the Gemini assistant is told."""
    docs = field_catalog()["docs"]
    return {name: docs.get(name, "") for name in field_names()}


def yfinance_available() -> bool:
    return yf is not None


def market_info(universe: str = None) -> dict:
    """Data source description for the API: Dhan is named only when it is configured."""
    return {"source": "Dhan + Yahoo Finance" if dhan_enabled() else "Yahoo Finance",
            "universe": universe or CONFIG["default_universe"]}


def data_dirs() -> list:
    """Directories whose absolute paths must not leak into user-facing messages."""
    return [CONFIG["universe_dir"], CONFIG["external_scores_dir"], CONFIG["cache_dir"]]


# --- Keeping the rolling history continuous ---------------------------------------------

def history_report(ohlcv: dict, status: dict, start: str, end: str) -> dict:
    """Coverage and continuity of what was loaded. A session is a date most symbols traded;
    a symbol has a gap for each session missing between its first and last data day."""
    valid = ohlcv["close"].notna()
    sessions = valid.index[valid.mean(axis=1) >= 0.5]
    gaps, empty = {}, []
    for t in valid.columns:
        s = valid[t].reindex(sessions)
        if not s.any():
            empty.append(t)
            continue
        missing = int((~s.loc[s.idxmax():s[::-1].idxmax()]).sum())
        if missing:
            gaps[t] = missing
    last = sessions.max()
    return {"window": {"start": start, "end": end},
            "first": str(sessions.min().date()), "last": str(last.date()),
            "current": bool(last >= pd.offsets.BDay().rollback(pd.Timestamp(end)) - pd.offsets.BDay(DHAN_MAX_GAP_DAYS)),
            "sessions": int(len(sessions)), "symbols": int(valid.shape[1]),
            "symbols_without_data": empty, "symbols_with_gaps": gaps,
            "dhan": status.get("dhan")}


def refresh_history(universe: str = None, progress=None) -> dict:
    """Bring every cache up to date for the rolling window (Yahoo prices, benchmark, and the
    Dhan datasets when configured) and report coverage. Cheap to run daily: only the days
    after each cache's last row are downloaded."""
    universe = universe or CONFIG["default_universe"]
    start, end = history_window()
    tickers = get_universe_tickers(universe)
    ohlcv = get_ohlcv(tickers, start, end, progress=progress)
    try:
        fetch_benchmark(universe, ohlcv["close"].index)
    except Exception as e:
        print(f"[benchmark] unavailable: {e}")
    status = {}
    build_fields(ohlcv, tickers, include_external_scores=False, progress=progress, status=status)
    return history_report(ohlcv, status, start, end)


if __name__ == "__main__":
    # Keep the rolling history current (run daily, e.g. from cron):  python data_source.py [NIFTY50]
    import sys
    print(json.dumps(refresh_history(sys.argv[1] if len(sys.argv) > 1 else None, progress=print), indent=2, default=str))
