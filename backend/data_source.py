"""Single source of data for the backtester: Dhan OHLCV and benchmark, universes,
external score CSVs, and engineered features. The tester
(alpha_engine.py) imports everything it needs from here.

Public API - other modules should get data only through these:
  get_data(universe, start, end, ...)  -> {tickers, ohlcv, fields, mask, universe_meta, status}
  fetch_benchmark(universe, dates)     -> index level series
  field_catalog()                      -> {native, engineered, docs} of the fields currently served
  configure_dhan(id, token)            -> enable Dhan fields without environment variables
                                          (normally: PROFNITT_API_KEY / PROFNITT_TOKEN_URL in backend/.env)
  python data_source.py [UNIVERSE]     -> refresh the daily candle caches"""

import ast
import glob
import json
import logging
import os
import re
import tempfile
import time
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock

import httpx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
log = logging.getLogger(__name__)

CONFIG = {
    "history_years": 10,   # rolling window kept continuous by history_window()/refresh_history()
    "cache_dir": str(Path(__file__).resolve().parent / "data_cache"),
    "universe_dir": str(Path(__file__).resolve().parent / "universes"),
    "external_scores_dir": str(Path(__file__).resolve().parent / "external_scores"),
    "default_universe": "NIFTY50",
}


MARKET_SOURCE = "Dhan"
BENCHMARK_SYMBOLS = {"NIFTY50": "NIFTY50", "NIFTY100": "NIFTY100",
                     "TOP250": "NIFTY50", "TOP500": "NIFTY50"}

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


def history_window(today=None) -> tuple:
    """(start, end) of the rolling history the backtester is served: the last
    CONFIG["history_years"] years up to today. Computed per call, so a long-running server
    never works from the date it started on."""
    end = pd.Timestamp(today or datetime.today()).normalize()
    start = end - pd.DateOffset(years=CONFIG["history_years"])
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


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
         the available universe only includes currently listed tickers, so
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
                     "outstanding supplied by the caller, so a stock's "
                     "ranking in 2019 can be distorted by a 2024 share count (buybacks, splits, "
                     "issuance). Survivorship-free: NO -- the candidate pool only contains tickers "
                     "that are still listed today, so anything delisted during the backtest window is "
                     "absent from the pool in every period, not just at the end.",
        }
        return mask, meta
    raise ValueError(f"Unknown universe: {name}")


def get_universe_mask(name: str, close: pd.DataFrame, market_cap: pd.DataFrame = None) -> pd.DataFrame:
    """Backward-compatible wrapper around get_universe() -- kept from v1's interface."""
    mask, _ = get_universe(name, close, market_cap)
    return mask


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
# DhanHQ v2 daily candles, optional datasets and instrument mappings
#
# Credentials come from the ProfNITT token service or the direct credential configuration.
# Without credentials the optional fields are unavailable.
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
DHAN_REFRESH_SECONDS = 3600  # a ticker already checked this recently (for this end date) is not re-requested
_DHAN_OVERRIDE = {}
_PROFNITT_CACHE = {}
_PROFNITT_LOCK = Lock()
DHAN_RETRY_STATUSES = {429, 500, 502, 503, 504}
DHAN_MAX_ATTEMPTS = 3
DHAN_MAX_RETRY_DELAY = 15


class DhanUnavailable(RuntimeError):
    """Dhan could not fulfill a historical data request within the retry budget."""


class DhanResponseError(ValueError):
    """Dhan rejected a request or returned unusable chart data."""


def _dhan_retry_delay(response, attempt, *, default=None):
    if default is None:
        default = 1.5 * (attempt + 1)
    value = response.headers.get("Retry-After") if response is not None else None
    if not value:
        return default
    try:
        seconds = int(value)
    except ValueError:
        try:
            expires = parsedate_to_datetime(value)
            seconds = (expires - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return default
    return max(default, seconds)


def configure_dhan(client_id: str, access_token: str):
    """Set credentials in code (e.g. Colab userdata) instead of environment variables."""
    _DHAN_OVERRIDE.update(client_id=client_id, access_token=access_token)


def _dhan_credentials():
    return tuple((_DHAN_OVERRIDE.get(key) or os.environ.get(f"DHAN_{key.upper()}", "")).strip()
                 for key in ("client_id", "access_token"))


def _profnitt_settings():
    return (os.environ.get("PROFNITT_TOKEN_URL", "").strip(), os.environ.get("PROFNITT_API_KEY", "").strip())


def _fetch_profnitt_credentials(settings):
    token_url, api_key = settings
    if not api_key.isascii() or not api_key.isprintable() or any(char.isspace() for char in api_key):
        raise PermissionError("The market data project API key contains invalid characters.")
    try:
        url = httpx.URL(token_url)
    except httpx.InvalidURL:
        raise DhanUnavailable("The market data token service URL is invalid.") from None
    if url.scheme != "https" or not url.host or url.userinfo:
        raise DhanUnavailable("Configure an HTTPS market data token service URL without embedded credentials.")

    for attempt in range(DHAN_MAX_ATTEMPTS):
        try:
            response = httpx.get(url, headers={"x-api-key": api_key, "Accept": "application/json"},
                                 timeout=httpx.Timeout(15, connect=5), follow_redirects=False)
        except httpx.TransportError:
            if attempt + 1 == DHAN_MAX_ATTEMPTS:
                raise DhanUnavailable("The market data token service could not be reached.") from None
            time.sleep(_dhan_retry_delay(None, attempt))
            continue
        if response.status_code in (401, 403):
            raise PermissionError("The market data token service rejected the project API key.")
        if response.is_success:
            break
        delay = _dhan_retry_delay(response, attempt, default=5)
        if response.status_code not in DHAN_RETRY_STATUSES or attempt + 1 == DHAN_MAX_ATTEMPTS or delay > 30:
            raise DhanUnavailable(f"The market data token service returned HTTP {response.status_code}. Try again shortly.")
        time.sleep(delay)

    try:
        body = response.json()
        credentials = (body["clientId"], body["accessToken"])
        expires_at = datetime.fromisoformat(body["expiresAt"])
        if expires_at.utcoffset() is None or any(
            not isinstance(value, str) or not value or not value.isascii() or not value.isprintable()
            or any(char.isspace() for char in value) for value in credentials
        ):
            raise ValueError
        expiry = expires_at.timestamp()
    except (ValueError, TypeError, KeyError, OverflowError, OSError):
        raise DhanUnavailable("The market data token service returned invalid credentials.") from None
    now = time.time()
    if expiry <= now:
        raise DhanUnavailable("The market data token service returned expired credentials. Try again shortly.")
    refresh_at = expiry - min(60, (expiry - now) / 2)
    return credentials, refresh_at


def _profnitt_credentials(settings, rejected=None):
    # Share a single refresh across concurrent callers in the same backend process.
    with _PROFNITT_LOCK:
        cached = _PROFNITT_CACHE.get("credentials")
        if (_PROFNITT_CACHE.get("settings") == settings and cached != rejected
                and time.time() < _PROFNITT_CACHE["refresh_at"]):
            return cached
        _PROFNITT_CACHE.clear()
        credentials, refresh_at = _fetch_profnitt_credentials(settings)
        _PROFNITT_CACHE.update(settings=settings, credentials=credentials, refresh_at=refresh_at)
        return credentials


def dhan_enabled() -> bool:
    settings = _profnitt_settings()
    if any(settings):
        return all(settings)
    return all(_dhan_credentials())


@contextmanager
def _dhan_client():
    settings = _profnitt_settings()
    if any(settings):
        if not all(settings):
            raise DhanUnavailable("Configure both the market data token service URL and project API key.")
        with DhanClient(token_settings=settings) as client:
            yield client
        return
    credentials = _dhan_credentials()
    if not all(credentials):
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN to load Dhan market data.")
    with DhanClient(*credentials) as client:
        yield client


def dhan_datasets() -> tuple:
    """Subset of DHAN_DATASETS to load; DHAN_DATASETS=intraday,futures narrows it
    (options history is by far the slowest to download)."""
    wanted = [d.strip() for d in os.environ.get("DHAN_DATASETS", "").split(",") if d.strip()]
    return tuple(d for d in DHAN_DATASETS if not wanted or d in wanted)


class DhanClient:
    """Thin DhanHQ v2 client: auth headers, rate-limit pauses, one retry policy."""

    def __init__(self, client_id: str = "", access_token: str = "", transport=None, *, token_settings=None):
        self.token_settings = token_settings
        self.credentials = (client_id, access_token)
        self.http = httpx.Client(
            base_url=DHAN_BASE_URL, timeout=httpx.Timeout(30, connect=8), transport=transport,
            headers={"Content-Type": "application/json", "Accept": "application/json"})

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.http.close()

    def _post(self, path: str, payload: dict, pause: float = 0.35) -> dict:
        refreshed = False
        for attempt in range(DHAN_MAX_ATTEMPTS):
            credentials = _profnitt_credentials(self.token_settings) if self.token_settings else self.credentials
            try:
                response = self._send_chart(path, payload, credentials)
                if response.status_code == 401 and self.token_settings and not refreshed:
                    refreshed = True
                    credentials = _profnitt_credentials(self.token_settings, rejected=credentials)
                    response = self._send_chart(path, payload, credentials)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as error:
                if attempt + 1 == DHAN_MAX_ATTEMPTS:
                    raise DhanUnavailable("Dhan could not be reached after retries. Try the backtest again shortly.") from error
                time.sleep(_dhan_retry_delay(None, attempt))
                continue
            if response.status_code not in DHAN_RETRY_STATUSES:
                return self._chart_response(path, response, pause)
            delay = _dhan_retry_delay(response, attempt)
            if attempt + 1 == DHAN_MAX_ATTEMPTS or delay > DHAN_MAX_RETRY_DELAY:
                raise DhanUnavailable(f"Dhan is temporarily unavailable (HTTP {response.status_code}). Try again shortly.")
            time.sleep(delay)

    def _send_chart(self, path, payload, credentials):
        client_id, access_token = credentials
        return self.http.post(path, json=payload, headers={"access-token": access_token, "client-id": client_id})

    @staticmethod
    def _chart_response(path, response, pause):
        status = response.status_code
        if status in (401, 403):
            raise PermissionError(f"Dhan rejected the request (HTTP {status}). "
                                  "Check the client ID, access token expiry and Historical Data API access.")
        time.sleep(pause)
        try:
            body = response.json()
        except ValueError:
            body = None
        if status in (400, 404) and isinstance(body, dict):
            message = str(body.get("errorMessage", "")).casefold()
            # Dhan uses DH-907 for historical ranges with no candles, including pre-listing chunks.
            if (path == "/charts/historical" and body.get("errorCode") == "DH-907"
                    or message.startswith(("no data", "no historical data", "no records"))):
                return {}
        if not response.is_success:
            raise DhanResponseError(f"Dhan did not accept the historical data request (HTTP {status}).")
        if not isinstance(body, dict):
            raise DhanResponseError("Dhan returned an invalid historical data response.")
        return body

    def daily(self, security_id, segment, instrument, start, end, oi=False, expiry_code=0):
        raw = self._post("/charts/historical", {
            "securityId": str(security_id), "exchangeSegment": segment, "instrument": instrument,
            "expiryCode": expiry_code, "oi": oi, "fromDate": start, "toDate": end})  # toDate is exclusive
        if raw and "timestamp" not in raw:
            raise DhanResponseError("Dhan returned an invalid daily candle response.")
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
    try:
        df = pd.DataFrame(raw)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    except (ValueError, TypeError, OverflowError) as error:
        raise DhanResponseError("Dhan returned malformed chart data.") from error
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


def _fetch_daily_ohlcv(client, security_id, segment, instrument, start, end):
    bars = _fetch_all(lambda a, b: client.daily(security_id, segment, instrument, a, b),
                      start, end, DHAN_CHUNK_DAYS["daily"])
    if bars.empty:
        return bars
    daily = bars.assign(date=_session_date(bars)).drop_duplicates("date", keep="last").set_index("date")
    if not set(NATIVE_FIELDS[:4]).issubset(daily):
        raise ValueError("Dhan returned a daily candle payload without OHLC prices.")
    daily = daily.reindex(columns=NATIVE_FIELDS).apply(pd.to_numeric, errors="coerce")
    daily = daily.where(np.isfinite(daily))
    daily = daily.where(daily.gt(0) | (daily.columns == "volume"))
    return daily.loc[start:end].dropna(subset=NATIVE_FIELDS[:4], how="all")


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
    cur, nxt = (series("NSE_FNO", "FUTSTK", 0, True), series("NSE_FNO", "FUTSTK", 1, True))
    out = pd.DataFrame({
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


@contextmanager
def _atomic_cache_file(destination):
    with tempfile.TemporaryDirectory(dir=Path(destination).parent) as folder:
        staged = Path(folder) / Path(destination).name
        yield staged
        os.replace(staged, destination)


def _read_dhan_cache(parquet, legacy_metadata):
    """Read a self-contained cache, including snapshots written by earlier versions."""
    try:
        frame = pd.read_parquet(parquet) if os.path.exists(parquet) else pd.DataFrame()
        metadata = frame.attrs.pop("dhan_cache", None)
        if metadata is None and os.path.exists(legacy_metadata):
            with open(legacy_metadata) as file:
                metadata = json.load(file)
        if metadata is not None:
            pd.Timestamp(metadata["start"])
            pd.Timestamp(metadata.get("checked_end", "1900-01-01"))
            float(metadata.get("checked", 0))
        if not frame.empty and not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError("Dhan cache index must contain trading dates.")
        return frame, metadata
    except (OSError, ValueError, TypeError, KeyError):
        log.warning("Ignoring unreadable Dhan cache %s", Path(parquet).name)
        return pd.DataFrame(), None


class _DhanSkipped(Exception):
    """Raised by the fetch guard once Dhan has rejected the token in this run (cache-only from then on)."""


def _dhan_cached(dataset, ticker, start, end, fetch, *, strict=False, force_refresh=False) -> pd.DataFrame:
    """Daily rows for start..end from the per-ticker cache, downloading only what it lacks, so
    a rolling 10-year window costs one small request per day (the front day just falls out of
    the slice). If the download fails the cached rows are returned as they are and
    optional fields can be assembled from the available data. Required daily data raises
    the provider error when a requested refresh fails. A short freshness window avoids
    repeatedly fetching empty ranges such as weekends."""
    parquet, meta_path = _dhan_cache_paths(dataset, ticker)
    have, metadata = _read_dhan_cache(parquet, meta_path)
    requested_start, requested_end = pd.Timestamp(start), pd.Timestamp(end)
    fetch_start, fetch_end, covered_from = requested_start, requested_end, start
    if metadata is not None:
        cached_start = pd.Timestamp(metadata["start"])
        if cached_start <= requested_start:
            covered_from = metadata["start"]
        elif not have.empty:
            # Backfill through the start of the cache, even for disjoint older requests.
            fetch_end = max(requested_end, cached_start - pd.Timedelta(days=1))
        if cached_start <= requested_start and not force_refresh:
            recent = (time.time() - float(metadata.get("checked", 0)) < DHAN_REFRESH_SECONDS
                      and requested_end <= pd.Timestamp(metadata.get("checked_end", "1900-01-01")))
            if recent or (not have.empty and requested_end <= have.index.max()):
                return have.loc[start:end]
            if not have.empty:
                fetch_start = have.index.max()
    df = have
    if fetch_start <= fetch_end:
        try:
            fetched_end = fetch_end.date().isoformat()
            new = fetch(fetch_start.date().isoformat(), fetched_end)
        except _DhanSkipped:
            new = None
        except Exception as e:
            if strict:
                raise
            print(f"[dhan] {dataset} refresh failed for {ticker}; using cached rows: {e}")
            new = None
        if new is not None:
            df = pd.concat([have, new]) if not have.empty else new.copy()
            if not df.empty:
                df.index = pd.to_datetime(df.index)
                df = df[~df.index.duplicated(keep="last")].sort_index()
            df.attrs["dhan_cache"] = {"start": covered_from, "checked": time.time(), "checked_end": fetched_end}
            try:
                with _atomic_cache_file(parquet) as staged:
                    df.to_parquet(staged)
            except OSError:
                log.warning("Could not write Dhan cache %s", Path(parquet).name, exc_info=True)
            finally:
                df.attrs.pop("dhan_cache", None)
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
_MASTER_REQUIRED = {"EXCH_ID", "SEGMENT", "SECURITY_ID", "INSTRUMENT", "UNDERLYING_SYMBOL", "SERIES", "SM_EXPIRY_DATE"}


def _read_scrip_master(source):
    raw = pd.read_csv(source, usecols=lambda col: col in _MASTER_COLS, low_memory=False)
    if not _MASTER_REQUIRED.issubset(raw):
        raise ValueError("Dhan returned an incomplete instrument master.")
    raw = raw[(raw["EXCH_ID"] == "NSE") & raw["INSTRUMENT"].isin(["EQUITY", "FUTSTK", "INDEX"])]
    if raw.empty:
        raise ValueError("Dhan's instrument master contains no NSE instrument mappings.")
    return raw


def load_scrip_master() -> pd.DataFrame:
    """Cache a daily snapshot of the NSE equity, futures and index instrument mappings."""
    folder = os.path.join(CONFIG["cache_dir"], "dhan")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"scrip_master_v2_{datetime.today():%Y%m%d}.csv")
    if os.path.exists(path):
        try:
            return _read_scrip_master(path)
        except (OSError, ValueError):
            log.warning("Ignoring unreadable Dhan instrument master snapshot %s", Path(path).name)
    try:
        with httpx.stream("GET", DHAN_SCRIP_MASTER_URL, follow_redirects=True,
                          timeout=httpx.Timeout(30, connect=8)) as response, tempfile.TemporaryFile() as download:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                download.write(chunk)
            download.seek(0)
            raw = _read_scrip_master(download)
    except (httpx.HTTPError, OSError, ValueError) as error:
        for older in sorted(glob.glob(os.path.join(folder, "scrip_master_v2_*.csv")), reverse=True):
            try:
                raw = _read_scrip_master(older)
            except (OSError, ValueError):
                continue
            log.warning("Dhan instrument master unavailable, using %s", Path(older).name)
            return raw
        raise DhanUnavailable("Dhan's instrument master could not be loaded from images.dhan.co.") from error
    try:
        with _atomic_cache_file(path) as staged:
            raw.to_csv(staged, index=False)
    except OSError:
        log.warning("Could not cache the Dhan instrument master", exc_info=True)
    return raw


def resolve_dhan_instruments(master: pd.DataFrame, tickers, today=None) -> dict:
    """ticker -> {equity_id, lot_size, freeze_qty, tick_size, mtf_leverage}. Tickers with no
    NSE EQ row are omitted. Lot size and freeze quantity come from the nearest stock future."""
    today = pd.Timestamp(today or datetime.today()).normalize()
    symbol = master["UNDERLYING_SYMBOL"].astype(str).str.upper().str.strip()
    equity_symbol = symbol
    if "SYMBOL_NAME" in master:
        equity_symbol = master["SYMBOL_NAME"].fillna("").str.upper().str.strip().str.removesuffix("-EQ")
    eq = master[(master["INSTRUMENT"] == "EQUITY") & (master["SEGMENT"] == "E")
                & (master["SERIES"].astype(str).str.upper() == "EQ")]
    fut = master[master["INSTRUMENT"] == "FUTSTK"].assign(_exp=lambda d: pd.to_datetime(d["SM_EXPIRY_DATE"], errors="coerce"))
    fut = fut[fut["_exp"] >= today].sort_values("_exp")
    out = {}
    for t in tickers:
        rows = eq[(symbol.loc[eq.index] == t.upper()) | (equity_symbol.loc[eq.index] == t.upper())]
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


def _resolve_dhan_index(master, index_symbol):
    indices = master[master["INSTRUMENT"] == "INDEX"]
    names = indices.reindex(columns=["SYMBOL_NAME", "DISPLAY_NAME", "UNDERLYING_SYMBOL"])
    matches = names.apply(lambda col: col.astype("string").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True))
    ids = indices.loc[matches.eq(index_symbol).any(axis=1), "SECURITY_ID"].dropna().unique()
    if len(ids) != 1:
        raise RuntimeError(f"Dhan's scrip master does not uniquely identify index {index_symbol}.")
    return int(ids[0])


def _daily_candles(client, security_id, segment, instrument, start, end, force_refresh=False):
    return _dhan_cached(
        "daily", f"{segment}_{security_id}", start, end,
        lambda a, b: _fetch_daily_ohlcv(client, security_id, segment, instrument, a, b),
        strict=True, force_refresh=force_refresh,
    )


def fetch_ohlcv_single(ticker, start, end, force_refresh=False) -> pd.DataFrame:
    """Dhan NSE equity candles over inclusive dates."""
    with _dhan_client() as client:
        info = resolve_dhan_instruments(load_scrip_master(), [ticker]).get(ticker)
        if info is None:
            return pd.DataFrame(columns=NATIVE_FIELDS)
        return _daily_candles(client, info["equity_id"], "NSE_EQ", "EQUITY", start, end, force_refresh)


def get_ohlcv(tickers, start=None, end=None, force_refresh=False, progress=None) -> dict:
    window_start, window_end = history_window()
    start, end = start or window_start, end or window_end
    tickers = list(dict.fromkeys(tickers))
    per_ticker = {}
    with _dhan_client() as client:
        info = resolve_dhan_instruments(load_scrip_master(), tickers)
        for index, ticker in enumerate(tickers):
            if progress:
                progress(f"Loading daily market prices ({index + 1}/{len(tickers)})")
            if ticker in info:
                frame = _daily_candles(client, info[ticker]["equity_id"], "NSE_EQ", "EQUITY",
                                       start, end, force_refresh)
                if not frame.empty:
                    per_ticker[ticker] = frame
    if not per_ticker:
        raise RuntimeError("Dhan returned no daily prices for the requested universe and dates.")
    return {
        col: pd.DataFrame({ticker: frame[col] for ticker, frame in per_ticker.items()})
        .sort_index().reindex(columns=tickers)
        for col in NATIVE_FIELDS
    }


def fetch_benchmark_ohlcv(universe, start, end) -> pd.DataFrame:
    """Dhan index candles for the configured benchmark."""
    symbol = BENCHMARK_SYMBOLS.get(str(universe).upper())
    if symbol is None:
        return pd.DataFrame(columns=NATIVE_FIELDS)
    with _dhan_client() as client:
        security_id = _resolve_dhan_index(load_scrip_master(), symbol)
        return _daily_candles(client, security_id, "IDX_I", "INDEX", start, end)


def fetch_benchmark(universe, dates, price_field="close") -> pd.Series | None:
    frame = fetch_benchmark_ohlcv(universe, dates.min().date().isoformat(), dates.max().date().isoformat())
    return None if frame.empty else frame[price_field].reindex(dates)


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
    "fut_basis": (("fut_close", "close"), lambda f: f["fut_close"] / f["close"] - 1,
                  "Current-month future over spot minus 1 (same-source prices). Jumps when the contract rolls."),
    "fut_basis_next": (("fut_close_next", "close"), lambda f: f["fut_close_next"] / f["close"] - 1,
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
    docs = {"open": "Dhan daily open.", "high": "Dhan daily high.", "low": "Dhan daily low.",
            "close": "Dhan daily close.", "volume": "Dhan daily share volume.",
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

def get_dhan_fields(tickers, dates: pd.DatetimeIndex, progress=None, client=None, status: dict = None,
                    datasets=None) -> dict:
    """Raw Dhan matrices (date x ticker, aligned to `dates`) as far as Dhan and the cache can
    serve them. A ticker or dataset that fails is simply missing here. Once the token is
    rejected or Dhan cannot be reached, the rest of the run is served from the cache without
    further requests, and `status["problem"]` says why."""
    if client is None:
        with _dhan_client() as client:
            return get_dhan_fields(tickers, dates, progress, client, status, datasets)
    if datasets is None:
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
            except (PermissionError, DhanUnavailable, httpx.TransportError) as e:
                rejected.append(e)
                problem = str(e) if isinstance(e, (PermissionError, DhanUnavailable)) else "Dhan could not be reached."
                if status is not None:
                    status["problem"] = problem
                print(f"[dhan] {problem} Serving cached data only for the rest of this run.")
                raise
        return run

    for i, t in enumerate(tickers):
        if progress:
            progress(f"Loading optional market data ({i + 1}/{len(tickers)})")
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


def _expression_fields(expression):
    if expression is None:
        return None
    try:
        names = {node.id for node in ast.walk(ast.parse(expression, mode="eval")) if isinstance(node, ast.Name)}
    except SyntaxError:
        return None
    return names | {raw for name in names if name in DHAN_ENGINEERED for raw in DHAN_ENGINEERED[name][0]}


def build_fields(ohlcv: dict, tickers, include_external_scores: bool = True, progress=None,
                 status: dict = None, expression: str | None = None) -> dict:
    """Assemble daily indicators and the optional Dhan datasets requested by the expression."""
    fields = {**compute_features(ohlcv), **ohlcv}
    close = ohlcv["close"]
    dates, columns = close.index, list(close.columns)
    if dhan_enabled():
        requested = _expression_fields(expression)
        enabled = dhan_datasets()
        names = {name for dataset in enabled for name in DHAN_RAW_FIELDS[dataset]
                 if requested is None or name in requested}
        datasets = tuple(dataset for dataset in enabled if names.intersection(DHAN_RAW_FIELDS[dataset]))
        dhan = {"problem": None}
        if status is not None and names:
            status["dhan"] = dhan
        raw = {}
        if datasets:
            try:
                with _dhan_client() as client:
                    raw = get_dhan_fields(columns, dates, progress, client=client, status=dhan, datasets=datasets)
            except Exception:
                dhan["problem"] = "Dhan's optional datasets could not be loaded."
        missing = pd.DataFrame(np.nan, index=dates, columns=columns)
        fields.update({name: raw.get(name, missing) for name in names})
        fields.update(compute_dhan_features(fields))
        if status is not None and names and expression is not None:
            dhan["missing"] = {name: (fields[name].isna() & close.notna()) for name in sorted(names)}
    if include_external_scores:
        fields = register_external_scores(fields, dates, tickers)
    return fields


def data_notices(status: dict, expression: str, start: str, end: str) -> list:
    """Report optional data gaps for the fields and dates used by the strategy."""
    dhan = (status or {}).get("dhan", {})
    names = _expression_fields(expression)
    missing = {name: gaps.loc[start:end] for name, gaps in dhan.get("missing", {}).items()
               if names is None or name in names}
    used = {name: gaps for name, gaps in missing.items() if gaps.any().any()}
    if not used:
        return []
    sessions = pd.concat([gaps.any(axis=1) for gaps in used.values()], axis=1).any(axis=1)
    days = sessions.index[sessions]
    fields = ", ".join(used)
    notice = f"Dhan had missing data for {fields} between {days[0].date()} and {days[-1].date()}."
    if dhan.get("problem"):
        notice += f" {dhan['problem']}"
    return [notice]


def get_data(universe: str, start: str, end: str, *, ohlcv: dict = None, fields: dict = None,
             universe_mask_and_meta: tuple = None, market_cap: pd.DataFrame = None, benchmark: pd.Series = None,
             include_external_scores: bool = True, progress=None, expression: str | None = None,
             benchmark_price_field="close") -> dict:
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
            benchmark = fetch_benchmark(universe, ohlcv["close"].index, benchmark_price_field)
        except Exception as e:
            print(f"[benchmark] unavailable: {e}")
    else:
        benchmark = benchmark.reindex(ohlcv["close"].index)
    status = {}
    if fields is None:
        fields = build_fields(ohlcv, tickers, include_external_scores=include_external_scores,
                              progress=progress, status=status, expression=expression)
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


def market_info(universe: str = None) -> dict:
    return {"source": MARKET_SOURCE, "universe": universe or CONFIG["default_universe"]}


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
            "current": bool(last >= pd.offsets.BDay().rollback(pd.Timestamp(end)) - pd.offsets.BDay(2)),
            "sessions": int(len(sessions)), "symbols": int(valid.shape[1]),
            "symbols_without_data": empty, "symbols_with_gaps": gaps,
            "dhan": status.get("dhan")}


def refresh_history(universe: str = None, progress=None) -> dict:
    """Refresh the rolling Dhan history and report data coverage."""
    universe = universe or CONFIG["default_universe"]
    start, end = history_window()
    tickers = get_universe_tickers(universe)
    ohlcv = get_ohlcv(tickers, start, end, progress=progress)
    try:
        fetch_benchmark(universe, ohlcv["close"].index)
    except Exception as e:
        print(f"[benchmark] unavailable: {e}")
    return history_report(ohlcv, {}, start, end)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
    # Keep the rolling history current (run daily, e.g. from cron):  python data_source.py [NIFTY50]
    import sys
    print(json.dumps(refresh_history(sys.argv[1] if len(sys.argv) > 1 else None, progress=print), indent=2, default=str))
