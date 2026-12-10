"""Strategy health monitor.

Grades a finished backtest year by year, then separates how much of each year's
return came from the market (beta) and how much from the strategy itself.
"""

import logging
import time

import numpy as np
import pandas as pd

import data_source
from alpha_engine import max_drawdown_series

log = logging.getLogger(__name__)

RULES = {
    "block_days": 252,           # one "year" = 252 trading days
    "min_years": 3,
    "min_positive_share": 0.6,   # 60% of years should make money
    "min_median_sharpe": 0.5,
    "max_drawdown_limit": -0.25,
    "min_sharpe_slope": -0.3,
    "pass_score": 60,            # 3 of 5 checks
    "stress_return": -0.10,
    "stress_vol_multiple": 1.3,
    "easy_return": 0.20,
    "min_own_edge": 0.02,
    "lucky_share": 0.6,
    "unlucky_share": 0.5,
    "min_turnover": 0.5,
    "leak_ic": 0.15,             # IC above this = too good to be true
    "leak_sharpe": 4.0,
}

MARKET_HISTORY_START = "2008-01-01"
MARKET_TTL_SECONDS = 3600
_market_cache = {}


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if np.isfinite(x) else float("nan")


def _num(v, scale=1.0, digits=4):
    """JSON-safe number: None instead of NaN/inf."""
    x = _f(v) * scale
    return round(x, digits) if np.isfinite(x) else None


def market_returns(universe, price_field="close"):
    """Daily benchmark returns since 2008 (cached for an hour)."""
    ticker = data_source.BENCHMARK_TICKERS.get(str(universe).upper(), "^NSEI")
    cache_key = (ticker, price_field)
    hit = _market_cache.get(cache_key)
    if hit and time.time() - hit[0] < MARKET_TTL_SECONDS:
        return hit[1]
    end = data_source.history_window()[1]
    df = data_source.fetch_ohlcv_single(ticker, MARKET_HISTORY_START, end)
    if df.empty:
        raise RuntimeError(f"No benchmark data for {ticker}")
    prices = df[price_field]
    series = prices.where(np.isfinite(prices) & prices.gt(0)).pct_change(fill_method=None).dropna()
    series.index = pd.to_datetime(series.index)
    _market_cache[cache_key] = (time.time(), series)
    return series


def split_into_years(returns, block_days):
    r = returns.dropna()
    nonzero = r[r != 0]
    if nonzero.empty:
        return []
    r = r.loc[nonzero.index[0]:]          # drop warm-up days (no positions yet)
    blocks, end = [], len(r)
    while end - block_days >= 0:          # cut backwards from the latest day
        blocks.append(r.iloc[end - block_days:end])
        end -= block_days
    return blocks[::-1]


def year_report_card(block):
    vol = block.std() * np.sqrt(252)
    curve = (1 + block).cumprod()
    return {
        "start": str(block.index[0].date()),
        "end": str(block.index[-1].date()),
        "return": (1 + block).prod() - 1,
        "sharpe": (block.mean() * 252) / vol if vol > 0 else 0.0,
        "max_dd": max_drawdown_series(curve).min(),
    }


def label_market(block, normal_vol, rules):
    if len(block) < 100:
        return "unknown"
    ret = (1 + block).prod() - 1
    vol = block.std() * np.sqrt(252)
    if ret < rules["stress_return"] or vol > rules["stress_vol_multiple"] * normal_vol:
        return "stress"
    if ret > rules["easy_return"] and vol < normal_vol:
        return "easy"
    return "normal"


def market_attribution(strategy, market, normal_vol, rules):
    """Estimate the compounded return of the year's daily beta exposure."""
    unavailable = {"market": "unknown", "beta": None, "market_part": None, "own_edge": None}
    benchmark = market.reindex(strategy.index)
    if not np.isfinite(benchmark).all() or benchmark.nunique() < 2:
        return unavailable
    variance = benchmark.var()
    if not np.isfinite(variance) or variance <= 0:
        return unavailable
    beta = strategy.cov(benchmark) / variance
    beta_returns = beta * benchmark
    if not np.isfinite(beta_returns).all() or (beta_returns <= -1).any():
        return unavailable
    market_part = (1 + beta_returns).prod() - 1
    return {
        "market": label_market(benchmark, normal_vol, rules),
        "beta": beta,
        "market_part": market_part,
        "own_edge": (1 + strategy).prod() - 1 - market_part,
    }


def score_the_years(table, rules, whole_max_dd):
    score, reasons = 0, []
    limit = rules["max_drawdown_limit"]

    share = (table["return"] > 0).mean()
    if share >= rules["min_positive_share"]:
        score += 20
        reasons.append(f"PASS consistency: {share:.0%} of years made money")
    else:
        reasons.append(f"FAIL consistency: only {share:.0%} of years made money")

    med = table["sharpe"].median()
    if med >= rules["min_median_sharpe"]:
        score += 20
        reasons.append(f"PASS quality: typical yearly Sharpe is {med:.2f}")
    else:
        reasons.append(f"FAIL quality: typical yearly Sharpe is only {med:.2f}")

    worst = table["max_dd"].min()
    if worst > limit and whole_max_dd >= limit:
        score += 20
        reasons.append(f"PASS pain: worst yearly drawdown {worst:.0%}, whole backtest {whole_max_dd:.0%}")
    else:
        reasons.append(f"FAIL pain: worst yearly drawdown {worst:.0%}, whole backtest {whole_max_dd:.0%}")

    slope = np.polyfit(range(len(table)), table["sharpe"].values, 1)[0]
    if slope > rules["min_sharpe_slope"]:
        score += 20
        reasons.append(f"PASS decay: Sharpe trend is {slope:+.2f} per year")
    else:
        reasons.append(f"FAIL decay: Sharpe is falling {slope:+.2f} per year")

    last = table["sharpe"].iloc[-1]
    if last >= 0:
        score += 20
        reasons.append(f"PASS recent form: latest year Sharpe is {last:.2f}")
    else:
        reasons.append(f"FAIL recent form: latest year Sharpe is {last:.2f}")

    return score, reasons


def make_verdict(healthy, table, rules):
    if table["own_edge"].isna().any():
        base = "Healthy" if healthy else "Unhealthy"
        return "UNKNOWN_CONTEXT", (
            f"{base} on the return checks. Market attribution was unavailable for one or more periods."
        )

    bad = (table["return"] < 0) | (table["max_dd"] < rules["max_drawdown_limit"])
    bad_years, good_years = table[bad], table[~bad]
    good_market_driven = (good_years["own_edge"] < rules["min_own_edge"]).mean() if len(good_years) else 0
    bad_excused = ((bad_years["market_part"] < 0) &
                   (bad_years["own_edge"] > -rules["min_own_edge"])).mean() if len(bad_years) else 0

    if healthy and good_market_driven > rules["lucky_share"]:
        return "GOOD_BUT_LUCKY", (
            f"Strategy health is GOOD, but in {good_market_driven:.0%} of its good years the market did most "
            f"of the work. It may have been lucky. Potential could be BAD.")
    if healthy:
        return "GOOD_AND_ROBUST", (
            "Strategy health is GOOD, and the strategy added its own return beyond the market. Potential is GOOD.")
    if bad_excused >= rules["unlucky_share"]:
        return "BAD_BUT_UNLUCKY", (
            f"Strategy health is BAD, but {bad_excused:.0%} of its bad years were caused by a falling market "
            f"while the strategy's own part was fine. Potential could be GOOD.")
    return "BAD_AND_WEAK", (
        "Strategy health is BAD, and the market doesn't explain the losses. "
        "The strategy's own part was weak. Potential is BAD.")


def ic_range(ic_series, holding_period):
    """95% range for the mean IC (overlapping holding periods: n / holding_period)."""
    ic = ic_series.dropna()
    n_eff = max(len(ic) / max(holding_period, 1), 1)
    if len(ic) < 30 or n_eff <= 1:
        return None, None
    se = ic.std() / np.sqrt(n_eff)
    return ic.mean() - 1.96 * se, ic.mean() + 1.96 * se


def compute_health(net, ic_series, r, config):
    rules = RULES
    holding_period = int(config.get("holding_period") or 1)
    years = split_into_years(net, rules["block_days"])
    if len(years) < rules["min_years"]:
        return {"status": "insufficient_history", "score": None, "healthy": None,
                "verdict_code": "INSUFFICIENT_HISTORY",
                "verdict": f"Need at least {rules['min_years']} full years of returns, found {len(years)}.",
                "warnings": [], "reasons": [], "yearly": []}

    execution = r.get("execution_config") or {}
    price_field = execution.get("execution_price") or config.get("execution_price") or "close"
    try:
        market = market_returns(config.get("universe"), price_field)
    except Exception as error:
        log.warning("Health: market data unavailable: %s", error)
        market = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    normal_vol = market.groupby(market.index.year).std().median() * np.sqrt(252)
    table = pd.DataFrame([
        {**year_report_card(year), **market_attribution(year, market, normal_vol, rules)}
        for year in years
    ])
    warnings = []
    if table["own_edge"].isna().any():
        warnings.append("Market attribution requires usable benchmark returns on every strategy date in a period.")

    score, reasons = score_the_years(table, rules, _f(r.get("max_drawdown")))
    healthy = bool(score >= rules["pass_score"])
    code, verdict = make_verdict(healthy, table, rules)

    # does the signal itself predict anything?
    low, high = ic_range(ic_series, holding_period)
    if low is None:
        state = "unproven"
        warnings.append("Signal not proven: too little IC data to judge.")
    elif high < 0:
        state = "negative"
        warnings.append(f"Signal is significantly NEGATIVE (IC range {low:.3f} to {high:.3f}).")
    elif low > 0:
        state = "positive"
    else:
        state = "unproven"
        warnings.append(f"Signal not proven: IC range {low:.3f} to {high:.3f} includes zero, "
                        f"so we can't tell it from luck.")

    turnover = _f(r.get("turnover_annual"))
    if turnover < rules["min_turnover"]:
        warnings.append(f"Strategy barely trades (turnover {turnover:.2f}/yr). "
                        f"It may just be a buy-and-hold basket.")
    if r.get("survivorship_bias_risk"):
        warnings.append("The historical universe can omit securities that exited or were delisted, introducing survivorship bias.")

    if healthy and code == "GOOD_AND_ROBUST" and state != "positive":
        code = "GOOD_BUT_SIGNAL_UNPROVEN"
        verdict = ("Strategy health is GOOD on returns, but the signal is not statistically different from zero. "
                   "The returns may come from holding rising stocks rather than from the idea. "
                   "Potential is UNPROVEN.")
    if turnover < rules["min_turnover"] and code == "GOOD_BUT_SIGNAL_UNPROVEN":
        code = "GOOD_BUT_BASKET"
        verdict = ("Returns look good, but the strategy barely trades. It is effectively a buy-and-hold "
                   "basket of stocks, not a test of the idea. Potential is UNPROVEN.")

    ic_mean, sharpe_net = _f(r.get("ic_mean")), _f(r.get("sharpe_net"))
    if ic_mean > rules["leak_ic"] or sharpe_net > rules["leak_sharpe"]:
        warnings.append(f"High backtest metrics (IC {ic_mean:.2f}, Sharpe {sharpe_net:.1f}). "
                        "Review the data and expression for look-ahead or overfitting.")
        code = "SUSPICIOUS_LEAK"
        verdict = "The backtest exceeded a high-performance threshold and merits further review."

    yearly = [{"start": row["start"], "end": row["end"],
               "return": _num(row["return"], 100, 2), "sharpe": _num(row["sharpe"], 1, 2),
               "max_dd": _num(row["max_dd"], 100, 2), "market": row["market"],
               "beta": _num(row["beta"], 1, 2), "market_part": _num(row["market_part"], 100, 2),
               "own_edge": _num(row["own_edge"], 100, 2)}
              for _, row in table.iterrows()]

    return {"status": "ok", "score": int(score), "healthy": healthy,
            "verdict_code": code, "verdict": verdict,
            "warnings": warnings, "reasons": reasons, "yearly": yearly}


def safe_health(net, ic_series, r, config):
    """Never let a health bug break a backtest."""
    try:
        return compute_health(net, ic_series, r, config)
    except Exception:
        log.exception("Health check failed")
        return {"status": "error", "score": None, "healthy": None, "verdict_code": "ERROR",
                "verdict": "The health check could not be computed for this run.",
                "warnings": [], "reasons": [], "yearly": []}
