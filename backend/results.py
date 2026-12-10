import numpy as np
import pandas as pd

from alpha_engine import max_drawdown_series
from strategy_health import safe_health

def num(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def pairs(raw):
    if not isinstance(raw, dict): return []
    out = []
    for k, v in raw.items():
        try: out.append((pd.Timestamp(k), num(v)))
        except Exception: pass
    return sorted(out, key=lambda x: x[0])

def frame_pairs(raw, column):
    if not isinstance(raw, dict): return []
    return sorted([(pd.Timestamp(d), num(row.get(column))) for d, row in raw.items()
                   if isinstance(row, dict)], key=lambda x: x[0])

def adapt_result(envelope, elapsed, config):
    r = envelope["result"]
    netp, grossp = pairs(r.get("net_returns")), pairs(r.get("gross_returns"))
    dates = [d.strftime("%Y-%m-%d") for d, _ in netp]
    net = pd.Series([v if v is not None else np.nan for _, v in netp],
                    index=pd.DatetimeIndex([d for d, _ in netp]), dtype=float)
    icp, ddp, turnp = pairs(r.get("ic_series")), pairs(r.get("drawdown_series")), pairs(r.get("turnover_series"))
    cnet, cgross = pairs(r.get("cum_net_returns")), pairs(r.get("cum_gross_returns"))
    def aligned(ps, transform=lambda v: v):
        m = {d.strftime("%Y-%m-%d"): (transform(v) if v is not None else None) for d, v in ps}
        return [m.get(d) for d in dates]
    window = net.rolling(60, min_periods=20)
    std = window.std()
    roll = window.mean().div(std.where(std > 0)) * np.sqrt(252)
    roll_map = {d.strftime("%Y-%m-%d"): num(v) for d, v in roll.items()}
    ic_series = pd.Series({d: v for d, v in icp if v is not None}).sort_index()
    ic_roll = ic_series.rolling(20, min_periods=1).mean()
    ic_roll_map = {pd.Timestamp(d).strftime("%Y-%m-%d"): num(v) for d, v in ic_roll.items()}
    ex = r.get("exposures") or {}
    longp, shortp, netexp = (frame_pairs(ex, "long_exposure"),
                             frame_pairs(ex, "short_exposure"),
                             frame_pairs(ex, "net_exposure"))
    yearly = []
    for year, yr in net.groupby(net.index.year):
        yr = yr.dropna()
        if yr.empty: continue
        cum = (1 + yr).cumprod()
        dd = max_drawdown_series(cum)
        vol = yr.std(ddof=1) * np.sqrt(252) if len(yr) > 1 else np.nan
        sharpe = yr.mean() / yr.std(ddof=1) * np.sqrt(252) if len(yr)>1 and yr.std(ddof=1)>0 else np.nan
        iv = [v for d,v in icp if d.year == year and v is not None]
        tv = [v for d,v in turnp if d.year == year and v is not None]
        yearly.append({"year": int(year), "return": num((cum.iloc[-1]-1)*100),
                       "sharpe": num(sharpe), "volatility": num(vol*100),
                       "maxDD": num(dd.min()*100), "turnover": num(np.mean(tv)*252) if tv else None,
                       "ic": num(np.mean(iv)) if iv else None, "days": int(len(yr))})
    qraw = r.get("quantile_summary") or {}
    quantiles = []
    for b, row in qraw.items():
        if isinstance(row, dict):
            try: bi = int(float(b)); label = f"Q{bi+1}"
            except Exception: label = str(b)
            quantiles.append({"bucket": label, "avg_return": num(row.get("avg_return")),
                              "cumulative_return": num(row.get("cumulative_return"))})
    quantiles.sort(key=lambda x: x["bucket"])
    meta = r.get("universe_metadata") or {}
    run_metadata = r.get("metadata") or {}
    coverage = r.get("coverage") or {}
    warnings = []
    if r.get("survivorship_bias_risk"):
        warnings.append("A single snapshot of index constituents is used across all backtest dates, which can introduce survivorship bias.")
    elif not meta.get("point_in_time", False):
        warnings.append("Point-in-time membership is unavailable for this run.")
    if days := run_metadata.get("deferred_rebalance_days"):
        warnings.append(f"Rebalances were deferred on {days} trading days because an execution price was missing or invalid.")
    if days := run_metadata.get("stale_price_days"):
        warnings.append(f"Positions used their last valid price on {days} trading days until a new quote became available.")
    if coverage.get("min_coverage") is not None and coverage["min_coverage"] < .7:
        warnings.append("Minimum cross-sectional signal coverage fell below 70%.")
    if config.get("execution_lag_bars") == 0:
        warnings.append("Same-bar execution may introduce optimistic assumptions.")
    if meta.get("data_assets", 0) < meta.get("requested_assets", 0):
        warnings.append(f"Market data was available for {meta['data_assets']} of {meta['requested_assets']} requested symbols.")
    if not r.get("benchmark", {}).get("available"):
        warnings.append("Benchmark data was unavailable for this run.")
    warnings.extend(meta.get("data_notices") or [])
    return {
      "experiment_id": envelope.get("experiment_id"), "status": "success", "elapsed_s": round(elapsed, 3),
      "data_mode": config["data_mode"],
      "config": config,
      "summary": {
        "annual_return_net": num(r.get("annual_return_net")), "annual_return_gross": num(r.get("annual_return_gross")),
        "sharpe_net": num(r.get("sharpe_net")), "sharpe_gross": num(r.get("sharpe_gross")),
        "sortino": num(r.get("sortino")), "calmar": num(r.get("calmar")),
        "max_drawdown": num(r.get("max_drawdown")), "turnover_annual": num(r.get("turnover_annual")),
        "ic_mean": num(r.get("ic_mean")), "ic_ir": num(r.get("ic_ir")), "fitness": None,
        "coverage_avg": num(coverage.get("avg_coverage")), "win_rate": num(r.get("win_rate")),
        "profit_factor": num(r.get("profit_factor"))},
      "benchmark": r.get("benchmark") or {}, "warnings": warnings,
      "universe": {"name": r.get("universe"), "construction": meta.get("construction_method", "Preset"),
                   "point_in_time": bool(meta.get("point_in_time", False)),
                   "survivorship_bias_risk": bool(r.get("survivorship_bias_risk")),
                   "n_assets": meta.get("n_assets") or meta.get("asset_count")},
      "series": {"dates": dates, "cum_gross": aligned(cgross, lambda v:v-1),
                 "cum_net": aligned(cnet, lambda v:v-1), "drawdown": aligned(ddp),
                 "gross_returns": aligned(grossp), "net_returns": aligned(netp),
                 "rolling_sharpe": [roll_map.get(d) for d in dates],
                 "turnover": aligned(turnp), "long": aligned(longp),
                 "short": aligned(shortp), "net": aligned(netexp)},
      "ic": {"dates": [d.strftime("%Y-%m-%d") for d,_ in icp], "values": [v for _,v in icp],
             "rolling": [ic_roll_map.get(d.strftime("%Y-%m-%d")) for d,_ in icp]},
      "quantiles": quantiles, "yearly": yearly,
      "health": safe_health(net, ic_series, r, config),
      "raw_summary": {"annual_vol": num(r.get("annual_vol")), "turnover_mean": num(r.get("turnover_mean")),
                      "factor_exposures": r.get("factor_exposures") or {}, "metadata": run_metadata}
    }

