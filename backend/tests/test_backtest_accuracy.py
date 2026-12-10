import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import alpha_engine as engine
import results
import strategy_health as health


class ExecutionAccuracyTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2024-01-02", periods=5)
        self.request = {
            "expression": "rank(close)",
            "universe": "NIFTY50",
            "start": self.dates[0].date().isoformat(),
            "end": self.dates[-1].date().isoformat(),
            "portfolio": "TOP_K",
            "k": 1,
            "execution_lag_bars": 1,
            "execution_price": "open",
            "transaction_cost_bps": 10,
            "slippage_bps": 5,
        }

    def simulate(self, open_prices, close_prices, **settings):
        request = {**self.request, **settings}
        envelope = engine.run_backtest_api(
            request, _ohlcv={"open": open_prices, "close": close_prices},
            _fields={"close": close_prices},
            _universe_mask_and_meta=(close_prices.notna(), {"survivorship_bias_risk": True}),
            _benchmark_price=close_prices["B"], _record_tracker=False,
            _include_external_scores=False,
        )
        self.assertEqual(envelope["status"], "success", envelope.get("error"))
        return results.adapt_result(envelope, 0, {**request, "data_mode": "live-provider"})

    def test_unpriced_switch_waits_and_realizes_loss_when_quote_returns(self):
        close_prices = pd.DataFrame({"A": [101, 99, 99, 80, 80], "B": 100}, index=self.dates)
        open_prices = pd.DataFrame({"A": [100, 100, np.nan, 80, 80], "B": 100}, index=self.dates)

        for bad_price in (np.nan, 0, np.inf):
            with self.subTest(bad_price=bad_price):
                open_prices.loc[self.dates[2], "A"] = bad_price
                result = self.simulate(open_prices, close_prices)
                series = result["series"]
                np.testing.assert_allclose(series["turnover"], [0, .5, 0, 1, 0])
                np.testing.assert_allclose(series["gross_returns"], [0, 0, 0, -.2, 0])
                np.testing.assert_allclose(series["net_returns"], [0, -.00075, 0, -.2015, 0])
                self.assertAlmostEqual(series["cum_net"][-1], .99925 * .7985 - 1)
                self.assertTrue(any("Rebalances were deferred on 1" in warning for warning in result["warnings"]))
                self.assertTrue(any("last valid price on 1" in warning for warning in result["warnings"]))
                self.assertTrue(any("survivorship bias" in warning for warning in result["warnings"]))

    def test_no_position_opens_without_a_quote(self):
        close_prices = pd.DataFrame({"A": 101, "B": 100}, index=self.dates)
        open_prices = close_prices.copy()
        open_prices.loc[self.dates[1], "A"] = np.nan
        result = self.simulate(open_prices, close_prices)
        np.testing.assert_allclose(result["series"]["long"], [0, 0, 1, 1, 1])
        np.testing.assert_allclose(result["series"]["turnover"], [0, 0, .5, 0, 0])

    def test_first_day_entry_charges_cost_and_counts_toward_drawdown(self):
        prices = pd.DataFrame({"A": 101, "B": 100}, index=self.dates)
        result = self.simulate(prices, prices, start=self.dates[1].date().isoformat())
        series = result["series"]
        self.assertEqual(series["long"][0], 1)
        self.assertEqual(series["turnover"][0], .5)
        self.assertAlmostEqual(series["net_returns"][0], -.00075)
        self.assertAlmostEqual(result["summary"]["max_drawdown"], -.00075)


class HealthAccuracyTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2022-01-03", periods=756)
        self.market = pd.Series(np.tile([.008, -.006], 378), index=self.dates)
        self.strategy = self.market * 2
        self.ic = pd.Series(.03, index=self.dates)
        self.metrics = {
            "ic_mean": .03, "sharpe_net": engine.sharpe_ratio(self.strategy),
            "max_drawdown": -.012, "turnover_annual": 1,
        }

    def test_block_drawdown_includes_first_day_loss(self):
        block = pd.Series([-.3, .1, .1], index=self.dates[:3])
        self.assertAlmostEqual(health.year_report_card(block)["max_dd"], -.3)

    def test_missing_benchmark_dates_leave_attribution_unknown(self):
        for benchmark, missing_periods in (
            (self.market.iloc[:0], 3), (self.market.drop(self.dates[0]), 1),
            (pd.Series(.01, index=self.dates), 3),
        ):
            with self.subTest(missing_periods=missing_periods), \
                 patch.object(health, "market_returns", return_value=benchmark):
                report = health.compute_health(self.strategy, self.ic, self.metrics, {})
                self.assertEqual(report["status"], "ok")
                self.assertEqual(report["verdict_code"], "UNKNOWN_CONTEXT")
                missing = [year for year in report["yearly"] if year["beta"] is None]
                self.assertEqual(len(missing), missing_periods)
                for year in missing:
                    self.assertIsNone(year["market_part"])
                    self.assertIsNone(year["own_edge"])

    def test_market_attribution_compounds_leveraged_daily_returns(self):
        execution = {"execution_config": {"execution_price": "open"}}
        with patch.object(health, "market_returns", return_value=self.market) as market_returns:
            report = health.compute_health(self.strategy, self.ic, {**self.metrics, **execution}, {"universe": "NIFTY50"})
        market_returns.assert_called_once_with(
            "NIFTY50", "open", start="2021-12-27", end=self.dates[-1].date().isoformat(),
        )
        self.assertEqual(report["verdict_code"], "GOOD_BUT_LUCKY")
        for year in report["yearly"]:
            self.assertEqual(year["beta"], 2)
            self.assertEqual(year["market_part"], year["return"])
            self.assertEqual(year["own_edge"], 0)

    def test_market_returns_select_open_or_close_and_preserve_gaps(self):
        prices = pd.DataFrame({"open": [100, 110, np.nan, 90, 99], "close": [100, 120, 120, 120, 132]},
                              index=self.dates[:5])
        dates = {"start": "2022-01-03", "end": "2022-01-07"}
        with patch.object(health.data_source, "fetch_benchmark_ohlcv", return_value=prices):
            open_returns = health.market_returns("NIFTY50", "open", **dates)
            close_returns = health.market_returns("NIFTY50", "close", **dates)
        self.assertEqual(list(open_returns.index), [self.dates[1], self.dates[4]])
        self.assertAlmostEqual(open_returns.iloc[0], .1)
        self.assertAlmostEqual(close_returns.iloc[0], .2)
