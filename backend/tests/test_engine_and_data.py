import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd

import alpha_engine as engine
import assistant
import data_source as ds

IST = "Asia/Kolkata"


def epoch(ts):
    return pd.Timestamp(ts, tz=IST).timestamp()


def make_ohlcv(days=40, tickers=("AAA", "BBB", "CCC")):
    idx = pd.bdate_range("2026-01-05", periods=days)
    rng = np.random.default_rng(1)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (days, len(tickers))).cumsum(0)), idx, list(tickers))
    return {"open": close.shift(1).fillna(close), "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": pd.DataFrame(rng.integers(1e5, 1e6, close.shape).astype(float), idx, list(tickers))}


class ScalarOperatorTest(unittest.TestCase):
    def setUp(self):
        self.ohlcv = make_ohlcv()
        self.fields = {**ds.compute_features(self.ohlcv), **self.ohlcv}

    def run_expr(self, expr):
        return engine.evaluate_expression(expr, self.fields)

    def test_if_else_accepts_constants_in_every_position(self):
        for expr in ["if_else(gt(close, sma_20), 1, -1)", "if_else(gt(close, 100), 1.0, 0.0)",
                     "if_else(gt(close, sma_20), momentum_5, 0)", "if_else(1, close, open)",
                     "rank(if_else(gt(close, sma_20), 1, -1))"]:
            self.assertIsInstance(self.run_expr(expr), pd.DataFrame, expr)

    def test_if_else_values(self):
        out = self.run_expr("if_else(gt(close, sma_20), 1, -1)")
        expected = np.where(self.fields["close"] > self.fields["sma_20"], 1, -1)
        np.testing.assert_array_equal(out.to_numpy(), expected)

    def test_nan_condition_is_false_not_true(self):
        out = self.run_expr("if_else(sma_200, 1, -1)")   # sma_200 is NaN for the whole short history
        self.assertTrue((out == -1).all().all())

    def test_logical_operators_accept_constants(self):
        self.assertTrue(self.run_expr("and_(gt(close, 0), 1)").all().all())
        self.assertFalse(self.run_expr("or_(lt(close, 0), 0)").any().any())
        self.assertTrue(self.run_expr("not_(lt(close, 0))").all().all())

    def test_trade_when_accepts_constant_signal(self):
        out = self.run_expr("trade_when(gt(volume_ratio_20, 1), 1, lt(rsi_14, 20))")
        self.assertTrue(set(out.stack().unique()) <= {1.0})

    def test_constants_only_is_an_expression_error_not_a_crash(self):
        with self.assertRaises(engine.AlphaExpressionError):
            self.run_expr("if_else(1, 1, 0)")


class DhanClientTest(unittest.TestCase):
    def client(self, handler):
        return ds.DhanClient("cid", "tok", transport=httpx.MockTransport(handler))

    def test_headers_and_payload(self):
        seen = {}

        def handler(request):
            seen["headers"], seen["body"], seen["path"] = request.headers, request.read(), request.url.path
            return httpx.Response(200, json={"timestamp": [epoch("2026-01-05 09:15")], "close": [1.0]})

        with patch.object(ds.time, "sleep"):
            frame = self.client(handler).daily(1333, "NSE_FNO", "FUTSTK", "2026-01-01", "2026-02-01", oi=True, expiry_code=1)
        self.assertEqual(seen["path"], "/v2/charts/historical")
        self.assertEqual(seen["headers"]["access-token"], "tok")
        self.assertIn(b'"expiryCode":1', seen["body"].replace(b" ", b""))
        self.assertEqual(frame["timestamp"].dt.tz.zone, IST)

    def test_rejected_credentials_raise_permission_error(self):
        with patch.object(ds.time, "sleep"), self.assertRaises(PermissionError):
            self.client(lambda r: httpx.Response(401)).daily(1, "NSE_EQ", "EQUITY", "a", "b")

    def test_retries_rate_limit_once_then_succeeds(self):
        replies = [httpx.Response(429), httpx.Response(200, json={})]
        with patch.object(ds.time, "sleep"):
            out = self.client(lambda r: replies.pop(0)).daily(1, "NSE_EQ", "EQUITY", "a", "b")
        self.assertTrue(out.empty)


def intraday_payload(day, n=75):
    start = pd.Timestamp(f"{day} 09:15", tz=IST)
    ts = [(start + pd.Timedelta(minutes=5 * i)).timestamp() for i in range(n)]
    price = 100 + 0.1 * np.arange(n)
    return {"timestamp": ts, "open": price.tolist(), "high": (price + 0.07).tolist(),
            "low": price.tolist(), "close": (price + 0.05).tolist(), "volume": [10] * n}


class CollapseTest(unittest.TestCase):
    def test_intraday_session_collapse(self):
        out = ds.collapse_intraday(ds._dhan_frame(intraday_payload("2026-01-05"))).iloc[0]
        price = 100 + 0.1 * np.arange(75)
        typical = (price + 0.07 + price + price + 0.05) / 3
        self.assertAlmostEqual(out["vwap"], typical.mean())
        self.assertAlmostEqual(out["intraday_open"], 100.0)
        self.assertAlmostEqual(out["intraday_close"], 107.45)
        self.assertAlmostEqual(out["px_first30"], 100.55)       # close of the 09:40 bar
        self.assertAlmostEqual(out["px_last60"], 106.3)         # open of the 14:30 bar
        self.assertEqual((out["intraday_volume"], out["volume_first30"], out["volume_last60"], out["upvol"]),
                         (750, 60, 120, 750))
        returns = np.diff(np.log(price + 0.05))
        self.assertAlmostEqual(out["rv_5m"], (returns ** 2).sum())

    def test_option_leg_daily_collapse(self):
        ts = [epoch("2026-01-05 10:15"), epoch("2026-01-05 15:15")]
        leg = ds.collapse_option_leg(ds._dhan_frame({"timestamp": ts, "close": [5, 6], "iv": [20, 21],
                                                     "oi": [100, 110], "volume": [3, 4], "spot": [200, 201]}))
        self.assertEqual(leg.iloc[0].to_dict(), {"close": 6, "iv": 21, "oi": 110, "volume": 7, "spot": 201})


MASTER = pd.DataFrame([
    {"EXCH_ID": "NSE", "SEGMENT": "E", "SECURITY_ID": 11, "INSTRUMENT": "EQUITY", "UNDERLYING_SYMBOL": "AAA",
     "SERIES": "EQ", "TICK_SIZE": 5.0, "MTF_LEVERAGE": 4.0},
    {"EXCH_ID": "NSE", "SEGMENT": "E", "SECURITY_ID": 12, "INSTRUMENT": "EQUITY", "UNDERLYING_SYMBOL": "BBB",
     "SERIES": "EQ", "TICK_SIZE": 5.0, "MTF_LEVERAGE": 3.0},
    {"EXCH_ID": "NSE", "SEGMENT": "E", "SECURITY_ID": 13, "INSTRUMENT": "EQUITY", "UNDERLYING_SYMBOL": "BBB",
     "SERIES": "BE", "TICK_SIZE": 5.0, "MTF_LEVERAGE": 0.0},
    {"EXCH_ID": "NSE", "SEGMENT": "D", "SECURITY_ID": 901, "INSTRUMENT": "FUTSTK", "UNDERLYING_SYMBOL": "AAA",
     "LOT_SIZE": 500, "SM_FREEZE_QTY": 9000, "SM_EXPIRY_DATE": "2099-02-24 14:30:00"},
    {"EXCH_ID": "NSE", "SEGMENT": "D", "SECURITY_ID": 902, "INSTRUMENT": "FUTSTK", "UNDERLYING_SYMBOL": "AAA",
     "LOT_SIZE": 600, "SM_FREEZE_QTY": 9500, "SM_EXPIRY_DATE": "2099-03-31 14:30:00"},
    {"EXCH_ID": "NSE", "SEGMENT": "D", "SECURITY_ID": 903, "INSTRUMENT": "FUTSTK", "UNDERLYING_SYMBOL": "AAA",
     "LOT_SIZE": 400, "SM_FREEZE_QTY": 1, "SM_EXPIRY_DATE": "2001-01-25 14:30:00"},
])


class ScripMasterTest(unittest.TestCase):
    def test_resolution_uses_eq_series_and_nearest_unexpired_future(self):
        out = ds.resolve_dhan_instruments(MASTER, ["AAA", "BBB", "ZZZ"], today="2026-01-05")
        self.assertEqual(set(out), {"AAA", "BBB"})                     # ZZZ has no NSE EQ row
        self.assertEqual(out["BBB"]["equity_id"], 12)                  # not the BE-series row
        self.assertEqual((out["AAA"]["lot_size"], out["AAA"]["freeze_qty"]), (500, 9000))
        self.assertIsNone(out["BBB"]["lot_size"])


class FakeDhan:
    """Stands in for DhanClient: serves deterministic payloads and records every call."""

    def __init__(self):
        self.calls = []

    @staticmethod
    def days(a, b):
        return pd.bdate_range(a, pd.Timestamp(b) - pd.Timedelta(days=1))

    def intraday(self, sid, seg, inst, a, b):
        self.calls.append(("intraday", sid, a, b))
        parts = [ds._dhan_frame(intraday_payload(d.strftime("%Y-%m-%d"))) for d in self.days(a, b)]
        return pd.concat(parts) if parts else pd.DataFrame()

    def daily(self, sid, seg, inst, a, b, oi=False, expiry_code=0):
        self.calls.append(("daily", sid, seg, expiry_code, a, b))
        d = self.days(a, b)
        n = np.arange(len(d))
        base = {"NSE_EQ": 100.0, "NSE_FNO": 101.0 + expiry_code}[seg]
        raw = {"timestamp": [epoch(x) for x in d], "close": (base + n).tolist(), "volume": [1000] * len(d)}
        if oi:
            raw["open_interest"] = (5000 + 100 * n + 1000 * expiry_code).tolist()
        return ds._dhan_frame(raw) if len(d) else pd.DataFrame()

    def rolling_option(self, sid, strike, kind, a, b):
        self.calls.append(("option", sid, strike, kind, a, b))
        d = self.days(a, b)
        ts = [epoch(f"{x:%Y-%m-%d} {h}:15") for x in d for h in (10, 15)]
        n = len(ts)
        iv = {"ATM": 20.0, "ATM+1": 18.0, "ATM-1": 24.0}[strike]
        return ds._dhan_frame({"timestamp": ts, "close": [5.0] * n, "iv": [iv] * n, "oi": [100] * n,
                               "volume": [2] * n, "spot": [100.0] * n}) if n else pd.DataFrame()


class DhanCase(unittest.TestCase):
    """Shared fixture: Dhan credentials in env, temp cache dir, fake scrip master, no sleeping."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for target in (patch.dict(ds.CONFIG, {"cache_dir": self.tmp.name}),
                       patch.dict(os.environ, {"DHAN_CLIENT_ID": "c", "DHAN_ACCESS_TOKEN": "t"}),
                       patch.object(ds, "load_scrip_master", return_value=MASTER),
                       patch.object(ds.time, "sleep")):
            target.start()
            self.addCleanup(target.stop)
        os.environ.pop("DHAN_DATASETS", None)
        self.ohlcv = make_ohlcv(days=10, tickers=("AAA", "BBB"))


class DhanFieldsTest(DhanCase):
    def test_build_fields_adds_raw_and_engineered_dhan_fields(self):
        fake = FakeDhan()
        with patch.object(ds, "DhanClient", return_value=fake):
            fields = ds.build_fields(self.ohlcv, ["AAA", "BBB"], include_external_scores=False)
        catalog = ds.field_catalog()
        for name in catalog["native"] + catalog["engineered"]:
            self.assertIn(name, fields, name)
            self.assertEqual(fields[name].shape, self.ohlcv["close"].shape, name)
        self.assertAlmostEqual(fields["lot_size"].loc[:, "AAA"].iloc[3], 500)
        self.assertTrue(fields["lot_size"]["BBB"].isna().all())         # BBB has no futures row
        self.assertAlmostEqual(fields["atm_iv"]["AAA"].iloc[0], 20.0)
        self.assertAlmostEqual(fields["iv_skew"]["AAA"].iloc[0], 6.0)
        self.assertAlmostEqual(fields["straddle_pct"]["AAA"].iloc[0], 0.1)
        self.assertAlmostEqual(fields["fut_basis"]["AAA"].iloc[0], 101 / 100 - 1)
        self.assertAlmostEqual(fields["fut_roll_ratio"]["AAA"].iloc[0], 6000 / 11000)
        self.assertTrue((fields["ret_first30"]["AAA"].dropna() > 0).all())

    def test_new_fields_work_in_expressions_and_the_validator(self):
        with patch.object(ds, "DhanClient", return_value=FakeDhan()):
            fields = ds.build_fields(self.ohlcv, ["AAA", "BBB"], include_external_scores=False)
        for expr in ["rank(ts_delta(fut_oi, 2)) * sign(fut_basis)", "if_else(gt(atm_iv, 19), vwap_dev, -1)",
                     "-ts_zscore(iv_skew, 5)"]:
            self.assertIsInstance(engine.evaluate_expression(expr, fields), pd.DataFrame, expr)
            self.assertTrue(assistant.validate(expr))
        self.assertIn("fut_oi", assistant.field_docs())
        self.assertTrue(assistant.field_docs()["fut_oi"])

    def test_cache_is_incremental(self):
        fake, window = FakeDhan(), ("2026-01-05", "2026-01-16")
        ds._dhan_cached("intraday", "AAA", *window, lambda a, b: ds._fetch_intraday(fake, {"equity_id": 11}, a, b))
        first = len(fake.calls)
        ds._dhan_cached("intraday", "AAA", *window, lambda a, b: ds._fetch_intraday(fake, {"equity_id": 11}, a, b))
        self.assertEqual(len(fake.calls), first)                         # fully cached: no API calls
        out = ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-23",
                              lambda a, b: ds._fetch_intraday(fake, {"equity_id": 11}, a, b))
        self.assertEqual(fake.calls[first][2], "2026-01-16")             # only the missing tail is requested
        self.assertEqual(len(out), 15)

    def test_failed_dataset_is_skipped(self):
        class Broken(FakeDhan):
            def rolling_option(self, *a):
                raise RuntimeError("boom")
        with patch.object(ds, "DhanClient", return_value=Broken()):
            fields = ds.build_fields(self.ohlcv, ["AAA", "BBB"], include_external_scores=False)
        self.assertIn("vwap", fields)
        self.assertTrue(fields["atm_iv"].isna().all().all())        # advertised, so it exists, but empty

    def test_rejected_token_falls_back_to_yahoo_for_price_fields(self):
        class Denied(FakeDhan):
            def intraday(self, *a):
                raise PermissionError("expired")
        fake = Denied()
        with patch.object(ds, "DhanClient", return_value=fake):
            fields = ds.build_fields(self.ohlcv, ["AAA", "BBB"], include_external_scores=False)
        o = self.ohlcv
        pd.testing.assert_frame_equal(fields["vwap"], (o["high"] + o["low"] + o["close"]) / 3)
        pd.testing.assert_frame_equal(fields["intraday_close"], o["close"])
        self.assertTrue(fields["fut_oi"].isna().all().all())          # no Yahoo equivalent: honest NaN
        self.assertIn("momentum_20", fields)
        self.assertEqual(len(fake.calls), 0)                           # after the rejection nothing else is requested

    def test_short_gap_is_bridged_and_long_gap_falls_back_to_yahoo(self):
        ohlcv = make_ohlcv(days=14, tickers=("AAA", "BBB"))
        raw = pd.DataFrame(50.0, ohlcv["close"].index, ["AAA", "BBB"])
        raw.iloc[0, 0] = np.nan          # one missing day at the very front: nothing to bridge from
        raw.iloc[3:5, 0] = np.nan        # two days: bridged
        raw.iloc[8:11, 0] = np.nan       # three days: Yahoo
        raw.iloc[7:, 1] = np.nan         # trailing outage of 7 days: Yahoo
        out = ds.complete_dhan_fields({"dhan_close": raw}, ohlcv)["dhan_close"]
        close = ohlcv["close"]
        self.assertTrue(np.isnan(out["AAA"].iloc[0]))
        self.assertTrue((out["AAA"].iloc[3:5] == 50.0).all())
        pd.testing.assert_series_equal(out["AAA"].iloc[8:11], close["AAA"].iloc[8:11])
        self.assertTrue((out["AAA"].iloc[[1, 2, 5, 6, 7, 11, 12, 13]] == 50.0).all())
        self.assertTrue((out["BBB"].iloc[:7] == 50.0).all())
        pd.testing.assert_series_equal(out["BBB"].iloc[7:], close["BBB"].iloc[7:])

    def test_trailing_one_day_lag_is_bridged(self):
        ohlcv = make_ohlcv(days=10, tickers=("AAA",))
        raw = pd.DataFrame(50.0, ohlcv["close"].index, ["AAA"])
        raw.iloc[-1, 0] = np.nan         # today's bar not published yet
        out = ds.complete_dhan_fields({"fut_oi": raw}, ohlcv)["fut_oi"]
        self.assertEqual(out["AAA"].iloc[-1], 50.0)

    def test_cached_rows_survive_a_download_failure_and_missing_days_are_retried(self):
        fake, info = FakeDhan(), {"equity_id": 11}
        fetch = lambda a, b: ds._fetch_intraday(fake, info, a, b)

        def down(a, b):
            raise RuntimeError("down")
        ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-09", fetch)
        self.assertEqual(len(ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-14", down)), 5)
        self.assertEqual(len(ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-14", fetch)), 8)
        self.assertEqual(fake.calls[-1][2], "2026-01-09")             # retried from the last day with data

    def test_rolling_window_costs_one_small_request(self):
        fake, info = FakeDhan(), {"equity_id": 11}
        fetch = lambda a, b: ds._fetch_intraday(fake, info, a, b)
        ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-16", fetch)
        before = len(fake.calls)
        out = ds._dhan_cached("intraday", "AAA", "2026-01-06", "2026-01-19", fetch)   # front day dropped, a day added
        self.assertEqual(len(fake.calls) - before, 1)
        self.assertEqual((out.index.min(), out.index.max()), (pd.Timestamp("2026-01-06"), pd.Timestamp("2026-01-19")))


class CatalogTest(unittest.TestCase):
    def test_dhan_fields_are_not_advertised_without_credentials(self):
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}), patch.dict(ds._DHAN_OVERRIDE, clear=True):
            fields = engine.describe_interface()["fields"]
        self.assertEqual(fields["native_ohlcv"], ds.NATIVE_FIELDS)
        self.assertEqual(fields["engineered"], ds.ENGINEERED_FIELDS)
        with self.assertRaises(ValueError):
            with patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}):
                assistant.validate("rank(vwap_dev)")

    def test_datasets_env_narrows_the_catalog(self):
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "c", "DHAN_ACCESS_TOKEN": "t", "DHAN_DATASETS": "futures"}):
            catalog = ds.field_catalog()
        self.assertIn("fut_basis", catalog["engineered"])
        self.assertNotIn("vwap", catalog["native"])
        self.assertNotIn("atm_iv", catalog["engineered"])

    def test_engine_and_data_source_share_one_config(self):
        self.assertIs(engine.CONFIG, ds.CONFIG)
        self.assertIn("execution", ds.CONFIG)


class EndToEndTest(unittest.TestCase):
    def test_backtest_with_constant_if_else_runs_through_get_data(self):
        ohlcv = make_ohlcv(days=260, tickers=tuple("ABCDEFGH"))
        mask = ohlcv["close"].notna()
        meta = {"name": "NIFTY50", "point_in_time": False, "survivorship_bias_risk": True}
        bench = ohlcv["close"].mean(axis=1)
        result = engine.run_backtest(
            "if_else(gt(close, sma_20), rank(momentum_5), -1)", "NIFTY50", "2026-06-01", "2026-12-31",
            ohlcv=ohlcv, universe_mask_and_meta=(mask, meta), benchmark_price=bench,
            include_external_scores=False, _skip_tracker=True)
        self.assertGreater(result.net_returns.notna().sum(), 50)

    def test_get_data_uses_supplied_pieces_without_fetching(self):
        ohlcv = make_ohlcv(days=30)
        mask = ohlcv["close"].notna()
        bench = ohlcv["close"].mean(axis=1)
        with patch.object(ds, "get_ohlcv", side_effect=AssertionError("must not fetch")), \
             patch.object(ds, "fetch_benchmark", side_effect=AssertionError("must not fetch")):
            data = ds.get_data("NIFTY50", "2026-01-05", "2026-02-13", ohlcv=ohlcv, benchmark=bench,
                               universe_mask_and_meta=(mask, {}), include_external_scores=False)
        self.assertEqual(data["tickers"], ["AAA", "BBB", "CCC"])
        pd.testing.assert_series_equal(data["benchmark"], bench)
        self.assertIn("momentum_20", data["fields"])


def dhan_status(yahoo, problem=None, last="2026-12-03"):
    return {"dhan": {"problem": problem, "yahoo": yahoo, "last_date": last, "n_tickers": 50}}


def yahoo_entry(field, first, last, tickers=50):
    return {"field": field, "first": first, "last": last, "tickers": tickers}


class DataNoticeTest(unittest.TestCase):
    def test_no_notice_when_dhan_not_configured_or_nothing_fell_back(self):
        self.assertEqual(ds.data_notices({}, "rank(vwap)", "2026-01-01", "2026-12-03"), [])
        self.assertEqual(ds.data_notices(dhan_status([]), "rank(vwap)", "2026-01-01", "2026-12-03"), [])

    def test_ongoing_outage_says_dhan_is_not_connected_and_names_yf(self):
        status = dhan_status([yahoo_entry("vwap", "2026-11-28", "2026-12-03")], problem="Dhan rejected the credentials (HTTP 401).")
        (msg,) = ds.data_notices(status, "rank(vwap)", "2026-01-01", "2026-12-03")
        self.assertIn("Dhan is not connected", msg)
        self.assertIn("YF is the fallback for vwap from 2026-11-28 to 2026-12-03", msg)
        self.assertIn("mismatches are possible", msg)
        self.assertNotIn("Yahoo", msg)            # the frontend would rewrite that to a generic phrase

    def test_outage_without_a_connection_problem_is_worded_as_missing_data(self):
        status = dhan_status([yahoo_entry("vwap", "2026-11-28", "2026-12-03")])
        self.assertIn("Dhan has no recent data", ds.data_notices(status, "rank(vwap)", "2026-01-01", "2026-12-03")[0])

    def test_only_fields_the_expression_uses_are_reported_including_via_engineered_fields(self):
        status = dhan_status([yahoo_entry("vwap", "2026-11-28", "2026-12-03"), yahoo_entry("intraday_close", "2026-11-28", "2026-12-03"),
                              yahoo_entry("dhan_close", "2026-11-28", "2026-12-03")])
        self.assertEqual(ds.data_notices(status, "rank(momentum_20)", "2026-01-01", "2026-12-03"), [])
        (msg,) = ds.data_notices(status, "rank(vwap_dev)", "2026-01-01", "2026-12-03")   # vwap_dev needs vwap + intraday_close
        self.assertIn("intraday_close, vwap from", msg)
        self.assertNotIn("dhan_close", msg)

    def test_history_before_dhan_starts_is_mentioned_without_saying_dhan_is_down(self):
        status = dhan_status([yahoo_entry("vwap", "2017-01-02", "2020-06-30", tickers=48)])
        (msg,) = ds.data_notices(status, "rank(vwap)", "2018-01-01", "2026-12-03")
        self.assertTrue(msg.startswith("YF supplied vwap from 2018-01-01 to 2020-06-30 (48 of 50 symbols)"))
        self.assertNotIn("not connected", msg)

    def test_fallback_outside_the_backtest_window_is_ignored(self):
        status = dhan_status([yahoo_entry("vwap", "2017-01-02", "2017-06-30")])
        self.assertEqual(ds.data_notices(status, "rank(vwap)", "2018-01-01", "2026-12-03"), [])


class DhanOutageEndToEndTest(DhanCase):
    """A rejected token reaches the run result as a warning the frontend already renders."""

    def test_warning_reaches_the_result_and_two_day_lag_stays_silent(self):
        import results

        class Denied(FakeDhan):
            def intraday(self, *a):
                raise PermissionError("Dhan rejected the credentials (HTTP 401).")
        ohlcv = make_ohlcv(days=260, tickers=tuple("ABCDEFGH"))
        mask = ohlcv["close"].notna()
        meta = {"name": "NIFTY50", "point_in_time": False, "survivorship_bias_risk": True}
        info = {t: {"equity_id": i, "tick_size": 5, "mtf_leverage": 1, "lot_size": None, "freeze_qty": None}
                for i, t in enumerate("ABCDEFGH")}

        def run(expression):
            with patch.object(ds, "resolve_dhan_instruments", return_value=info), \
                 patch.object(ds, "DhanClient", return_value=Denied()):
                return engine.run_backtest(expression, "NIFTY50", "2026-06-01", str(ohlcv["close"].index.max().date()), ohlcv=ohlcv,
                                           universe_mask_and_meta=(mask, meta), benchmark_price=ohlcv["close"].mean(axis=1),
                                           include_external_scores=False, _skip_tracker=True)
        used = run("rank(vwap_dev)")
        (notice,) = used.universe_metadata["data_notices"]
        self.assertIn("Dhan is not connected", notice)
        self.assertEqual(run("rank(momentum_20)").universe_metadata["data_notices"], [])
        config = {"data_mode": "x", "start": "2026-06-01", "end": "2026-12-31"}
        envelope = {"result": {"universe_metadata": {**used.universe_metadata, "data_assets": 8, "requested_assets": 8}}}
        self.assertIn(notice, results.adapt_result(envelope, 1.0, config)["warnings"])


class ThrottleTest(DhanCase):
    def test_a_ticker_checked_within_the_hour_is_not_requested_again(self):
        fake, info = FakeDhan(), {"equity_id": 11}
        fetch = lambda a, b: ds._fetch_intraday(fake, info, a, b)
        ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-18", fetch)      # 18th is a Sunday: last data is the 16th
        calls = len(fake.calls)
        ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-18", fetch)
        self.assertEqual(len(fake.calls), calls)
        with patch.object(ds, "DHAN_REFRESH_SECONDS", 0):
            ds._dhan_cached("intraday", "AAA", "2026-01-05", "2026-01-18", fetch)
        self.assertGreater(len(fake.calls), calls)


class FakeYahoo:
    """Stands in for yfinance: serves `series` (a close-price Series) between start and end, records calls."""

    def __init__(self, series):
        self.series, self.calls = series, []

    def download(self, ticker, start, end, **kwargs):
        self.calls.append((start, end))
        part = self.series[(self.series.index >= start) & (self.series.index < end)]
        return pd.DataFrame({"Open": part, "High": part, "Low": part, "Close": part, "Volume": 1000.0})


class YahooCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.dict(ds.CONFIG, {"cache_dir": self.tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.days = pd.bdate_range("2026-01-05", "2026-02-27")
        self.series = pd.Series(np.linspace(100, 120, len(self.days)), self.days)
        self.path = ds._cache_path(ds.to_yf_ticker("AAA"))
        old = self.series[:"2026-02-13"]                                   # cache stops two weeks short
        pd.DataFrame({"open": old, "high": old, "low": old, "close": old, "volume": 1000.0}).rename_axis("date").to_parquet(self.path)
        os.utime(self.path, (1, 1))                                       # stale: due for a refresh

    def fetch(self, fake, start="2026-01-05", end="2026-02-27"):
        with patch.object(ds, "yf", fake):
            return ds.fetch_ohlcv_single("AAA", start, end)

    def test_only_the_missing_tail_is_downloaded_and_merged(self):
        fake = FakeYahoo(self.series)
        out = self.fetch(fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0][0], "2026-02-06")                   # last cached day minus a week, not 2026-01-05
        self.assertEqual(out.index.max(), pd.Timestamp("2026-02-27"))
        self.assertEqual(len(out), len(self.days))
        self.assertTrue(out.index.is_unique)
        self.assertEqual(len(pd.read_parquet(self.path)), len(self.days))   # cache holds the merged series

    def test_changed_adjustment_forces_a_full_redownload(self):
        fake = FakeYahoo(self.series * 0.5)                                # a split/dividend rewrote history
        out = self.fetch(fake)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[1][0], "2026-01-05")
        self.assertAlmostEqual(out["close"].iloc[0], 50.0)                 # nothing stitched from the old scale

    def test_cache_checked_within_the_hour_makes_no_request(self):
        os.utime(self.path)                                               # fresh
        fake = FakeYahoo(self.series)
        out = self.fetch(fake)
        self.assertEqual(fake.calls, [])
        self.assertEqual(out.index.max(), pd.Timestamp("2026-02-13"))

    def test_nothing_newer_available_keeps_cache_and_postpones_the_next_check(self):
        fake = FakeYahoo(self.series[:"2026-02-13"])
        self.fetch(fake)
        self.assertEqual(len(fake.calls), 1)
        self.fetch(fake)
        self.assertEqual(len(fake.calls), 1)                              # mtime was refreshed


class HistoryTest(unittest.TestCase):
    def test_window_rolls_with_the_date_it_is_asked_for(self):
        self.assertEqual(ds.history_window("2026-12-05"), ("2016-12-05", "2026-12-05"))
        self.assertEqual(ds.history_window("2027-01-04"), ("2017-01-04", "2027-01-04"))
        start, end = ds.history_window()
        self.assertEqual(end, pd.Timestamp.today().strftime("%Y-%m-%d"))

    def test_report_flags_gaps_and_symbols_without_data(self):
        ohlcv = make_ohlcv(days=30, tickers=("AAA", "BBB", "CCC", "DDD"))
        close = ohlcv["close"].copy()
        close.iloc[10:13, 1] = np.nan          # BBB misses three sessions mid-history
        close["CCC"] = np.nan                  # CCC has nothing
        close.iloc[:5, 3] = np.nan             # DDD starts late: not a gap
        report = ds.history_report({"close": close}, {}, "2026-01-05", str(close.index[-1].date()))
        self.assertEqual(report["symbols_with_gaps"], {"BBB": 3})
        self.assertEqual(report["symbols_without_data"], ["CCC"])
        self.assertTrue(report["current"])
        self.assertEqual((report["first"], report["last"]), (str(close.index[0].date()), str(close.index[-1].date())))

    def test_report_says_when_history_is_not_current(self):
        close = make_ohlcv(days=30)["close"]
        report = ds.history_report({"close": close}, {}, "2026-01-05", str((close.index[-1] + pd.Timedelta(days=20)).date()))
        self.assertFalse(report["current"])

    def test_refresh_history_uses_the_rolling_window_and_reports(self):
        ohlcv = make_ohlcv(days=30)
        with patch.object(ds, "get_universe_tickers", return_value=["AAA", "BBB", "CCC"]), \
             patch.object(ds, "get_ohlcv", return_value=ohlcv) as get, \
             patch.object(ds, "fetch_benchmark", return_value=None), \
             patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}), patch.dict(ds._DHAN_OVERRIDE, clear=True):
            report = ds.refresh_history("NIFTY50")
        self.assertEqual(get.call_args.args[1:3], ds.history_window())
        self.assertIsNone(report["dhan"])
        self.assertEqual(report["symbols"], 3)


class SingleSourceTest(unittest.TestCase):
    def test_field_helpers_are_the_catalog_and_the_assistant_uses_them(self):
        catalog = ds.field_catalog()
        self.assertEqual(ds.field_names(), catalog["native"] + catalog["engineered"])
        self.assertEqual(list(ds.field_docs()), ds.field_names())
        self.assertTrue(all(ds.field_docs().values()))                     # every field has a description for Gemini
        self.assertIs(assistant.field_docs, ds.field_docs)
        self.assertIs(assistant.field_names, ds.field_names)

    def test_market_info_names_dhan_only_when_configured(self):
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}), patch.dict(ds._DHAN_OVERRIDE, clear=True):
            self.assertEqual(ds.market_info("NIFTY50")["source"], "Yahoo Finance")
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "c", "DHAN_ACCESS_TOKEN": "t"}):
            self.assertEqual(ds.market_info("NIFTY50")["source"], "Dhan + Yahoo Finance")

    def test_only_the_data_layer_talks_to_providers(self):
        import pathlib
        backend = pathlib.Path(ds.__file__).parent
        for name in ("alpha_engine.py", "app.py", "runs.py", "assistant.py", "assistant_jobs.py", "results.py",
                     "market_policy.py", "gemini_provider.py"):
            text = (backend / name).read_text()
            for forbidden in ("import yfinance", "yf.download", "api.dhan.co", "read_parquet", "data_cache"):
                self.assertNotIn(forbidden, text, f"{name} reaches into a data provider: {forbidden}")


class AppEndpointTest(unittest.TestCase):
    def test_health_and_meta_come_from_the_data_layer(self):
        os.environ.setdefault("BACKTEST_STORAGE_DIR", tempfile.mkdtemp())
        import app as web
        client = web.app.test_client()
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "c", "DHAN_ACCESS_TOKEN": "t"}):
            health, meta = client.get("/api/health").get_json(), client.get("/api/meta").get_json()
        self.assertTrue(health["dhan_configured"])
        self.assertEqual(health["market"]["source"], "Dhan + Yahoo Finance")
        self.assertIn("vwap", meta["fields"]["native"])
        self.assertIn("fut_basis", meta["fields"]["engineered"])
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}), patch.dict(ds._DHAN_OVERRIDE, clear=True):
            plain = client.get("/api/meta").get_json()
        self.assertEqual(plain["fields"]["native"], ds.NATIVE_FIELDS)


if __name__ == "__main__":
    unittest.main()
