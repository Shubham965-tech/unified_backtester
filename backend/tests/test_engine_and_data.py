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

    def test_retries_transport_errors_and_honors_retry_after(self):
        replies = [httpx.ReadTimeout("timeout"), httpx.Response(429, headers={"Retry-After": "4"}),
                   httpx.Response(200, json={})]

        def handler(_request):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with patch.object(ds.time, "sleep") as sleep:
            self.assertTrue(self.client(handler).daily(11, "NSE_EQ", "EQUITY", "a", "b").empty)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.5, 4, .35])

    def test_long_retry_after_and_malformed_json_return_stable_errors(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(429, headers={"Retry-After": "120"}, text="upstream details")

        with patch.object(ds.time, "sleep"), self.assertRaisesRegex(ds.DhanUnavailable, "HTTP 429"):
            self.client(handler).daily(11, "NSE_EQ", "EQUITY", "a", "b")
        self.assertEqual(len(requests), 1)
        with patch.object(ds.time, "sleep"), self.assertRaisesRegex(ds.DhanResponseError, "invalid historical data"):
            self.client(lambda _: httpx.Response(200, text="broken JSON")).daily(11, "NSE_EQ", "EQUITY", "a", "b")

    def test_no_data_response_is_empty_for_prelisting_ranges(self):
        reply = httpx.Response(400, json={"errorCode": "DH-907", "errorType": "Data_Error",
                                         "errorMessage": "System is unable to fetch data due to incorrect parameters or no data present"})
        frame = self.client(lambda _request: reply).daily(11, "NSE_EQ", "EQUITY", "2016-01-01", "2016-02-01")
        self.assertTrue(frame.empty)


class ProfnittCredentialsTest(unittest.TestCase):
    settings = ("https://tokens.example.com/api/token", "project-api-key")

    def setUp(self):
        patches = (
            patch.dict(ds._PROFNITT_CACHE, clear=True),
            patch.object(ds.time, "time", return_value=pd.Timestamp("2026-01-05T01:00:00Z").timestamp()),
            patch.object(ds.time, "sleep"),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def token(client_id, access_token, expiry="2026-01-06T01:00:00Z"):
        return httpx.Response(200, json={"clientId": client_id, "accessToken": access_token, "expiresAt": expiry})

    def test_market_client_refreshes_on_401_and_reuses_new_credentials(self):
        chart_calls = []

        def chart(request):
            chart_calls.append((request.headers["client-id"], request.headers["access-token"]))
            self.assertNotIn("x-api-key", request.headers)
            return httpx.Response(401 if len(chart_calls) == 1 else 200, json={})

        env = dict(zip(("PROFNITT_TOKEN_URL", "PROFNITT_API_KEY"), self.settings))
        client_class = ds.DhanClient
        with patch.dict(os.environ, env), patch.object(ds, "DhanClient",
                  side_effect=lambda **kwargs: client_class(**kwargs, transport=httpx.MockTransport(chart))), \
             patch.object(ds.httpx, "get", side_effect=[self.token("one", "old"), self.token("two", "new")]) as fetch:
            self.assertTrue(ds.dhan_enabled())
            fetch.assert_not_called()
            with ds._dhan_client() as client:
                client.daily(11, "NSE_EQ", "EQUITY", "2026-01-05", "2026-01-06")
            with ds._dhan_client() as client:
                client.daily(13, "IDX_I", "INDEX", "2026-01-05", "2026-01-06")
        self.assertEqual(chart_calls, [("one", "old"), ("two", "new"), ("two", "new")])
        self.assertEqual(fetch.call_count, 2)
        for call in fetch.call_args_list:
            self.assertEqual(str(call.args[0]), self.settings[0])
            self.assertEqual(call.kwargs["headers"]["x-api-key"], self.settings[1])
            self.assertFalse(call.kwargs["follow_redirects"])

    def test_token_service_retries_503_and_refreshes_before_expiry(self):
        with patch.object(ds.httpx, "get", side_effect=[
            httpx.Response(503, headers={"Retry-After": "8"}), self.token("one", "old"),
            self.token("two", "new", expiry="2026-01-07T01:00:00Z"),
        ]) as fetch:
            self.assertEqual(ds._profnitt_credentials(self.settings), ("one", "old"))
            self.assertEqual(ds._profnitt_credentials(self.settings), ("one", "old"))
            self.assertEqual(fetch.call_count, 2)
            ds.time.sleep.assert_called_once_with(8)
            ds.time.time.return_value = pd.Timestamp("2026-01-06T00:59:30Z").timestamp()
            self.assertEqual(ds._profnitt_credentials(self.settings), ("two", "new"))
            self.assertEqual(fetch.call_count, 3)

    def test_token_service_does_not_cache_expired_credentials(self):
        with patch.object(ds.httpx, "get", return_value=self.token("one", "old", expiry="2026-01-04T01:00:00Z")):
            with self.assertRaisesRegex(ds.DhanUnavailable, "expired credentials"):
                ds._profnitt_credentials(self.settings)
        self.assertEqual(ds._PROFNITT_CACHE, {})

    def test_partial_managed_configuration_cannot_fall_back_to_direct_credentials(self):
        with patch.dict(os.environ, {"PROFNITT_TOKEN_URL": "", "PROFNITT_API_KEY": "project-api-key",
                                     "DHAN_CLIENT_ID": "legacy-id", "DHAN_ACCESS_TOKEN": "legacy-token"}):
            self.assertFalse(ds.dhan_enabled())
            with self.assertRaisesRegex(ds.DhanUnavailable, "Configure both"):
                with ds._dhan_client():
                    self.fail("partial configuration unexpectedly opened a client")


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
    {"EXCH_ID": "NSE", "SEGMENT": "I", "SECURITY_ID": 201, "INSTRUMENT": "INDEX", "DISPLAY_NAME": "Nifty 50"},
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

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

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
        base = {"NSE_EQ": 100.0, "NSE_FNO": 101.0 + expiry_code, "IDX_I": 20_000.0}[seg]
        raw = {"timestamp": [epoch(x) for x in d],
               **{field: (base + n).tolist() for field in ("open", "high", "low", "close")},
               "volume": [1000] * len(d)}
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
        self.assertAlmostEqual(fields["fut_basis"]["AAA"].iloc[0], 101 / self.ohlcv["close"]["AAA"].iloc[0] - 1)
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

    def test_rejected_optional_download_leaves_only_daily_data_and_cached_values(self):
        class Denied(FakeDhan):
            def intraday(self, *a):
                raise PermissionError("expired")

        fake = Denied()
        with patch.object(ds, "DhanClient", return_value=fake):
            fields = ds.build_fields(self.ohlcv, ["AAA", "BBB"], include_external_scores=False)
        self.assertTrue(fields["vwap"].isna().all().all())
        self.assertTrue(fields["intraday_close"].isna().all().all())
        self.assertTrue(fields["fut_oi"].isna().all().all())
        pd.testing.assert_frame_equal(engine.evaluate_expression("dhan_close", fields), self.ohlcv["close"])
        self.assertIn("momentum_20", fields)
        self.assertEqual(fake.calls, [])

    def test_only_datasets_required_by_the_expression_are_loaded(self):
        fake = FakeDhan()
        with patch.object(ds, "DhanClient", return_value=fake):
            core = ds.build_fields(self.ohlcv, ["AAA", "BBB"], expression="rank(momentum_20)")
            self.assertIn("momentum_20", core)
            self.assertEqual(fake.calls, [])
            subset = ds.build_fields(self.ohlcv, ["AAA", "BBB"], expression="rank(vwap_dev)")
        self.assertIn("vwap_dev", subset)
        self.assertTrue(fake.calls)
        self.assertTrue(all(call[0] == "intraday" for call in fake.calls))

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


class DataNoticeTest(DhanCase):
    def test_only_gaps_intersecting_expression_fields_and_run_dates_are_reported(self):
        dates = self.ohlcv["close"].index
        fake = FakeDhan()
        bars = pd.DataFrame({"vwap": 100.0, "intraday_close": 101.0}, index=dates[:-1])
        with patch.object(ds, "DhanClient", return_value=fake), \
             patch.dict(ds._DHAN_FETCHERS, {"intraday": lambda *_args: bars}):
            status = {}
            fields = ds.build_fields(self.ohlcv, ["AAA", "BBB"], status=status, expression="rank(vwap_dev)")
        start, end = dates[0].date().isoformat(), dates[-1].date().isoformat()
        self.assertEqual(ds.data_notices(status, "rank(momentum_20)", start, end), [])
        self.assertEqual(ds.data_notices(status, "rank(vwap_dev)", start, dates[-2].date().isoformat()), [])
        (notice,) = ds.data_notices(status, "rank(vwap_dev)", start, end)
        self.assertIn("intraday_close, vwap", notice)
        self.assertIn(end, notice)
        self.assertTrue(fields["vwap"].iloc[-1].isna().all())

    def test_optional_outage_causes_actionable_error_only_for_dependent_signals(self):
        class Denied(FakeDhan):
            def intraday(self, *a):
                raise PermissionError("Dhan rejected the credentials (HTTP 401).")

        ohlcv = make_ohlcv(days=50, tickers=("AAA", "BBB"))
        meta = {"name": "NIFTY50", "point_in_time": False, "survivorship_bias_risk": True}
        with patch.object(ds, "DhanClient", return_value=Denied()):
            args = {"ohlcv": ohlcv, "universe_mask_and_meta": (ohlcv["close"].notna(), meta),
                    "benchmark_price": ohlcv["close"]["AAA"], "_skip_tracker": True}
            with self.assertRaisesRegex(ValueError, "Dhan rejected the credentials"):
                engine.run_backtest("rank(vwap_dev)", "NIFTY50", "2026-01-05", "2026-03-10", **args)
            result = engine.run_backtest("rank(momentum_20)", "NIFTY50", "2026-01-05", "2026-03-10", **args)
        self.assertEqual(result.universe_metadata["data_notices"], [])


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


class DhanDailyTest(DhanCase):
    def test_equity_and_index_daily_calls_use_separate_cache_keys(self):
        fake = FakeDhan()
        with patch.object(ds, "DhanClient", return_value=fake):
            equities = ds.get_ohlcv(["AAA", "ZZZ"], "2026-01-05", "2026-01-06")
            benchmark = ds.fetch_benchmark("NIFTY50", equities["close"].index)
            cached = ds.get_ohlcv(["AAA"], "2026-01-05", "2026-01-06")
        self.assertEqual(fake.calls, [
            ("daily", 11, "NSE_EQ", 0, "2026-01-05", "2026-01-07"),
            ("daily", 201, "IDX_I", 0, "2026-01-05", "2026-01-07"),
        ])
        self.assertTrue(equities["close"]["ZZZ"].isna().all())
        pd.testing.assert_series_equal(cached["close"]["AAA"], equities["close"]["AAA"])
        self.assertEqual(benchmark.to_list(), [20_000.0, 20_001.0])

    def test_one_day_same_day_refresh_and_wider_cached_tail(self):
        fake = FakeDhan()
        with patch.object(ds, "DhanClient", return_value=fake):
            short = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-05")
            tail = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-09")
            refreshed = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-05", force_refresh=True)
            whole = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-09")
        self.assertEqual(len(short), 1)
        self.assertEqual(len(refreshed), 1)
        self.assertEqual(len(fake.calls), 3)
        pd.testing.assert_frame_equal(whole, tail)

    def test_older_nonoverlapping_request_backfills_up_to_the_cache_start(self):
        fake = FakeDhan()
        with patch.object(ds, "DhanClient", return_value=fake):
            ds.fetch_ohlcv_single("AAA", "2026-02-02", "2026-02-06")
            older = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-09")
            complete = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-02-06")
        self.assertEqual(len(older), 5)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(list(complete.index), list(pd.bdate_range("2026-01-05", "2026-02-06")))

    def test_corrupt_daily_cache_is_rebuilt_and_failed_write_preserves_previous_snapshot(self):
        from pathlib import Path

        fake = FakeDhan()
        parquet, _ = ds._dhan_cache_paths("daily", "NSE_EQ_11")
        Path(parquet).write_bytes(b"incomplete parquet")
        with patch.object(ds, "DhanClient", return_value=fake):
            original = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-09")
            with patch.object(ds.os, "replace", side_effect=OSError("disk unavailable")):
                extended = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-12")
            cached = ds.fetch_ohlcv_single("AAA", "2026-01-05", "2026-01-09")
        self.assertEqual(len(extended), len(original) + 1)
        self.assertEqual(len(fake.calls), 2)
        pd.testing.assert_frame_equal(cached, original)

    def test_required_data_rejects_an_expired_token_without_retrying_other_symbols(self):
        class Denied(FakeDhan):
            def daily(self, *args):
                self.calls.append(args)
                raise PermissionError("Dhan rejected the credentials.")

        fake = Denied()
        with patch.object(ds, "DhanClient", return_value=fake):
            with self.assertRaisesRegex(PermissionError, "Dhan rejected"):
                ds.get_ohlcv(["AAA", "BBB"], "2026-01-05", "2026-01-07")
        self.assertEqual(len(fake.calls), 1)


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

    def test_market_info_identifies_dhan(self):
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}), patch.dict(ds._DHAN_OVERRIDE, clear=True):
            self.assertEqual(ds.market_info("NIFTY50")["source"], "Dhan")
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "c", "DHAN_ACCESS_TOKEN": "t"}):
            self.assertEqual(ds.market_info("NIFTY50")["source"], "Dhan")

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
        self.assertTrue(health["market_data_configured"])
        self.assertEqual(health["market"]["source"], "Market data provider")
        self.assertEqual(meta["market"]["source"], "Market data provider")
        self.assertNotIn("dhan_close", meta["fields"]["native"])
        self.assertIn("vwap", meta["fields"]["native"])
        self.assertIn("fut_basis", meta["fields"]["engineered"])
        with patch.dict(os.environ, {"DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": ""}), patch.dict(ds._DHAN_OVERRIDE, clear=True):
            plain = client.get("/api/meta").get_json()
            response = client.post("/api/runs", json={"expression": "rank(close)", "start": "2025-01-02", "end": "2025-01-31"})
        self.assertEqual(plain["fields"]["native"], ds.NATIVE_FIELDS)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["error"]["type"], "MarketDataNotConfigured")

    def test_public_run_and_legacy_formula_use_neutral_provider_labels(self):
        import app as web
        client = web.app.test_client()
        stored = {
            "id": "exp-legacy", "status": "error", "stage": "Loading Dhan daily prices",
            "config": {"expression": "rank(dhan_close)", "data_source": "Dhan"},
            "error": {"type": "DhanUnavailable", "message": "Dhan's instrument master could not be loaded from images.dhan.co."},
        }
        with patch.object(web.runs, "get", return_value=stored):
            response = client.get("/api/runs/exp-legacy")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"dhan", response.data.lower())
        self.assertEqual(response.get_json()["config"]["expression"], "rank(close)")
        self.assertEqual(response.get_json()["error"]["type"], "MarketDataUnavailable")
        self.assertEqual(stored["config"]["data_source"], "Dhan")
        checked = client.post("/api/expressions/validate", json={"expression": "rank(dhan_close)"})
        self.assertEqual(checked.status_code, 200)
        self.assertEqual(checked.get_json()["fields"], ["close"])


if __name__ == "__main__":
    unittest.main()
