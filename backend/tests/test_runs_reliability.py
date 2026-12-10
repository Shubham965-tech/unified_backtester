from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from market_policy import DATA_MODE, UNIVERSE
from runs import Cancelled, LEASE_SECONDS, RunConflict, Runs


class RunReliabilityTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "runs.sqlite3"
        self.config = {"data_mode": DATA_MODE, "universe": UNIVERSE, "expression": "rank(close)"}

    def store(self):
        store = Runs(self.path)
        with patch.object(store, "work"):
            store.start()
            store.thread.join()
        return store

    def test_starting_another_worker_preserves_the_active_run(self):
        first = self.store()
        active = first.submit(self.config)
        waiting = first.submit(self.config)
        self.assertEqual(first.claim()["id"], active["id"])

        second = self.store()
        self.assertEqual(second.get(active["id"])["status"], "running")
        self.assertIsNone(second.claim())

        first.finish(active["id"], result={"summary": {"sharpe": 1.2}})
        self.assertEqual(second.get(active["id"])["status"], "success")
        self.assertEqual(second.claim()["id"], waiting["id"])

    def test_heartbeat_keeps_ownership_and_expired_worker_cannot_save(self):
        first, second = self.store(), self.store()
        active, waiting = first.submit(self.config), first.submit(self.config)
        with patch("runs.time", return_value=100) as clock:
            first.claim()
            clock.return_value += LEASE_SECONDS - 1
            first.heartbeat(active["id"], Mock(**{"wait.side_effect": [False, True]}))
            clock.return_value = 100 + LEASE_SECONDS + 1
            self.assertIsNone(second.claim())
            clock.return_value += LEASE_SECONDS
            with self.assertRaises(Cancelled):
                first.progress(active["id"], "Saving")
            self.assertEqual(second.claim()["id"], waiting["id"])
            first.finish(active["id"], result={"summary": {}})
        run = second.get(active["id"])
        self.assertEqual(run["status"], "error")
        self.assertEqual(run["error"]["type"], "Interrupted")
        self.assertIsNone(run["result"])

    def test_expired_cancellation_does_not_block_the_queue(self):
        first, second = self.store(), self.store()
        run = first.submit(self.config)
        with patch("runs.time", return_value=100) as clock:
            first.claim()
            self.assertEqual(second.cancel(run["id"])["status"], "cancelling")
            self.assertIsNone(second.claim())
            clock.return_value += LEASE_SECONDS
            self.assertIsNone(second.claim())
        self.assertEqual(second.get(run["id"])["status"], "cancelled")

    def test_concurrent_retries_return_one_run_and_conflicting_reuse_is_rejected(self):
        first, second = self.store(), self.store()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(first.submit, self.config, "same-request")
            b = pool.submit(second.submit, self.config, "same-request")
        self.assertEqual(a.result()["id"], b.result()["id"])
        self.assertEqual(first.list(10)["total"], 1)
        self.assertNotIn("request_key", a.result())
        with self.assertRaises(RunConflict):
            second.submit({**self.config, "name": "Different"}, "same-request")

    def test_legacy_database_is_migrated_before_recovering_abandoned_runs(self):
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE runs (id TEXT PRIMARY KEY, config TEXT, status TEXT, created_at TEXT,
                          stage TEXT, result TEXT, summary TEXT, error TEXT)""")
            db.execute("INSERT INTO runs (id, config, status, created_at) VALUES (?, ?, 'running', '2026-01-01')",
                       ("old-run", '{"universe":"NIFTY50","data_mode":"live-provider","expression":"rank(close)"}'))
        store = self.store()
        queued = store.submit(self.config, "migrated-request")
        self.assertEqual(store.claim()["id"], queued["id"])
        self.assertEqual(store.get("old-run")["error"]["type"], "Interrupted")

    def test_http_submission_reuses_key_and_reports_conflicts(self):
        import app as web

        store = self.store()
        client = web.app.test_client()
        payload = {**self.config, "start": "2025-01-02", "end": "2025-01-31"}
        headers = {"Idempotency-Key": "momentum-request"}
        with patch.object(web, "runs", store), patch.object(store, "start"), \
             patch.object(web.data_source, "dhan_enabled", return_value=True):
            first = client.post("/api/runs", json=payload, headers=headers)
            retry = client.post("/api/runs", json=payload, headers=headers)
            conflict = client.post("/api/runs", json={**payload, "name": "Changed"}, headers=headers)
        self.assertEqual(first.status_code, 202)
        self.assertEqual(retry.headers["Location"], first.headers["Location"])
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.get_json()["error"]["type"], "IdempotencyConflict")
