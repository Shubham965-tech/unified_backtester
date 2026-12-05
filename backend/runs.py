"""Durable local, single-worker backtest queue."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import sqlite3
from threading import Event, Lock, Thread
from time import perf_counter
from uuid import uuid4

import alpha_engine as engine
import data_source
from results import adapt_result
from market_policy import DATA_MODE, UNIVERSE, is_live_nifty50

ACTIVE = ("queued", "running", "cancelling")
MARKET_WHERE = "json_extract(config, '$.data_mode') = ? AND json_extract(config, '$.universe') = ?"
MARKET = (DATA_MODE, UNIVERSE)
log = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class QueueFull(Exception):
    pass


class Cancelled(Exception):
    pass


def decode(row):
    if row is None:
        return None
    item = dict(row)
    for key in ("config", "summary", "error", "result"):
        if item.get(key):
            item[key] = json.loads(item[key])
    return item


class Runs:
    def __init__(self, path):
        self.path = path
        self.wake = Event()
        self.lock = Lock()
        self.thread = None

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            with self.db() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS runs (
                      id TEXT PRIMARY KEY, config TEXT NOT NULL, status TEXT NOT NULL,
                      created_at TEXT NOT NULL, stage TEXT, result TEXT, summary TEXT, error TEXT
                    );
                    CREATE INDEX IF NOT EXISTS runs_status_date ON runs(status, created_at);
                """)
                db.execute(f"UPDATE runs SET status='error', stage=NULL, error=? WHERE status='running' AND {MARKET_WHERE}",
                           (json.dumps({"type": "Interrupted", "message": "The server stopped during this run."}), *MARKET))
                db.execute(f"UPDATE runs SET status='cancelled', stage=NULL WHERE status='cancelling' AND {MARKET_WHERE}", MARKET)
            self.thread = Thread(target=self.work, daemon=True, name="backtest-queue")
            self.thread.start()

    def submit(self, config):
        if not is_live_nifty50(config):
            raise ValueError("Runs require Yahoo Finance data and the NIFTY 50 universe.")
        run_id = "exp-" + uuid4().hex
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            outstanding = db.execute(
                f"SELECT count(*) FROM runs WHERE status IN ('queued','running','cancelling') AND {MARKET_WHERE}", MARKET,
            ).fetchone()[0]
            if outstanding >= 8:
                raise QueueFull("The run queue is full. Try again after a run finishes.")
            db.execute("INSERT INTO runs (id, config, status, created_at) VALUES (?, ?, 'queued', ?)",
                       (run_id, json.dumps(config, allow_nan=False), now()))
        self.wake.set()
        return self.get(run_id)

    def get(self, run_id):
        with self.db() as db:
            return decode(db.execute(f"SELECT * FROM runs WHERE id=? AND {MARKET_WHERE}", (run_id, *MARKET)).fetchone())

    def list(self, limit, offset=0, query=""):
        with self.db() as db:
            condition = (
                f"{MARKET_WHERE} AND instr(lower(id || ' ' || coalesce(json_extract(config, '$.name'), '') "
                "|| ' ' || json_extract(config, '$.expression')), lower(?)) > 0"
            )
            rows = db.execute(
                f"SELECT id, config, status, created_at, stage, summary, error FROM runs "
                f"WHERE {condition} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (*MARKET, query, limit, offset),
            ).fetchall()
            total = db.execute(f"SELECT count(*) FROM runs WHERE {condition}", (*MARKET, query)).fetchone()[0]
        return {"items": [decode(row) for row in rows], "total": total}

    def cancel(self, run_id):
        with self.db() as db:
            db.execute(f"UPDATE runs SET status='cancelled', stage=NULL WHERE id=? AND status='queued' AND {MARKET_WHERE}",
                       (run_id, *MARKET))
            db.execute(f"UPDATE runs SET status='cancelling', stage='Cancellation requested' "
                       f"WHERE id=? AND status='running' AND {MARKET_WHERE}", (run_id, *MARKET))
        return self.get(run_id)

    def claim(self):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                f"SELECT id, config FROM runs WHERE status='queued' AND {MARKET_WHERE} ORDER BY created_at, rowid LIMIT 1",
                MARKET,
            ).fetchone()
            if row:
                db.execute("UPDATE runs SET status='running', stage='Preparing inputs' WHERE id=?", (row["id"],))
        return decode(row)

    def progress(self, run_id, stage):
        with self.db() as db:
            if not db.execute("UPDATE runs SET stage=? WHERE id=? AND status='running'", (stage, run_id)).rowcount:
                raise Cancelled()

    def finish(self, run_id, result=None, error=None):
        with self.db() as db:
            db.execute("UPDATE runs SET status='cancelled', stage=NULL WHERE id=? AND status='cancelling'", (run_id,))
            db.execute(
                """UPDATE runs SET status=?, stage=NULL, result=?, summary=?, error=?
                   WHERE id=? AND status='running'""",
                ("success" if result is not None else "error",
                 json.dumps(result, allow_nan=False) if result is not None else None,
                 json.dumps(result["summary"], allow_nan=False) if result is not None else None,
                 json.dumps(error) if error else None, run_id),
            )

    def execute(self, run):
        run_id, config = run["id"], run["config"]
        payload = {key: value for key, value in config.items() if key not in ("name", "data_mode")}
        try:
            started = perf_counter()
            envelope = engine.run_backtest_api(
                payload, _experiment_id=run_id, _record_tracker=False, _include_external_scores=False,
                _progress=lambda stage: self.progress(run_id, stage),
            )
            if envelope["status"] == "success":
                self.progress(run_id, "Saving results")
                self.finish(run_id, result=adapt_result(envelope, perf_counter() - started, config))
            else:
                error = envelope["error"]
                for directory in data_source.data_dirs():
                    error["message"] = error["message"].replace(directory, "backend/" + directory.rsplit("/", 1)[-1])
                self.finish(run_id, error=error)
        except Cancelled:
            self.finish(run_id, error={"type": "Cancelled", "message": "Run cancelled."})
        except Exception:
            log.exception("Could not complete run %s", run_id)
            self.finish(run_id, error={"type": "InternalError", "message": "The run could not be saved. Check the server log."})

    def work(self):
        while True:
            self.wake.clear()
            try:
                row = self.claim()
                if row:
                    self.execute(row)
                    continue
            except sqlite3.Error:
                log.exception("Could not access run storage")
            self.wake.wait(timeout=1)
