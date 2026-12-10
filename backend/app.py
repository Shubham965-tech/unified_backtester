"""HTTP API and local dashboard."""

import os
import re
import sqlite3
from pathlib import Path
from threading import BoundedSemaphore
from time import sleep

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS

import alpha_engine as engine
import data_source
import assistant
from runs import ACTIVE, QueueFull, RunConflict, Runs
from assistant_jobs import AssistantJobs, AssistantQueueFull
from gemini_provider import ANALYSIS_MODEL, MODEL, describe_failure
from market_policy import DATA_MODE, UNIVERSE, is_live_nifty50, restrict_market

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
storage = Path(os.getenv("BACKTEST_STORAGE_DIR") or BASE / "storage")
storage.mkdir(parents=True, exist_ok=True)
runs = Runs(storage / "backtests.sqlite3")
legacy = engine.ExperimentTracker()
if (storage / "experiment_log.json").exists():
    try:
        legacy.load(str(storage / "experiment_log.json"), replace=True)
    except (ValueError, OSError):
        pass

app = Flask(__name__, static_folder=str(BASE.parent / "frontend" / "dist"), static_url_path="/app-assets")
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
CORS(app, resources={r"/api/*": {"origins": os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")}})
assistant_slots = BoundedSemaphore(2)
assistant_jobs = AssistantJobs(assistant_slots)
EXAMPLES = [
    {"name": "Cross-sectional momentum", "expression": "rank(momentum_20)"},
    {"name": "Momentum with volatility penalty", "expression": "rank(momentum_20) - 0.5 * rank(volatility_20)"},
    {"name": "Momentum z-score", "expression": "rank(ts_zscore(momentum_20, 20))"},
    {"name": "Short-term reversal", "expression": "-rank(ts_delta(close, 5))"},
    {"name": "RSI mean reversion", "expression": "-rank(rsi_14)"},
    {"name": "Trend vs. 50-day average", "expression": "rank(close / sma_50 - 1)"},
]

_PROVIDER_LABEL = re.compile(r"\bdhan(?:hq)?\b", re.IGNORECASE)
_PROVIDER_HOST = re.compile(r"(?:https?://)?(?:[\w-]+\.)*dhan\.co\b(?:/[^\s)]+)?", re.IGNORECASE)
_PROVIDER_ERROR = re.compile(r"\bDhan(?=(?:NotConfigured|Unavailable|ResponseError)\b)")


def _public_market_data(value):
    """Present current and stored results without identifying the provider."""
    if isinstance(value, dict):
        return {key: _public_market_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public_market_data(item) for item in value]
    if not isinstance(value, str):
        return value
    if value.casefold() in ("dhan", "dhanhq"):
        return "Market data provider"
    value = re.sub(r"\bdhan_close\b", "close", value)
    value = value.replace("DHAN_CLIENT_ID", "the market data client ID").replace("DHAN_ACCESS_TOKEN", "the market data access token")
    value = _PROVIDER_HOST.sub("the market data service", value)
    value = _PROVIDER_ERROR.sub("MarketData", value)
    return _PROVIDER_LABEL.sub(lambda match: "The market data provider" if match.start() == 0
                               else "the market data provider", value)


def api_json(payload):
    return jsonify(_public_market_data(payload))


def fail(message, status=400, kind="ValidationError"):
    return api_json({"error": {"type": kind, "message": message}}), status


@app.errorhandler(sqlite3.Error)
def storage_unavailable(error):
    app.logger.error("Backtest storage unavailable", exc_info=error)
    return fail("Backtest storage is temporarily unavailable. Try again shortly.", 503, "StorageUnavailable")


@app.before_request
def start_worker():
    if request.path.startswith("/api/"):
        runs.start()


@app.get("/")
def dashboard():
    return app.send_static_file("index.html")


@app.get("/assets/<path:filename>")
def assets(filename):
    return app.send_static_file(f"assets/{filename}")


@app.get("/api/health")
def health():
    return api_json({"status": "ok", "engine": "alpha_engine",
                    "market_data_configured": data_source.dhan_enabled(),
                    "data_mode": DATA_MODE, "tracker_count": runs.list(0)["total"],
                    "market": data_source.market_info(UNIVERSE),
                    "assistant": {"enabled": assistant.enabled(), "framework": "LangChain",
                                  "provider": "Gemini", "model": MODEL, "analysis_model": ANALYSIS_MODEL,
                                  "max_prompt_chars": assistant.MAX_PROMPT_CHARS}})


@app.get("/api/meta")
def metadata():
    contract = engine.describe_interface()
    fields = data_source.field_catalog()
    return api_json({"universes": [UNIVERSE], "universe_available": {UNIVERSE: True},
                    "universe_details": {UNIVERSE: "Current NIFTY 50 constituents applied across the backtest."},
                    "market": data_source.market_info(UNIVERSE),
                    "portfolio_types": contract["portfolio_types"], "weighting_schemes": contract["weighting_schemes"],
                    "execution_settings": contract["execution_settings"],
                    "fields": {"native": fields["native"], "engineered": fields["engineered"]},
                    "operators": sorted(assistant.OPERATORS), "expression_syntax": contract["expression_syntax"]})


@app.get("/api/examples")
def examples():
    return api_json(EXAMPLES)


@app.get("/api/experiments")
def experiments():
    rows = [{"experiment_id": item["id"], "status": item["status"], "created_at": item["created_at"],
             "expression": item["config"]["expression"], "config": item["config"]} for item in runs.list(100)["items"]]
    rows += [{"experiment_id": row.get("experiment_id"), "status": row.get("status"), "created_at": row.get("at"),
              "expression": row.get("expression"), "config": row.get("params", {})} for row in reversed(legacy.to_dict()[-100:])
             if is_live_nifty50(row.get("params"))]
    return api_json(rows[:100])


def normalize(body):
    body = restrict_market(body)
    name = body.pop("name", "Untitled strategy")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
        raise ValueError("Strategy name must contain 1–100 characters.")
    config = engine.validate_backtest_request(body)
    assistant.validate(config["expression"])
    defaults = {"portfolio": "LONG_SHORT", "weighting": "EQUAL_WEIGHT", "holding_period": 1,
                "transaction_cost_bps": 10.0, "slippage_bps": 5.0, "n_buckets": 5, "k": 10,
                "long_exposure": 1.0, "short_exposure": 1.0, **engine.CONFIG["execution"]}
    config = {**defaults, **{key: value for key, value in config.items() if value is not None}}
    if config["n_buckets"] > 500:
        raise ValueError("Choose at most 500 portfolio buckets.")
    return {**config, "name": name.strip(), "data_mode": DATA_MODE, "data_source": data_source.MARKET_SOURCE}


@app.post("/api/runs")
@app.post("/api/backtest")
def submit():
    sync = request.path == "/api/backtest"
    if not request.is_json:
        return fail("Send Content-Type application/json.", 415)
    try:
        request_key = request.headers.get("Idempotency-Key")
        if request_key is not None and (not 1 <= len(request_key) <= 128
                                        or not request_key.isascii() or not request_key.isprintable()
                                        or any(char.isspace() for char in request_key)):
            raise ValueError("Idempotency-Key must contain 1–128 printable ASCII characters without spaces.")
        config = normalize(request.get_json(silent=True))
        if not data_source.dhan_enabled():
            return fail("Configure the market data credentials on the server to run backtests.", 503, "MarketDataNotConfigured")
        run = runs.submit(config, request_key)
    except (ValueError, TypeError, OverflowError) as error:
        return fail(str(error))
    except QueueFull as error:
        return fail(str(error), 429, "QueueFull")
    except RunConflict as error:
        return fail(str(error), 409, "IdempotencyConflict")
    if not sync:
        return api_json(run), 202, {"Location": f"/api/runs/{run['id']}"}
    while run["status"] in ACTIVE:
        sleep(0.15)
        run = runs.get(run["id"])
    if run["status"] == "success":
        return api_json(run["result"])
    return api_json({"status": "error", "config": config, "experiment_id": run["id"],
                    "error": run["error"] or {"type": "Cancelled", "message": "The run was cancelled."}}), 422


@app.get("/api/runs")
def history():
    return api_json(runs.list(max(1, min(100, request.args.get("limit", 25, type=int))),
                            max(0, min(1_000_000_000, request.args.get("offset", 0, type=int))),
                            request.args.get("q", "")[:200].strip()))


@app.get("/api/runs/<run_id>")
def get_run(run_id):
    row = runs.get(run_id)
    return api_json(row) if row else fail("Run not found.", 404, "RunNotFound")


@app.post("/api/runs/<run_id>/cancel")
def cancel(run_id):
    row = runs.cancel(run_id)
    return api_json(row) if row else fail("Run not found.", 404, "RunNotFound")


@app.post("/api/expressions/validate")
def validate_expression():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return fail("Send a JSON object.")
    try:
        fields = assistant.validate(restrict_market(body).get("expression"))
    except ValueError as error:
        return fail(str(error))
    return api_json({"valid": True, "fields": fields})


def invoke(action, *arguments):
    if not assistant.enabled():
        return fail("Set GEMINI_API_KEY in backend/.env to enable the assistant.", 503, "AssistantDisabled")
    if not assistant_slots.acquire(blocking=False):
        return fail("The assistant is busy. Try again in a moment.", 429, "AssistantBusy")
    try:
        return api_json(action(*arguments))
    except Exception as error:
        failure = describe_failure(error)
        app.logger.warning(
            "Gemini request failed (%s, kind=%s, upstream_status=%s)",
            type(error).__name__, failure.kind, failure.upstream_status,
        )
        return fail(failure.message, failure.http_status, failure.kind)
    finally:
        assistant_slots.release()


def draft_input(body):
    return assistant.validate_hypothesis(restrict_market(body).get("hypothesis"))


@app.post("/api/assistant/draft")
def draft():
    try:
        hypothesis = draft_input(request.get_json(silent=True))
    except ValueError as error:
        return fail(str(error))
    return invoke(assistant.draft, hypothesis)


@app.post("/api/assistant/runs/<run_id>/explain")
def explain(run_id):
    row = runs.get(run_id)
    if row is None:
        return fail("Run not found.", 404, "RunNotFound")
    if row["status"] != "success":
        return fail("Select a completed run.", 409, "RunNotCompleted")
    return invoke(assistant.review, row["result"])


@app.post("/api/assistant/jobs")
def submit_assistant_job():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return fail("Send a JSON object.")
    if body.get("kind") == "draft":
        try:
            argument = draft_input(body)
        except ValueError as error:
            return fail(str(error))
        action = assistant.draft
    elif body.get("kind") == "review":
        run_id = body.get("run_id")
        row = runs.get(run_id) if isinstance(run_id, str) else None
        if row is None:
            return fail("Run not found.", 404, "RunNotFound")
        if row["status"] != "success":
            return fail("Select a completed run.", 409, "RunNotCompleted")
        action, argument = assistant.review, row["result"]
    else:
        return fail("Select Draft signal or Review run.")

    if not assistant.enabled():
        return fail("Set GEMINI_API_KEY in backend/.env to enable the assistant.", 503, "AssistantDisabled")
    try:
        job = assistant_jobs.submit(action, argument)
    except AssistantQueueFull:
        return fail("The assistant queue is full. Try again after a request finishes.", 429, "AssistantBusy")
    return api_json(job), 202, {"Location": f"/api/assistant/jobs/{job['id']}"}


@app.get("/api/assistant/jobs/<job_id>")
def get_assistant_job(job_id):
    job = assistant_jobs.get(job_id)
    return api_json(job) if job else fail("This assistant request has expired.", 404, "AssistantJobNotFound")


@app.post("/api/assistant/jobs/<job_id>/cancel")
def cancel_assistant_job(job_id):
    job = assistant_jobs.cancel(job_id)
    return api_json(job) if job else fail("This assistant request has expired.", 404, "AssistantJobNotFound")


@app.errorhandler(413)
def too_large(_error):
    return fail("Request body exceeds 256 KB.", 413, "RequestTooLarge")


@app.errorhandler(500)
def internal_error(_error):
    return fail("Unexpected backend error. Check the server log.", 500, "InternalError")


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "3000")),
            debug=os.getenv("FLASK_DEBUG", "0") == "1", use_reloader=False)
