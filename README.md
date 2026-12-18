

## Run on localhost port 3000

Use Python 3.11 or newer. The ZIP includes the built frontend.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python backend/app.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Keep the server running and open <http://localhost:3000>. Set `PORT` in your shell or in `backend/.env` to change the port.

## Run a strategy

Set `PROFNITT_TOKEN_URL` and `PROFNITT_API_KEY` in the backend environment or in `backend/.env` before running a live backtest. Use the endpoint from the team guide and store the project API key as a backend secret. The backend fetches the market data credentials and refreshes them in memory. Start or restart the backend after changing its environment.

Both ProfNITT variables are required for managed credentials. Environments using direct credentials can leave both blank and supply `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN`. The market data account needs access to the Historical Data API.

Use the **Strategy editor** to enter and validate a formula. The starter expression is `rank(momentum_20)`. Choose dates and portfolio settings, then select **Run backtest**. The first run fetches the requested market history and may take a minute. Charts appear when the run finishes. Find completed runs in **Run history**, compare up to four, or export their daily series and configuration from the dashboard.


## Development

The dashboard uses React and Vite. With Node.js 20.19 or newer on the 20.x line, or 22.12 or newer, run the backend as shown above. In a second terminal, run:

```bash
cd frontend
npm ci
npm run dev
```

Vite proxies the API to port 3000. Set `VITE_PROXY_TARGET` for a custom backend port. Run `npm run build` to rebuild the bundled frontend.

The queued API accepts `POST /api/runs`, `GET /api/runs/<id>`, and `POST /api/runs/<id>/cancel`. The synchronous `POST /api/backtest` remains available. Use the queued API for long runs. Clients can send an `Idempotency-Key` to repeat a submission with the same settings and recover its original run ID.

Run snapshots live in `backend/storage/backtests.sqlite3` and market history is cached in `backend/data_cache/`. Set `BACKTEST_STORAGE_DIR` to relocate snapshots. Processes using the same SQLite database share one active backtest and room for eight outstanding jobs. The worker renews its claim while a run is active. If it stops unexpectedly, the queue marks the interrupted run and continues with queued work.

### Data

`backend/data_source.py` is the only module that talks to a data provider. The engine, API, queue and assistant all get prices, fields, the benchmark and the field list from it (`get_data`, `field_catalog`, `field_docs`, `market_info`).

- **Daily prices and benchmark.** Dhan supplies NSE equity candles and the NIFTY 50 index candles used by Strategy health. Runs use the prices Dhan publishes. Check the treatment of corporate actions when comparing results to older runs. The cache keeps Dhan data under `backend/data_cache/dhan/`, separate from any earlier provider's files. The first download takes longer than later runs, which update the cache incrementally.
- **History refresh.** Run `python backend/data_source.py` to refresh the rolling 10-year history and print a coverage report. Cloud egress must allow the token endpoint host for managed credentials, `api.dhan.co` for historical data, and `images.dhan.co` for the instrument master.
- **Optional fields.** Intraday, futures, options and instrument metadata are fetched when a strategy uses them. `DHAN_DATASETS` can restrict the available groups. Gaps in optional fields remain missing and are reported for the periods the strategy uses.

The uploaded notebook and product notes document the original engine and development history. This README describes the current web app.
