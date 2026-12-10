import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, ArrowDownToLine, ArrowRight, BookOpen, ChevronRight, CircleCheck, FlaskConical,
  FolderOpen, GitCompare, History, Menu, Play, Plus, Search, X } from "lucide-react";
import { getRun, post, request } from "./api";
import { Alert, Assistant, Metrics, Panel, Performance, StrategyHealth, number, percent, tone } from "./Research";
import { displayNotes, displayText } from "./display";
import brandLogo from "./assets/profnitt-tools.png";

const market = { data_mode: "live-provider", universe: "NIFTY50" };
const starter = { name: "Cross-sectional momentum", expression: "rank(momentum_20)" };
const defaults = {
  ...starter, ...market, start: "2023-01-02", end: "2025-12-31", portfolio: "LONG_SHORT",
  weighting: "EQUAL_WEIGHT", holding_period: 5, execution_lag_bars: 1, execution_price: "close",
  transaction_cost_bps: 10, slippage_bps: 5, n_buckets: 5, k: 10, long_exposure: 1,
  short_exposure: 1, max_position_weight: "",
};
const nav = [["lab", "Backtest lab", FlaskConical], ["history", "Run history", History],
  ["drafts", "Saved strategies", FolderOpen], ["reference", "Field reference", BookOpen]];
const active = (status) => ["queued", "running", "cancelling"].includes(status);
const display = (status) => ({ queued: "Queued", running: "Running", cancelling: "Cancelling",
  cancelled: "Cancelled", success: "Completed", error: "Failed" })[status] || status;
const numeric = ["holding_period", "transaction_cost_bps", "slippage_bps", "execution_lag_bars",
  "n_buckets", "k", "long_exposure", "short_exposure", "max_position_weight"];

function local(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function save(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
}

function download(result, csv) {
  const series = result.series;
  const keys = ["gross_returns", "net_returns", "cum_gross", "cum_net", "drawdown", "rolling_sharpe", "turnover"];
  const ic = new Map(result.ic.dates.map((day, i) => [day, result.ic.values[i]]));
  const content = csv ? [["date", "data_mode", ...keys, "ic"],
    ...series.dates.map((day, i) => [day, result.data_mode, ...keys.map(key => series[key]?.[i]), ic.get(day)])]
    .map(row => row.join(",")).join("\n") : JSON.stringify(result, null, 2);
  const url = URL.createObjectURL(new Blob([content], { type: csv ? "text/csv" : "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `backtest-${result.experiment_id.slice(0, 16)}.${csv ? "csv" : "json"}`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Settings({ config, meta, update, busy, online, run, cancel, submit, error }) {
  const select = (key, label, options) => <label>{label}<select value={config[key]} onChange={e => update(key, e.target.value)}>
    {options.map(([value, text, disabled]) => <option key={value} value={value} disabled={disabled}>{text}</option>)}
  </select></label>;
  const input = (key, label, min, step = "1", max) => <label>{label}<input type="number" min={min} max={max} step={step}
    required={key !== "max_position_weight"} value={config[key] ?? ""} onChange={e => update(key, e.target.value)}/></label>;
  const choices = (list) => list.map(value => [value, value.toLowerCase().replaceAll("_", " ")]);
  return <Panel title="Run settings" description="Configure the next simulation">
    <form className="panel-body" id="run-settings" onSubmit={e => { e.preventDefault(); submit(); }}>
      <div className="form-row">{[["start", "Start date"], ["end", "End date"]].map(([key, label]) =>
        <label key={key}>{label}<input type="date" value={config[key]} required onChange={e => update(key, e.target.value)}/></label>)}</div>
      {select("portfolio", "Portfolio", choices(meta?.portfolio_types || ["LONG_SHORT", "LONG_ONLY", "TOP_K", "BOTTOM_K", "TOP_BOTTOM", "QUANTILE"]))}
      <div className="form-row">{input("holding_period", "Holding period (bars)", 1)}{input("transaction_cost_bps", "Trading fee (bps)", 0, "any")}</div>
      <details><summary>Advanced settings</summary><div className="advanced">
        {select("weighting", "Weighting", choices(meta?.weighting_schemes || ["EQUAL_WEIGHT"]))}
        <div className="form-row">{input("execution_lag_bars", "Execution lag", 0)}
          {select("execution_price", "Execution price", [["close", "Close"], ["open", "Open"]])}</div>
        <div className="form-row">{input("slippage_bps", "Slippage (bps)", 0, "any")}{input("max_position_weight", "Position cap", 0.000001, "any", 1)}</div>
        <div className="form-row">{input("long_exposure", "Long exposure", 0, "any")}{input("short_exposure", "Short exposure", 0, "any")}</div>
        {["LONG_SHORT", "QUANTILE"].includes(config.portfolio) && input("n_buckets", "Quantile buckets", 2, 1, 500)}
        {["TOP_K", "BOTTOM_K", "TOP_BOTTOM"].includes(config.portfolio) && input("k", "Assets per leg", 1)}
      </div></details>
      <button className="button primary" disabled={!online || busy}><Play size={16}/>{busy ? display(run?.status) || "Submitting…" : "Run backtest"}</button>
      {active(run?.status) && <div className="run-progress"><span role="status">{displayText(run.stage || "Waiting for worker")}</span>
        {run.status !== "cancelling" && <button type="button" className="button secondary" onClick={() => cancel(run.id)}>Cancel</button>}</div>}
      {!online && <p className="muted">Connect the engine to submit a run.</p>}
      <Alert>{error}</Alert>
    </form>
  </Panel>;
}

function Editor({ config, update, examples, useTemplate, online, saveDraft, editor }) {
  const [checked, setChecked] = useState(null);
  const [loading, setLoading] = useState(false);
  const stamp = config.expression;
  const check = checked?.stamp === stamp ? checked : null;

  async function validate() {
    setLoading(true);
    try {
      const result = await post("/expressions/validate", { expression: config.expression });
      setChecked({ stamp, info: `Validated fields · ${result.fields.join(", ")}` });
    } catch (e) { setChecked({ stamp, error: e.message }); }
    finally { setLoading(false); }
  }

  return <Panel title="Strategy editor" description="Define the signal used for the next run"
    actions={<button className="button secondary" onClick={saveDraft}>Save draft</button>}>
    <div className="panel-body">
      <label>Strategy name<input value={config.name} maxLength={100} onChange={e => update("name", e.target.value)}/></label>
      <label>Alpha expression<textarea ref={editor} className="code-editor" rows={4} spellCheck={false} maxLength={4096}
        value={config.expression} placeholder="rank(momentum_20)" onChange={e => update("expression", e.target.value)}
        onKeyDown={e => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            e.preventDefault();
            const form = document.getElementById("run-settings");
            const submit = form?.querySelector('button:not([type])');
            if (submit && !submit.disabled) form.requestSubmit(submit);
          }
        }}/></label>
      <div className="actions"><label><span className="sr">Load a template</span><select value="" onChange={e => useTemplate(examples[Number(e.target.value)])}>
        <option disabled value="">Load a template</option>{examples.map((item, i) => <option key={item.name} value={i}>{item.name}</option>)}
      </select></label>
        <button className="button secondary" disabled={!online || loading || !config.expression.trim()} onClick={validate}>
          <CircleCheck size={15}/>{loading ? "Validating…" : "Validate"}</button></div>
      {check?.info && <p className="positive" role="status">{check.info}</p>}<Alert>{check?.error}</Alert>
    </div>
  </Panel>;
}

function RunList({ rows, open, selected, toggle }) {
  if (!rows.length) return <p className="empty">No runs found.</p>;
  return <div className="table-scroll"><table><thead><tr>{selected && <th scope="col">Compare</th>}
    <th scope="col">Strategy</th><th scope="col">Status</th>
    <th scope="col">Net Sharpe</th><th scope="col">Ann. return</th><th scope="col">Result</th></tr></thead>
    <tbody>{rows.map(row => <tr key={row.id}>
      {selected && <td><input type="checkbox" aria-label={`Compare ${row.config.name} ${row.id.slice(4, 12)}`}
        checked={selected.includes(row.id)} disabled={row.status !== "success" || (selected.length >= 4 && !selected.includes(row.id))}
        onChange={() => toggle(row.id)}/></td>}
      <td><strong>{row.config.name}</strong><code>{row.config.expression}</code></td>
      <td><span className={`status ${row.status}`}>{display(row.status)}</span></td>
      <td>{number(row.summary?.sharpe_net)}</td><td className={tone(row.summary?.annual_return_net)}>{percent(row.summary?.annual_return_net)}</td>
      <td><button className="button secondary" onClick={() => open(row.id)} aria-label={`Open ${row.config.name} ${row.id.slice(4, 12)}`}>Open <ArrowRight size={13}/></button></td>
    </tr>)}</tbody></table></div>;
}

function Diagnostics({ result }) {
  const { config, summary, yearly } = result;
  return <Panel title="Run diagnostics" description="Signal, coverage and execution assumptions">
    <div className="panel-body"><code>{config.expression}</code>
      <div className="diagnostics">
        {[["Signal coverage", percent(summary.coverage_avg)], ["Mean daily IC", number(summary.ic_mean, 3)],
          ["Sortino ratio", number(summary.sortino)], ["Annual turnover", number(summary.turnover_annual, 1)]].map(([name, value]) =>
          <div key={name}><span>{name}</span><strong>{value}</strong></div>)}
      </div>
      <p className="muted">{config.start} – {config.end} · {config.holding_period} bars · {config.transaction_cost_bps} bps fee · {config.slippage_bps} bps slippage</p>
      {displayNotes(result.warnings).map(warning => <p className="notice" key={warning}>{warning}</p>)}
      <details><summary>Calendar-year performance</summary><div className="table-scroll"><table>
        <thead><tr><th>Year</th><th>Net return</th><th>Sharpe</th><th>Max drawdown</th><th>Days</th></tr></thead>
        <tbody>{yearly.map(row => <tr key={row.year}><td>{row.year}</td><td>{number(row.return, 1)}%</td>
          <td>{number(row.sharpe)}</td><td>{number(row.maxDD, 1)}%</td><td>{row.days}</td></tr>)}</tbody>
      </table></div></details>
    </div>
  </Panel>;
}

export default function App() {
  const [page, setPage] = useState("lab");
  const [menu, setMenu] = useState(false);
  const [connected, setConnected] = useState("checking");
  const [assistantConfig, setAssistantConfig] = useState(null);
  const [meta, setMeta] = useState(null);
  const [examples, setExamples] = useState([starter]);
  const [config, setConfig] = useState(defaults);
  const [result, setResult] = useState(null);
  const [drafts, setDrafts] = useState(() => local("backtester-drafts", []));
  const [draftId, setDraftId] = useState(null);
  const [rows, setRows] = useState({ items: [], total: 0 });
  const [revision, setRevision] = useState(0);
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [fields, setFields] = useState("");
  const [chosen, setChosen] = useState([]);
  const [comparison, setComparison] = useState([]);
  const [id, setId] = useState(() => local("backtester-active", null));
  const [run, setRun] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState("");
  const [runError, setRunError] = useState("");
  const [error, setError] = useState("");
  const editor = useRef(null);
  const submittingRef = useRef(false);
  const titles = Object.fromEntries(nav.map(([key, label]) => [key, label]));
  const connectionLabel = connected === "checking" ? "Checking connection"
    : `Connection ${connected}. Check again`;

  const refresh = useCallback(async () => {
    const [health, contract, templates] = await Promise.allSettled([request("/health"), request("/meta"), request("/examples")]);
    setConnected(health.status === "fulfilled" ? "online" : "offline");
    setAssistantConfig(health.value?.assistant ?? null);
    if (contract.status === "fulfilled") setMeta(contract.value);
    if (templates.status === "fulfilled") setExamples(templates.value);
    setRevision(value => value + 1);
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  useEffect(() => {
    if (connected !== "online") return;
    const controller = new AbortController();
    const params = page === "history" ? new URLSearchParams({ q: query, offset, limit: 25 }) : "limit=5";
    const timer = setTimeout(() => {
      request(`/runs?${params}`, { signal: controller.signal }).then(setRows)
        .catch(e => { if (!controller.signal.aborted) setError(e.message); });
    }, page === "history" && query ? 180 : 0);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [connected, revision, page, query, offset]);

  useEffect(() => {
    if (!id || connected !== "online") return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const item = await getRun(id, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setRun(item);
        if (active(item.status)) {
          timer = setTimeout(poll, 750);
          return;
        }
        setId(null);
        save("backtester-active", null);
        setRevision(value => value + 1);
        if (item.status === "success") {
          setResult(item.result);
          setRunError("");
          setMessage("Backtest completed and saved");
        } else if (item.status === "error") setRunError(item.error?.message || "The run failed.");
        else setMessage("Run cancelled");
      } catch (e) {
        if (controller.signal.aborted) return;
        if (e.status === 404) { setId(null); save("backtester-active", null); }
        else timer = setTimeout(poll, 2500);
        setRunError(e.message);
      }
    }
    poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [id, connected]);

  function navigate(next) {
    setPage(next); setMenu(false); setError(""); setComparison([]); window.scrollTo(0, 0);
  }
  function openEditor(next, newId = null) {
    setConfig(current => ({ ...current, ...next, ...market }));
    setDraftId(newId); navigate("lab");
    requestAnimationFrame(() => editor.current?.focus());
  }
  function update(key, value) {
    setConfig(old => ({ ...old, [key]: value }));
  }
  function saveDraft() {
    if (!config.name.trim()) { setError("Enter a strategy name before saving."); return; }
    const newId = draftId || (globalThis.crypto?.randomUUID?.() ?? String(Date.now()));
    const next = [{ id: newId, config }, ...drafts.filter(item => item.id !== newId)];
    if (!save("backtester-drafts", next)) { setError("The browser could not save the strategy."); return; }
    setDrafts(next); setDraftId(newId); setMessage("Draft saved in this browser");
  }
  async function submit() {
    if (submittingRef.current || id || connected !== "online") return;
    setRunError("");
    if (!config.name.trim() || !config.expression.trim()) { setRunError("Enter a strategy name and expression."); return; }
    const payload = { ...config, ...market };
    for (const key of numeric) {
      if (key === "max_position_weight" && payload[key] === "") delete payload[key];
      else if (payload[key] === "" || !Number.isFinite(Number(payload[key]))) { setRunError("Complete the numeric settings."); return; }
      else payload[key] = Number(payload[key]);
    }
    submittingRef.current = true; setSubmitting(true); setRun(null);
    try {
      const item = await post("/runs", payload);
      setRun(item); setId(item.id); save("backtester-active", item.id); setRevision(value => value + 1);
    } catch (e) { setRunError(e.message); }
    finally { submittingRef.current = false; setSubmitting(false); }
  }
  async function cancel(runId) {
    try { setRun(await post(`/runs/${runId}/cancel`)); setRevision(value => value + 1); }
    catch (e) { setRunError(e.message); }
  }
  async function openRun(runId) {
    setError("");
    try {
      const item = await getRun(runId);
      if (item.result) { setResult(item.result); navigate("lab"); }
      else setError(item.error?.message || `Run status is ${display(item.status)}.`);
    } catch (e) { setError(e.message); }
  }
  async function compare() {
    setError("");
    try {
      const items = await Promise.all(chosen.map(runId => getRun(runId)));
      if (items.some(item => !item.result)) throw new Error("A selected result is unavailable.");
      setComparison(items.map(item => item.result));
    } catch (e) { setError(e.message); }
  }
  const newStrategy = () => openEditor({ ...defaults, name: "", expression: "" });
  const useTemplate = item => openEditor({ name: item.name, expression: item.expression });
  const registry = [
    ["Market fields", meta?.fields.native || ["open", "high", "low", "close", "volume"]],
    ["Engineered fields", meta?.fields.engineered || ["momentum_20", "sma_50", "rsi_14"]],
    ["Operators", meta?.operators || ["rank", "ts_mean", "ts_delta"]],
  ];

  return <div className="shell">
    {menu && <button className="overlay" aria-label="Close menu" onClick={() => setMenu(false)}/>}
    <aside className={menu ? "sidebar open" : "sidebar"}>
      <button className="brand" aria-label="ProfNITT Tools · Backtest lab" onClick={() => navigate("lab")}>
        <img src={brandLogo} alt="ProfNITT Tools" width={488} height={228}/>
      </button>
      <nav aria-label="Main navigation">{nav.map(([key, title, Icon]) => <button key={key} aria-current={page === key ? "page" : undefined}
        onClick={() => navigate(key)}><Icon size={18}/>{title}</button>)}</nav>
    </aside>
    <button className="connection-dot" type="button" aria-label={connectionLabel} onClick={refresh}>
      <span className={connected} aria-hidden="true"/>
    </button>
    <div className="main">
      <header className="top"><button className="mobile-toggle" aria-label="Open menu" aria-expanded={menu} onClick={() => setMenu(!menu)}><Menu size={21}/></button>
        <span>Workspace</span><ChevronRight size={15}/><strong>{titles[page]}</strong></header>
      <main>
        <div className="heading"><div><h1>{page === "lab" ? <>Backtest <span>lab</span></> : titles[page]}</h1>
          <p>{page === "lab" ? "Test quantitative strategies on historical market data." :
            page === "history" ? "Inspect and compare saved experiments." :
            page === "drafts" ? "Reopen saved expressions and settings." : "Explore supported fields and operators."}</p></div>
          <div className="actions">{page === "lab" && <button className="button secondary" onClick={() => navigate("history")}><History size={16}/>Run history</button>}
            <button className="button primary" onClick={newStrategy}><Plus size={16}/>New strategy</button></div></div>
        <Alert>{error}</Alert>
        {page === "lab" && <>
          {result && <>
            <div className="result-toolbar"><div className="result-name"><i><Activity size={17}/></i><div><strong>{result.config.name}</strong><small>{result.config.start} – {result.config.end}</small></div></div>
              <div className="actions">
                <button className="button secondary" onClick={() => download(result, true)}><ArrowDownToLine size={14}/>CSV</button>
                <button className="button secondary" onClick={() => download(result, false)}><ArrowDownToLine size={14}/>JSON</button>
              </div></div>
            <Metrics result={result}/>
          </>}
          <div className="lab">
            <div className="lab-main">{result ? <Performance result={result} key={result.experiment_id}/> :
              <Panel title="Performance"><div className="empty-performance">
                <Activity size={30}/>
                <strong>{active(run?.status) ? "Backtest in progress" : "Your results will appear here"}</strong>
                <p>{active(run?.status) ? displayText(run.stage || "Waiting for the calculation to start.") : "Run a strategy to see returns, drawdown, and signal diagnostics."}</p>
              </div></Panel>}
              <Editor config={config} update={update} examples={examples} useTemplate={useTemplate} online={connected === "online"} saveDraft={saveDraft} editor={editor}/></div>
            <div className="lab-side"><Settings config={config} meta={meta} update={update} busy={submitting || Boolean(id)} online={connected === "online"}
              run={run} cancel={cancel} submit={submit} error={runError}/>
              <Assistant enabled={assistantConfig?.enabled === true} maxPromptChars={assistantConfig?.max_prompt_chars}
                result={result} useDraft={useTemplate}/></div>
          </div>
          {result && <>
            <StrategyHealth report={result.health} key={result.experiment_id}/>
            <Diagnostics result={result}/>
          </>}
          <Panel title="Recent runs" actions={<button className="button secondary" onClick={() => navigate("history")}>Run history <ArrowRight size={14}/></button>}>
            <RunList rows={rows.items} open={openRun}/>
          </Panel>
        </>}
        {page === "history" && <>
          {comparison.length > 0 && <Performance result={result} comparison={comparison}/>}
          <Panel title="Experiments" description={`${rows.total} matching runs`}
            actions={<button className="button secondary" disabled={chosen.length < 2} onClick={compare}><GitCompare size={16}/>Compare ({chosen.length})</button>}>
            <div className="panel-body"><label className="search"><Search size={16}/><span className="sr">Search runs</span>
              <input value={query} placeholder="Search name, expression or run ID" onChange={e => { setQuery(e.target.value); setOffset(0); }}/></label></div>
            <RunList rows={rows.items} open={openRun} selected={chosen} toggle={runId => setChosen(old => old.includes(runId) ? old.filter(value => value !== runId) : [...old, runId].slice(0, 4))}/>
            {rows.total > 25 && <div className="pagination"><button className="button secondary" disabled={!offset} onClick={() => setOffset(offset - 25)}>Previous</button>
              <span>{offset + 1}–{offset + rows.items.length} of {rows.total}</span><button className="button secondary" disabled={offset + 25 >= rows.total}
                onClick={() => setOffset(offset + 25)}>Next</button></div>}
          </Panel>
        </>}
        {page === "drafts" && <Panel title="Draft library" description="Saved in this browser"><div className="panel-body">
          {drafts.length ? drafts.map(item => <div className="draft" key={item.id}><div><strong>{item.config.name}</strong><code>{item.config.expression}</code></div>
            <button className="button secondary" onClick={() => openEditor(item.config, item.id)}>Open <ArrowRight size={14}/></button></div>) : <p className="muted">Save a draft from the strategy editor.</p>}
        </div></Panel>}
        {page === "reference" && <Panel title="Expression reference"><div className="panel-body">
          <label>Find a field or operator<input value={fields} onChange={e => setFields(e.target.value)}/></label>
          {registry.map(([name, items]) => {
            const filtered = items.filter(item => item.includes(fields.trim().toLowerCase()));
            return filtered.length > 0 && <div key={name}><h3>{name}</h3><div className="tokens">{filtered.map(item =>
              <button key={item} className="button secondary" onClick={() => openEditor({ expression: name === "Operators" ? `${item}()` : `rank(${item})` })}><code>{item}</code></button>)}</div></div>;
          })}
        </div></Panel>}
      </main>
    </div>
    {message && <div className="toast" role="status"><CircleCheck size={17}/>{message}<button aria-label="Dismiss notification" onClick={() => setMessage("")}><X size={17}/></button></div>}
  </div>;
}
