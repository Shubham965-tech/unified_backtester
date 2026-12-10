import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowDownRight, ArrowUpRight, CircleAlert, Gauge, Sparkles, Target } from "lucide-react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { post, request } from "./api";
import { displayNotes, displayText } from "./display";

export const percent = (v, digits = 1) => Number.isFinite(v) ? `${(100 * v).toFixed(digits)}%` : "—";
export const number = (v, digits = 2) => Number.isFinite(v) ? v.toFixed(digits) : "—";
export const tone = (v) => v > 0 ? "positive" : v < 0 ? "negative" : "";

export function Alert({ children }) {
  return children ? <p className="alert" role="alert"><CircleAlert size={16}/> {displayText(children)}</p> : null;
}

export function Panel({ title, description, actions, children, className = "" }) {
  return <section className={`card ${className}`}><header className="card-heading">
    <div><h2>{title}</h2>{description && <p>{description}</p>}</div>{actions}
  </header>{children}</section>;
}

export function Metrics({ result }) {
  const items = [
    ["Cumulative net return", result.series.cum_net.at(-1), ArrowUpRight, percent, true],
    ["Annualized return", result.summary.annual_return_net, Gauge, percent, true],
    ["Net Sharpe ratio", result.summary.sharpe_net, Target, number, false],
    ["Max drawdown", result.summary.max_drawdown, ArrowDownRight, percent, true],
  ];
  return <div className="metrics">
    {items.map(([name, value, Icon, format, semantic]) => <article className="card metric" key={name}>
      <div><span>{name}</span><i><Icon size={17}/></i></div>
      <strong className={semantic ? tone(value) : ""}>{format(value)}</strong>
    </article>)}
  </div>;
}

const healthPercent = value => Number.isFinite(value) ? `${number(value)}%` : "—";

export function StrategyHealth({ report }) {
  const scored = report?.status === "ok" && Number.isFinite(report.score);
  const needsReview = report?.verdict_code === "SUSPICIOUS_LEAK";
  const [label, status] = scored
    ? needsReview ? ["Needs review", ""]
      : report.healthy ? ["Health threshold met", "success"] : ["Below health threshold", "error"]
    : [report?.status === "insufficient_history" ? "Insufficient history" : "Unavailable", ""];
  const verdict = report?.verdict || (report ? "The health report could not be computed for this run."
    : "Run this strategy again to generate a health report.");
  const yearly = report?.yearly ?? [];
  const reasons = report?.reasons ?? [];

  return <Panel title="Strategy health"
    actions={scored && <div className="health-score"><span>Health score</span><strong>{number(report.score, 0)} / 100</strong></div>}>
    <div className="panel-body">
      <div className="health-verdict">
        <span className={`status ${status}`}>{label}</span>
        <p>{displayText(verdict)}</p>
      </div>
      {displayNotes(report?.warnings ?? []).map(warning => <p className="notice" key={warning}>{warning}</p>)}
      {reasons.length > 0 && <details>
        <summary>Scoring checks</summary>
        <ul className="health-checks">{reasons.map(reason => <li key={reason}>{displayText(reason)}</li>)}</ul>
      </details>}
      {yearly.length > 0 && <details className="health-periods">
        <summary>Yearly performance and market attribution</summary>
        <p className="muted">Each period covers 252 trading days. A dash indicates an unavailable estimate.</p>
        <div className="table-scroll" role="region" aria-label="Yearly strategy health" tabIndex={0}>
          <table>
            <thead><tr>
              {["Period", "Net return", "Sharpe", "Max drawdown", "Market regime", "Beta", "Market contribution", "Strategy contribution"]
                .map(label => <th scope="col" key={label}>{label}</th>)}
            </tr></thead>
            <tbody>{yearly.map(row => <tr key={row.start}>
              <th scope="row">{row.start} – {row.end}</th>
              <td className={tone(row.return)}>{healthPercent(row.return)}</td>
              <td>{number(row.sharpe)}</td>
              <td className={tone(row.max_dd)}>{healthPercent(row.max_dd)}</td>
              <td className="health-regime">{row.market || "Unknown"}</td>
              <td>{number(row.beta)}</td>
              <td className={tone(row.market_part)}>{healthPercent(row.market_part)}</td>
              <td className={tone(row.own_edge)}>{healthPercent(row.own_edge)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>}
    </div>
  </Panel>;
}

const colors = ["#ff54ad", "#c4a6ff", "#82e2cf", "#ff977f"];
const axis = { tickLine: false, axisLine: false, tick: { fill: "#b2a9b6", fontSize: 11 } };

export function Performance({ result, comparison = [] }) {
  const [view, setView] = useState("return");
  const [range, setRange] = useState("All");
  const compared = comparison.length > 0;
  const rows = useMemo(() => {
    if (compared) {
      const values = new Map();
      comparison.forEach((item, index) => item.series.dates.forEach((day, i) => {
        if (!values.has(day)) values.set(day, { day });
        values.get(day)[`run${index}`] = item.series.cum_net[i];
      }));
      return [...values.values()].sort((a, b) => a.day.localeCompare(b.day));
    }
    const { series, ic } = result;
    const filter = new Date(series.dates.at(-1));
    if (range !== "All") filter.setUTCMonth(filter.getUTCMonth() - Number(range));
    const start = range === "All" ? "" : filter.toISOString().slice(0, 10);
    const signals = new Map(ic.dates.map((day, i) => [day, ic.rolling[i]]));
    return series.dates.flatMap((day, i) => day < start ? [] : [{
      day, net: series.cum_net[i], gross: series.cum_gross[i], drawdown: series.drawdown[i], signal: signals.get(day),
    }]);
  }, [result, comparison, compared, range]);
  const series = compared ? comparison.map((item, i) => [`run${i}`, `${i + 1}. ${item.config.name}`, colors[i]])
    : view === "return" ? [["net", "Net return", colors[0]], ["gross", "Gross return", colors[1]]]
    : view === "drawdown" ? [["drawdown", "Drawdown", colors[3]]] : [["signal", "20-day mean IC", colors[0]]];
  const scalar = !compared && view === "signal";
  return <Panel title={compared ? "Run comparison" : "Performance"}
    description={compared ? "Cumulative net returns from each run’s own start date" : "Portfolio performance and signal diagnostics"}
    actions={!compared && <div className="segments" aria-label="Date range">{[["3", "3M"], ["6", "6M"], ["12", "1Y"], ["All", "All"]].map(([key, label]) =>
      <button key={key} onClick={() => setRange(key)} aria-pressed={range === key}>{label}</button>)}</div>}>
    {!compared && <div className="chart-tabs">{[["return", "Returns"], ["drawdown", "Drawdown"], ["signal", "Signal"]].map(([key, label]) =>
      <button key={key} onClick={() => setView(key)} aria-pressed={view === key}>{label}</button>)}</div>}
    <div className="chart-legend">{series.map(([key, label, color]) => <span key={key}><i style={{ background: color }}/>{label}</span>)}</div>
    {rows.some(row => series.some(([key]) => Number.isFinite(row[key]))) ? <div className="chart" aria-label={compared ? "Run comparison chart" : "Performance chart"}>
      <ResponsiveContainer width="100%" height="100%" debounce={70}>
        <ComposedChart data={rows} margin={{ top: 10, right: 14, bottom: 0, left: 1 }} accessibilityLayer>
          <defs><linearGradient id="return-fill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor={colors[0]} stopOpacity={.21}/><stop offset="100%" stopColor={colors[0]} stopOpacity={.02}/></linearGradient></defs>
          <CartesianGrid stroke="#3b303e" vertical={false} strokeDasharray="3 4"/>
          <XAxis dataKey="day" tickFormatter={value => value.slice(0, 7)} minTickGap={32} {...axis}/>
          <YAxis tickFormatter={scalar ? value => number(value, 2) : value => percent(value, 0)} width={51} {...axis}/>
          <ReferenceLine y={0} stroke="#72576d"/>
          <Tooltip formatter={(v, name) => [scalar ? number(v, 3) : percent(v, 2), name]}/>
          {series.map(([key, label, color]) => key === "net"
            ? <Area key={key} dataKey={key} name={label} stroke={color} strokeWidth={2.3} fill="url(#return-fill)" dot={false} isAnimationActive={false}/>
            : <Line key={key} dataKey={key} name={label} stroke={color} strokeWidth={1.8} dot={false} isAnimationActive={false}/>)}
        </ComposedChart>
      </ResponsiveContainer>
    </div> : <p className="empty">No observations in this range.</p>}
    <div className="chart-foot">{rows[0]?.day} – {rows.at(-1)?.day}</div>
  </Panel>;
}

const JOB_KEY = "profnitt-assistant-job";
const assistantUnavailable = "The research assistant is currently unavailable.";
const assistantErrors = {
  AssistantDisabled: assistantUnavailable,
  AssistantKey: assistantUnavailable,
  AssistantModelUnavailable: assistantUnavailable,
  AssistantProviderError: "The research assistant could not complete the request. Try again shortly.",
  AssistantRequestRejected: "The research assistant could not process the request. Try rephrasing it.",
  AssistantQuota: "The research assistant is temporarily at capacity. Try again later.",
  AssistantUnavailable: "The research assistant is temporarily unavailable. Try again shortly.",
  AssistantTimeout: "The request took too long. Try again or shorten your hypothesis.",
  AssistantConnection: "The research assistant could not connect. Try again shortly.",
};

function readPendingJob() {
  try {
    const job = JSON.parse(sessionStorage.getItem(JOB_KEY));
    return job && typeof job.id === "string" && ["draft", "review"].includes(job.kind) ? job : null;
  } catch { return null; }
}

function savePendingJob(job) {
  try {
    if (job) sessionStorage.setItem(JOB_KEY, JSON.stringify(job));
    else sessionStorage.removeItem(JOB_KEY);
  } catch { /* The active in-memory state also works without session storage. */ }
}

export function Assistant({ enabled, maxPromptChars, result, useDraft }) {
  const [pending, setPending] = useState(readPendingJob);
  const [tab, setTab] = useState(pending?.kind || "draft");
  const [question, setQuestion] = useState("");
  const [draft, setDraft] = useState(null);
  const [review, setReview] = useState(null);
  const [error, setError] = useState("");
  const [stage, setStage] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const runId = result?.experiment_id;
  const explanation = review && review.id === runId ? review.data : null;
  const busy = submitting || Boolean(pending);
  const promptSize = Array.from(question.trim()).length;
  const limit = maxPromptChars ?? 48_000;

  useEffect(() => {
    if (!pending) return;
    const controller = new AbortController();
    let timer;

    function finish() {
      if (controller.signal.aborted) return;
      savePendingJob(null);
      setPending(null);
      setCancelling(false);
    }

    async function poll() {
      try {
        const job = await request(`/assistant/jobs/${encodeURIComponent(pending.id)}`, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setStage(job.stage);
        if (job.status === "cancelling") setCancelling(true);
        if (job.status === "success") {
          if (pending.kind === "draft") setDraft(job.result);
          else setReview({ id: pending.runId, data: job.result });
          finish();
        } else if (job.status === "error" || job.status === "cancelled") {
          if (job.error) setError(assistantErrors[job.error.type] ?? job.error.message);
          finish();
        } else {
          timer = window.setTimeout(poll, 800);
        }
      } catch (e) {
        if (controller.signal.aborted) return;
        if (e.status === 404) {
          setError(e.message);
          finish();
        } else {
          setStage("Reconnecting to workflow…");
          timer = window.setTimeout(poll, 2400);
        }
      }
    }

    poll();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [pending]);

  async function invoke() {
    setSubmitting(true);
    setError("");
    setStage("Submitting workflow");
    if (tab === "draft") setDraft(null);
    else setReview(null);
    try {
      const spec = tab === "draft" ? { kind: "draft", hypothesis: question.trim() } : { kind: "review", run_id: runId };
      const job = await post("/assistant/jobs", spec);
      const next = { id: job.id, kind: tab, runId };
      savePendingJob(next);
      setPending(next);
      setStage(job.stage);
    } catch (e) {
      setError(assistantErrors[e.type] ?? e.message);
      setStage("");
    } finally { setSubmitting(false); }
  }

  async function cancel() {
    setCancelling(true);
    try {
      await post(`/assistant/jobs/${encodeURIComponent(pending.id)}/cancel`);
    } catch (e) {
      setError(assistantErrors[e.type] ?? e.message);
      setCancelling(false);
    }
  }

  return <Panel title="Research assistant">
    <div className="panel-body">
      <div className="segments"><button aria-pressed={tab === "draft"} disabled={busy}
        onClick={() => { setTab("draft"); setError(""); setStage(""); }}>Draft signal</button>
        <button aria-pressed={tab === "review"} disabled={busy}
          onClick={() => { setTab("review"); setError(""); setStage(""); }}>Review run</button></div>
      {!enabled && <p className="muted">{assistantUnavailable}</p>}
      {tab === "draft" ? <>
        <label className="assistant-hypothesis">Research hypothesis<textarea value={question} rows={6} disabled={busy}
          aria-describedby="assistant-prompt-length"
          placeholder="Describe the signal, lookback, thresholds and any conditions…"
          onChange={e => { setQuestion(e.target.value); setDraft(null); setError(""); setStage(""); }}/></label>
        <div className={`assistant-count ${promptSize > limit ? "negative" : "muted"}`} id="assistant-prompt-length">
          {promptSize.toLocaleString()} / {limit.toLocaleString()} characters{promptSize > limit ? " · shorten your hypothesis" : ""}
        </div>
      </> : <p className="muted">{runId ? result.config.name : "Submit a run to explain its saved results."}</p>}
      <button className="button secondary" disabled={!enabled || busy || (tab === "draft" ? !promptSize || promptSize > limit : !runId)}
        onClick={invoke}><Sparkles size={15}/>{tab === "draft" ? "Draft expression" : "Explain this run"}</button>
      {(busy || stage === "Cancelled") && <div className="run-progress assistant-progress">
        <span role="status">{displayText(stage || "Loading workflow status…")}</span>
        {pending && <button className="button secondary" disabled={cancelling} onClick={cancel}>Cancel</button>}
      </div>}
      {tab === "draft" && draft && <div className="assistant-output"><strong>{displayText(draft.name)}</strong><code>{draft.expression}</code>
        <p>{displayText(draft.rationale)}</p>
        <button className="button secondary" onClick={() => useDraft({ ...draft, name: displayText(draft.name) })}>Use in editor</button></div>}
      {tab === "review" && explanation && <div className="assistant-output"><strong>{displayText(explanation.headline)}</strong>
        {[["Observations", explanation.observations], ["Caveats", explanation.caveats], ["Next checks", explanation.next_checks]].map(([label, notes]) => {
          const values = displayNotes(notes);
          return values.length > 0 && <div key={label}><b>{label}</b><ul>{values.map((line, i) => <li key={i}>{line}</li>)}</ul></div>;
        })}</div>}
      <Alert>{error}</Alert>
    </div>
  </Panel>;
}
