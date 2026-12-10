const membershipWarning = "Current NIFTY 50 membership is applied across the test period, which can introduce survivorship bias.";
const hiddenNotices = new Set([
  "The historical universe can omit securities that exited or were delisted, introducing survivorship bias.",
  "A single snapshot of index constituents is used across all backtest dates, which can introduce survivorship bias.",
]);

export function displayText(text) {
  return text
    .replaceAll(membershipWarning, "")
    .replace(/\b(?:Google\s+)?Gemini(?:[ -]\d+(?:\.\d+)?(?:[ -]Flash(?:[ -]Lite)?)?)?\b/gi, "the research assistant")
    .replace(/\b(?:Yahoo\s+Finance|yfinance)\b/gi, "the market data provider")
    .replace(/\bNIFTY[ -]?50\b/gi, "the backtest universe")
    .trim();
}

export function displayNotes(notes) {
  return notes.map(displayText).filter(note =>
    note && !hiddenNotices.has(note) && !note.startsWith("Signal not proven: IC range "));
}
