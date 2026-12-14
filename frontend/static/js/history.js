"use strict";

const byId = (id) => document.getElementById(id);
const refreshButton = byId("history-refresh");
const loadingView = byId("history-loading");
const emptyView = byId("history-empty");
const tablePanel = byId("history-table-panel");
const errorNotice = byId("history-error");
const HISTORY_LIMIT = 100;

function displayValue(value, fallback = "Not available") {
  return value === null || value === undefined || value === "" ? fallback : String(value);
}

function formatDate(value) {
  if (typeof value !== "string" || !value) return "Timestamp unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Timestamp unavailable"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function classificationDetails(value) {
  if (value === "legitimate") return { label: "Legitimate", state: "legitimate" };
  if (value === "potentially_phishing") return { label: "Potentially phishing", state: "phishing" };
  return { label: "No prediction", state: "unknown" };
}

function appendCell(row, text, className = "") {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  cell.textContent = text;
  row.append(cell);
  return cell;
}

function renderRows(scans) {
  const body = byId("history-rows");
  body.replaceChildren();
  for (const scan of scans) {
    const row = document.createElement("tr");

    const websiteCell = appendCell(row, "");
    const url = document.createElement("span");
    url.className = "history-url";
    url.textContent = displayValue(scan.url);
    url.title = displayValue(scan.url);
    websiteCell.append(url);

    const classification = classificationDetails(scan.prediction);
    const classificationCell = appendCell(row, "");
    const badge = document.createElement("span");
    badge.className = "history-class";
    badge.dataset.state = classification.state;
    badge.textContent = classification.label;
    classificationCell.append(badge);

    const risk = typeof scan.risk_score === "number" && Number.isFinite(scan.risk_score) && scan.risk_score >= 0 && scan.risk_score <= 100
      ? `${Number.isInteger(scan.risk_score) ? scan.risk_score : scan.risk_score.toFixed(1)}%`
      : "—";
    appendCell(row, risk);
    appendCell(row, displayValue(scan.https_status, "Unknown").replaceAll("_", " "));
    appendCell(row, formatDate(scan.scanned_at));
    body.append(row);
  }
}

function showLoadError(message) {
  loadingView.hidden = true;
  emptyView.hidden = true;
  tablePanel.hidden = true;
  errorNotice.textContent = message;
  errorNotice.hidden = false;
  byId("history-state").textContent = "Unavailable";
  byId("history-summary").textContent = "Scan history could not be loaded";
  byId("history-updated").textContent = "Check the server connection and refresh to try again.";
}

async function loadHistory() {
  refreshButton.disabled = true;
  refreshButton.setAttribute("aria-busy", "true");
  errorNotice.hidden = true;
  tablePanel.hidden = true;
  emptyView.hidden = true;
  loadingView.hidden = false;
  byId("history-state").textContent = "Loading";

  try {
    const response = await fetch(`/api/statistics?limit=${HISTORY_LIMIT}`, { headers: { Accept: "application/json" } });
    let data;
    try {
      data = await response.json();
    } catch (_error) {
      throw new Error("The scan history API returned an unreadable response.");
    }
    if (!response.ok || !Array.isArray(data.recent_scans)) {
      throw new Error(data.error?.message || "The scan history API could not be reached.");
    }

    const total = Number.isInteger(data.total_scans) && data.total_scans >= 0 ? data.total_scans : data.recent_scans.length;
    const scans = data.recent_scans;
    loadingView.hidden = true;
    byId("history-state").textContent = "Up to date";
    byId("history-summary").textContent = `${total.toLocaleString()} saved ${total === 1 ? "scan" : "scans"}`;
    byId("history-updated").textContent = `Showing ${scans.length.toLocaleString()} most recent ${scans.length === 1 ? "record" : "records"} from SQLite.`;

    if (scans.length === 0) {
      emptyView.hidden = false;
      byId("history-state").textContent = "Empty";
      byId("history-range").textContent = "No records";
      return;
    }

    renderRows(scans);
    const rangeLabel = total > scans.length
      ? `Latest ${scans.length.toLocaleString()} of ${total.toLocaleString()}`
      : `${scans.length.toLocaleString()} saved ${scans.length === 1 ? "scan" : "scans"}`;
    byId("history-range").textContent = rangeLabel;
    tablePanel.hidden = false;
  } catch (error) {
    showLoadError(error instanceof Error ? error.message : "The scan history could not be loaded.");
  } finally {
    refreshButton.disabled = false;
    refreshButton.removeAttribute("aria-busy");
  }
}

refreshButton.addEventListener("click", loadHistory);
loadHistory();
