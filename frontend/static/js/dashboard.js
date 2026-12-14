"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("scan-form");
const scanButton = byId("scan-button");
const urlInput = byId("url-input");
const scanProgress = byId("scan-progress");
const scanResults = byId("scan-results");
const resultMessage = byId("result-message");
const resultState = byId("result-state");

async function readJson(response) {
  try {
    return await response.json();
  } catch (_error) {
    return { status: "error", error: { code: "invalid_response", message: "The server returned an unreadable response." } };
  }
}

function setText(id, value) {
  byId(id).textContent = value;
}

function finiteNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function displayValue(value, fallback = "Not available") {
  if (value === null || value === undefined || value === "") return fallback;
  return String(value);
}

function modelFamilyLabel(value) {
  if (value === "url_only") return "URL-only";
  if (value === "certificate_aware") return "Certificate-aware";
  return "";
}

function formatDate(value, options = { dateStyle: "medium", timeStyle: "short" }) {
  if (typeof value !== "string" || !value) return "Not available";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Not available" : new Intl.DateTimeFormat(undefined, options).format(date);
}

function resetResultDetails() {
  setText("result-url", "");
  setText("classification-value", "Not available");
  byId("classification-value").parentElement.dataset.state = "unknown";
  setText("model-name-value", "Model status unavailable");
  setText("https-status", "Unknown");
  setText("certificate-issuer", "Not available");
  setText("certificate-validity", "Not available");
  setText("certificate-verification", "Not checked");
  setText("certificate-signature", "Not available");
  setText("certificate-public-key", "Not available");
  setText("domain-name", "Not available");
  setText("domain-age", "Not available");
  setText("domain-registrar", "Not available");
  setText("dns-status", "Not checked");
  setText("subdomain-count", "Not available");
  setText("dns-record-summary", "Not available");
  byId("tls-error").hidden = true;
  byId("url-feature-list").replaceChildren();
  byId("importance-list").replaceChildren();
  byId("risk-card").hidden = true;
  byId("risk-unavailable").hidden = true;
  byId("confidence-card").hidden = true;
  resultMessage.hidden = true;
}

function showNotice(message, kind = "warning") {
  resultMessage.textContent = message;
  resultMessage.dataset.kind = kind;
  resultMessage.hidden = false;
}

function setResultPill(label, state) {
  resultState.textContent = label;
  resultState.dataset.state = state;
}

function renderClassification(data) {
  const value = data.classification;
  const card = byId("classification-value").parentElement;
  if (value === "Legitimate" || value === "Potentially Phishing") {
    setText("classification-value", value);
    card.dataset.state = value === "Legitimate" ? "legitimate" : "phishing";
    setResultPill(value, value === "Legitimate" ? "legitimate" : "phishing");
  } else if (data.status === "model_not_trained") {
    setText("classification-value", "Model not trained");
    card.dataset.state = "unknown";
    setResultPill("No prediction", "warning");
  } else {
    setText("classification-value", "Not available");
    card.dataset.state = "unknown";
    setResultPill("Analysis unavailable", "warning");
  }
  const modelName = data.model_name ? String(data.model_name).replaceAll("_", " ") : "Model unavailable";
  const family = modelFamilyLabel(data.model_family);
  setText("model-name-value", family ? `${family} · ${modelName}` : modelName);
}

function renderScores(data) {
  const risk = data.risk_score;
  if (finiteNumber(risk) && risk >= 0 && risk <= 100) {
    byId("risk-card").hidden = false;
    byId("risk-unavailable").hidden = true;
    setText("risk-value", String(Number.isInteger(risk) ? risk : risk.toFixed(1)));
    byId("risk-ring").style.setProperty("--score-angle", `${risk * 3.6}deg`);
    byId("risk-ring").style.background = "conic-gradient(#62a0ff var(--score-angle), #263346 0)";
    setText("risk-label", "Model-provided score");
  } else if (data.status === "complete") {
    byId("risk-card").hidden = true;
    byId("risk-unavailable").hidden = false;
  }

  const confidence = data.confidence;
  if (finiteNumber(confidence) && confidence >= 0 && confidence <= 100) {
    byId("confidence-card").hidden = false;
    setText("confidence-value", `${Number.isInteger(confidence) ? confidence : confidence.toFixed(1)}%`);
  }
}

function issuerText(issuer) {
  if (!issuer || typeof issuer !== "object") return "Not available";
  const values = Object.entries(issuer).flatMap(([key, entries]) => {
    const list = Array.isArray(entries) ? entries : [entries];
    return list.filter((entry) => entry !== null && entry !== undefined).map((entry) => `${key}: ${entry}`);
  });
  return values.length ? values.join(" · ") : "Not available";
}

function renderCertificate(data) {
  const tls = data.tls_analysis && typeof data.tls_analysis === "object" ? data.tls_analysis : null;
  const certificate = data.certificate_details && typeof data.certificate_details === "object" ? data.certificate_details : null;
  const https = data.https_status;
  const httpsLabels = { available: "HTTPS available", unavailable: "HTTPS unavailable", unknown: "Unknown" };
  setText("https-status", httpsLabels[https] || "Unknown");

  if (!certificate) {
    setText("certificate-issuer", "Certificate not available");
    setText("certificate-validity", "Certificate status unknown");
  } else {
    setText("certificate-issuer", issuerText(certificate.issuer));
    let validity = "Certificate status unknown";
    if (certificate.is_expired === true) validity = "Expired";
    else if (certificate.is_currently_valid === true) validity = "Valid";
    else if (certificate.is_currently_valid === false) validity = "Not currently valid";
    const start = formatDate(certificate.valid_from);
    const expiry = formatDate(certificate.expires_at);
    if (start !== "Not available" || expiry !== "Not available") validity += ` · ${start} – ${expiry}`;
    setText("certificate-validity", validity);
    setText("certificate-signature", displayValue(certificate.signature_algorithm));
    const publicKey = certificate.public_key;
    setText("certificate-public-key", publicKey?.type ? `${publicKey.type}${finiteNumber(publicKey.size_bits) ? ` · ${publicKey.size_bits} bits` : ""}` : "Not available");
  }

  const verification = tls?.verification;
  if (verification?.verified === true) setText("certificate-verification", "Verified");
  else if (!verification || verification.status === "not_checked") setText("certificate-verification", "Not checked");
  else setText("certificate-verification", String(verification.status || "Verification failed").replaceAll("_", " "));

  const tlsError = tls?.error?.message;
  if (tlsError) {
    const errorNode = byId("tls-error");
    errorNode.textContent = `TLS check: ${tlsError}`;
    errorNode.hidden = false;
  }
}

function renderDomain(domain) {
  if (!domain || typeof domain !== "object") return;
  setText("domain-name", displayValue(domain.name));
  setText("domain-age", finiteNumber(domain.age_days) ? `${domain.age_days} days` : "Not available");
  const registration = domain.registration_info || {};
  const registrar = registration.registrar;
  setText("domain-registrar", Array.isArray(registrar) ? registrar.join(", ") : displayValue(registrar));
  setText("dns-status", displayValue(domain.dns_resolution?.status, "Not checked").replaceAll("_", " "));
  setText("subdomain-count", finiteNumber(domain.number_of_subdomains) ? String(domain.number_of_subdomains) : "Not available");
  const records = domain.dns_resolution?.records;
  const recordCounts = records && typeof records === "object"
    ? Object.entries(records).filter(([, values]) => Array.isArray(values) && values.length > 0).map(([type, values]) => `${type}: ${values.length}`)
    : [];
  setText("dns-record-summary", recordCounts.length ? recordCounts.join(" · ") : (domain.dns_resolution?.status === "resolved" ? "No records returned" : "Not available"));
}

const URL_FEATURES = [
  ["URL length", "total_url_length", "number"],
  ["Domain length", "domain_length", "number"],
  ["Subdomains", "number_of_subdomains", "number"],
  ["Dots in domain", "number_of_dots", "number"],
  ["Hyphens in domain", "number_of_hyphens", "number"],
  ["HTTPS in URL", "uses_https", "boolean"],
  ["HTTPS supported", "https_supported", "boolean"],
  ["IP address host", "uses_ip_address", "boolean"],
  ["At symbol", "has_at_symbol", "boolean"],
  ["URL shortener", "uses_url_shortener", "boolean"],
  ["Special characters", "special_character_count", "number"],
  ["Suspicious keywords", "suspicious_keywords", "list"],
  ["URL patterns", "suspicious_patterns", "list"],
];

function featureDisplay(value, type) {
  if (type === "boolean") {
    if (value === true || value === 1) return "Yes";
    if (value === false || value === 0) return "No";
    return "Not available";
  }
  if (type === "list") return Array.isArray(value) ? (value.length ? value.join(", ") : "None detected") : "Not available";
  return value === null || value === undefined ? "Not available" : String(value);
}

function renderUrlFeatures(features, domain, httpsStatus) {
  const container = byId("url-feature-list");
  container.replaceChildren();
  if (!features || typeof features !== "object") {
    const empty = document.createElement("p");
    empty.className = "empty-inline";
    empty.textContent = "No URL feature data available.";
    container.append(empty);
    return;
  }
  for (const [label, key, type] of URL_FEATURES) {
    let value = features[key];
    if (key === "number_of_subdomains" && value === undefined) value = domain?.number_of_subdomains;
    if (key === "https_supported") value = httpsStatus === "available" ? true : httpsStatus === "unavailable" ? false : undefined;
    const item = document.createElement("div");
    item.className = "feature-item";
    const name = document.createElement("span");
    name.textContent = label;
    const result = document.createElement("strong");
    result.textContent = featureDisplay(value, type);
    item.append(name, result);
    container.append(item);
  }
}

function renderImportance(data) {
  const container = byId("importance-list");
  container.replaceChildren();
  const items = Array.isArray(data.important_contributing_features) ? data.important_contributing_features : [];
  const isGlobal = data.feature_importance_scope === "global_model_importance";
  setText("importance-caption", isGlobal ? "Model-wide importance; not a per-scan explanation" : "No feature attribution is available for this model");
  const usable = items.filter((item) => item && typeof item.feature === "string" && finiteNumber(item.importance) && item.importance >= 0);
  if (!usable.length) {
    const empty = document.createElement("p");
    empty.className = "empty-inline";
    empty.textContent = "Not available for this model.";
    container.append(empty);
    return;
  }
  const max = Math.max(...usable.map((item) => item.importance), Number.EPSILON);
  for (const item of usable.slice(0, 5)) {
    const row = document.createElement("div");
    row.className = "importance-row";
    const name = document.createElement("span");
    name.className = "importance-name";
    name.textContent = item.feature.replaceAll("_", " ");
    const track = document.createElement("span");
    track.className = "importance-track";
    const fill = document.createElement("span");
    fill.className = "importance-fill";
    fill.style.width = `${Math.max(0, Math.min(100, (item.importance / max) * 100))}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "importance-value";
    value.textContent = `${(item.importance * 100).toFixed(1)}%`;
    row.append(name, track, value);
    container.append(row);
  }
}

function renderScan(data) {
  resetResultDetails();
  scanResults.hidden = false;
  setText("result-url", displayValue(data.url, ""));
  renderClassification(data);
  renderScores(data);
  renderCertificate(data);
  renderDomain(data.domain_information);
  renderUrlFeatures(data.url_features, data.domain_information, data.https_status);
  renderImportance(data);

  if (data.status === "model_not_trained") {
    showNotice(data.message || "No trained model is available. No prediction was generated.");
  } else if (data.status === "model_unavailable") {
    showNotice(data.message || "The configured model could not be loaded.", "error");
  } else if (data.analysis_error) {
    showNotice(`Some network-backed signals could not be collected: ${data.analysis_error.message || data.analysis_error.code}. The missing values are not treated as phishing evidence.`);
  }
}

function setCount(id, value) {
  setText(id, Number.isInteger(value) && value >= 0 ? value.toLocaleString() : "—");
}

function renderHistory(scans) {
  const tbody = byId("recent-scans");
  tbody.replaceChildren();
  if (!Array.isArray(scans) || scans.length === 0) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.className = "empty-table";
    cell.colSpan = 4;
    cell.textContent = "No scan history is available yet.";
    row.append(cell);
    tbody.append(row);
    return;
  }
  for (const scan of scans) {
    const row = document.createElement("tr");
    const website = document.createElement("td");
    const url = document.createElement("span");
    url.className = "history-url";
    url.textContent = displayValue(scan.url);
    url.title = displayValue(scan.url);
    const timestamp = document.createElement("span");
    timestamp.className = "history-date";
    timestamp.textContent = formatDate(scan.scanned_at);
    website.append(url, timestamp);

    const classification = document.createElement("td");
    const badge = document.createElement("span");
    const state = scan.prediction === "legitimate" ? "legitimate" : scan.prediction === "potentially_phishing" ? "phishing" : "unknown";
    badge.className = "history-class";
    badge.dataset.state = state;
    badge.textContent = state === "legitimate" ? "Legitimate" : state === "phishing" ? "Potentially phishing" : "No prediction";
    classification.append(badge);

    const risk = document.createElement("td");
    risk.textContent = finiteNumber(scan.risk_score) && scan.risk_score >= 0 && scan.risk_score <= 100 ? `${scan.risk_score}%` : "—";
    const https = document.createElement("td");
    https.textContent = displayValue(scan.https_status, "Unknown").replaceAll("_", " ");
    row.append(website, classification, risk, https);
    tbody.append(row);
  }
}

function renderDistribution(stats) {
  const legitimate = Number.isInteger(stats.legitimate_scans) && stats.legitimate_scans >= 0 ? stats.legitimate_scans : 0;
  const phishing = Number.isInteger(stats.potentially_phishing_scans) && stats.potentially_phishing_scans >= 0 ? stats.potentially_phishing_scans : 0;
  const total = legitimate + phishing;
  const hasActualClassifications = Number.isInteger(total) && total > 0;
  byId("distribution-chart").hidden = !hasActualClassifications;
  byId("chart-empty").hidden = hasActualClassifications;
  if (!hasActualClassifications) return;

  setCount("classified-total", total);
  setCount("chart-legitimate", legitimate);
  setCount("chart-phishing", phishing);
  const legitimatePercent = legitimate / total;
  const phishingPercent = phishing / total;
  const circumference = 2 * Math.PI * 52;
  const legitimateLength = legitimatePercent * circumference;
  const phishingLength = phishingPercent * circumference;
  const legitimateArc = byId("legitimate-arc");
  const phishingArc = byId("phishing-arc");

  legitimateArc.setAttribute("stroke-dasharray", `${legitimateLength} ${circumference - legitimateLength}`);
  legitimateArc.setAttribute("stroke-dashoffset", "0");
  phishingArc.setAttribute("stroke-dasharray", `${phishingLength} ${circumference - phishingLength}`);
  phishingArc.setAttribute("stroke-dashoffset", String(-legitimateLength));
  byId("legitimate-percent").textContent = `${(legitimatePercent * 100).toFixed(1)}%`;
  byId("phishing-percent").textContent = `${(phishingPercent * 100).toFixed(1)}%`;
  byId("legitimate-tooltip").textContent = `Legitimate: ${legitimate.toLocaleString()} (${(legitimatePercent * 100).toFixed(1)}%)`;
  byId("phishing-tooltip").textContent = `Potentially phishing: ${phishing.toLocaleString()} (${(phishingPercent * 100).toFixed(1)}%)`;
  byId("detection-chart").setAttribute(
    "aria-label",
    `Detection distribution: ${legitimate.toLocaleString()} legitimate scans and ${phishing.toLocaleString()} potentially phishing scans.`
  );
}

async function loadHealth() {
  const indicator = byId("health-indicator");
  try {
    const response = await fetch("/api/health", { headers: { Accept: "application/json" } });
    const data = await readJson(response);
    if (!response.ok || data.database === "unavailable") throw new Error("Service unavailable");
    const model = data.model || {};
    byId("service-status").textContent = "Online";
    byId("service-status").dataset.state = "ready";
    indicator.dataset.state = model.available ? "ready" : "warning";
    const family = modelFamilyLabel(model.family);
    byId("health-title").textContent = model.available
      ? `Model ready · ${family ? `${family} · ` : ""}${model.name || "trained"}`
      : "Model not trained";
    byId("health-detail").textContent = model.available ? "Prediction service available" : "Analysis details remain available";
  } catch (_error) {
    byId("service-status").textContent = "Unavailable";
    byId("service-status").dataset.state = "error";
    indicator.dataset.state = "error";
    byId("health-title").textContent = "Service unavailable";
    byId("health-detail").textContent = "Could not check API health";
  }
}

async function loadStatistics() {
  const refresh = byId("refresh-stats");
  refresh.disabled = true;
  try {
    const response = await fetch("/api/statistics", { headers: { Accept: "application/json" } });
    const data = await readJson(response);
    if (!response.ok) throw new Error(data.error?.message || "Could not load scan history.");
    setCount("total-scans", data.total_scans);
    setCount("legitimate-scans", data.legitimate_scans);
    setCount("phishing-scans", data.potentially_phishing_scans);
    byId("total-scans-note").textContent = Number.isInteger(data.total_scans) && data.total_scans === 0 ? "No scans recorded yet" : "Saved in the local scan database";
    const scans = Array.isArray(data.recent_scans) ? data.recent_scans : [];
    if (scans.length) {
      setText("recent-activity", formatDate(scans[0].scanned_at, { month: "short", day: "numeric" }));
      setText("recent-activity-note", formatDate(scans[0].scanned_at));
    } else {
      setText("recent-activity", "—");
      setText("recent-activity-note", "No scans recorded");
    }
    renderDistribution(data);
    renderHistory(scans);
    setText("history-updated", `Showing ${scans.length} most recent ${scans.length === 1 ? "scan" : "scans"} from the local database.`);
  } catch (_error) {
    ["total-scans", "legitimate-scans", "phishing-scans", "recent-activity"].forEach((id) => setText(id, "—"));
    setText("total-scans-note", "Statistics unavailable");
    setText("recent-activity-note", "History could not be loaded");
    byId("distribution-chart").hidden = true;
    byId("chart-empty").hidden = false;
    byId("chart-empty").querySelector("strong").textContent = "Statistics unavailable";
    byId("chart-empty").querySelector("p").textContent = "The scan history API could not be reached.";
    renderHistory([]);
    setText("history-updated", "Scan history is temporarily unavailable.");
  } finally {
    refresh.disabled = false;
  }
}

function showInputError(message) {
  scanResults.hidden = false;
  resetResultDetails();
  scanResults.hidden = false;
  setResultPill("Input required", "warning");
  showNotice(message, "error");
  urlInput.setAttribute("aria-invalid", "true");
  urlInput.focus();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const url = urlInput.value.trim();
  if (!url) {
    showInputError("Enter a website URL to begin analysis.");
    return;
  }
  let parsed;
  try {
    parsed = new URL(url);
  } catch (_error) {
    showInputError("Enter a valid complete URL, such as https://example.com.");
    return;
  }
  if (!["http:", "https:"].includes(parsed.protocol) || !parsed.hostname || parsed.username || parsed.password) {
    showInputError("Use a complete HTTP or HTTPS URL without embedded credentials.");
    return;
  }

  urlInput.removeAttribute("aria-invalid");
  scanButton.disabled = true;
  scanProgress.hidden = false;
  scanResults.hidden = true;
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await readJson(response);
    if (data.status === "error") {
      scanResults.hidden = false;
      resetResultDetails();
      scanResults.hidden = false;
      setText("result-url", url);
      setResultPill(data.error?.code === "ssrf_blocked" ? "Target blocked" : "Request error", "warning");
      showNotice(data.error?.message || "The scan request could not be completed.", "error");
    } else {
      renderScan(data);
    }
    await loadStatistics();
  } catch (_error) {
    scanResults.hidden = false;
    resetResultDetails();
    scanResults.hidden = false;
    setText("result-url", url);
    setResultPill("Service unavailable", "warning");
    showNotice("Could not connect to the analysis service. Check the server and try again.", "error");
  } finally {
    scanButton.disabled = false;
    scanProgress.hidden = true;
  }
});

urlInput.addEventListener("input", () => urlInput.removeAttribute("aria-invalid"));
byId("refresh-stats").addEventListener("click", loadStatistics);
loadHealth();
loadStatistics();
