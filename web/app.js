const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const money = (v, d = 0) => "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const cat = (c) => c.replace(/_/g, " ").replace(" pos", " (in store)").replace(" net", " (online)");

async function api(path, opts) {
  const key = sessionStorage.getItem("fraud-key");
  const r = await fetch(path, key ? { ...opts, headers: { ...opts?.headers, "X-API-Key": key } } : opts);
  const body = await r.json().catch(() => ({}));
  if (r.status === 401) $("keybar").hidden = false;
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${r.status})`);
  return body;
}

const send = (path, method, body) => api(path, { method, headers: { "Content-Type": "application/json" }, body: body && JSON.stringify(body) });

$("keybar").onsubmit = (e) => {
  e.preventDefault();
  sessionStorage.setItem("fraud-key", $("key").value.trim());
  $("keybar").hidden = true;
  if (!$("view-rules").hidden) loadRules();
};

for (const t of document.querySelectorAll(".tab")) {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
    document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== `view-${t.dataset.view}`));
    if (t.dataset.view === "policy") initPolicy();
    if (t.dataset.view === "rules") loadRules();
    history.replaceState(null, "", `#${t.dataset.view}`);
  };
}

// ---------------- live ----------------
const handled = new Set();
const seenFeed = new Set();
const seenQueue = new Set();

async function refresh() {
  try {
    const [stats, feed, flagged] = await Promise.all([api("/v1/stats"), api("/v1/decisions?limit=40"), api("/v1/decisions?limit=60&flagged=true")]);
    renderKpis(stats);
    renderFeed(feed);
    renderQueue(flagged.filter((d) => d.action === "review"));
    const r = stats.replay;
    $("replay").disabled = !!(r && r.running);
    if (r) $("replayNote").textContent = r.running ? `Streaming ${r.sent.toLocaleString()} of ${r.total.toLocaleString()} transactions…` : r.error ? `Replay stopped: ${r.error}` : `Replayed ${r.sent.toLocaleString()} transactions. Run again for the next batch.`;
  } catch (e) { $("replayNote").textContent = e.message; }
}

function renderKpis(s) {
  const a = s.by_action;
  const flaggedFraud = a.decline.fraud + a.review.fraud;
  const allFraud = flaggedFraud + a.approve.fraud;
  $("kpis").innerHTML = [
    [s.transactions.toLocaleString(), "transactions scored"],
    [a.decline.n.toLocaleString(), "declined"],
    [a.review.n.toLocaleString(), "sent to review"],
    [allFraud ? `${Math.round((flaggedFraud / allFraud) * 100)}%` : "-", "of known fraud stopped"],
    [(a.decline.labelled - a.decline.fraud).toLocaleString(), "genuine customers declined"],
  ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
}

function outcome(d) {
  if (d.label == null) return '<span class="muted">pending</span>';
  return d.label ? '<span class="fraud">fraud</span>' : '<span class="muted">genuine</span>';
}

function renderFeed(rows) {
  $("feed").innerHTML = rows.map((d) => {
    const fresh = !seenFeed.has(d.txn_id);
    seenFeed.add(d.txn_id);
    return `<tr${fresh ? "" : ' style="animation:none"'}><td>${esc(d.ts.slice(5, 16).replace("T", " "))}</td><td>${esc(d.card)}</td><td>${esc(cat(d.category))}</td><td class="num">${money(d.amount, 2)}</td><td class="num">${(d.p * 100).toFixed(d.p < 0.01 ? 2 : 0)}%</td><td><span class="pill ${d.action}">${d.action}</span>${d.rule ? `<span class="by" title="Rule: ${esc(d.rule.name)}. The model alone would ${d.model_action === "review" ? "send this to review" : `${d.model_action} this`}.">rule</span>` : ""}</td><td>${outcome(d)}</td></tr>`;
  }).join("");
}

function renderQueue(items) {
  if (!items.length) return;
  const key = items.slice(0, 12).map((d) => d.txn_id + handled.has(d.txn_id)).join();
  if (key === renderQueue.last) return; // unchanged: keep the DOM, no re-animation
  renderQueue.last = key;
  $("queue").innerHTML = items.slice(0, 12).map((d) => {
    const fresh = !seenQueue.has(d.txn_id);
    seenQueue.add(d.txn_id);
    return `
    <div class="item ${handled.has(d.txn_id) ? "done" : ""}"${fresh ? "" : ' style="animation:none"'}>
      <div class="row"><span class="amt">${money(d.amount, 2)}</span><span class="pill review">${Math.round(d.p * 100)}% risk</span></div>
      <div class="muted">${esc(cat(d.category))} · ${esc(d.merchant)} · card ${esc(d.card)}</div>
      ${d.rule ? `<div class="muted">Rule: ${esc(d.rule.name)}</div>` : ""}
      <ul>${d.reasons.map((r) => `<li>${esc(r.reason)}</li>`).join("")}</ul>
      <div class="btns"><button class="line" data-id="${esc(d.txn_id)}" data-fraud="1">Fraud</button><button class="line" data-id="${esc(d.txn_id)}" data-fraud="0">Genuine</button><button class="line" data-id="${esc(d.txn_id)}" data-block="${esc(d.card)}">Block card</button></div>
      <div class="note" role="status">expected cost: approve ${money(d.expected_cost.approve, 2)}, decline ${money(d.expected_cost.decline, 2)}</div>
    </div>`;
  }).join("");
  for (const b of $("queue").querySelectorAll("button")) {
    b.onclick = async () => {
      const item = b.closest(".item");
      b.disabled = true;
      try {
        if (b.dataset.block) {
          await send("/v1/rules", "POST", { name: `Blocked card ${b.dataset.block}`, action: "decline", card_of: b.dataset.id });
          b.textContent = "Card blocked";
          return;
        }
        await send("/v1/feedback", "POST", { txn_id: b.dataset.id, fraud: b.dataset.fraud === "1" });
        handled.add(b.dataset.id);
        item.classList.add("done");
      } catch (e) { item.querySelector("[role=status]").textContent = e.message; }
      b.disabled = false;
    };
  }
}

$("replay").onclick = async () => {
  $("replay").disabled = true;
  try { await api("/v1/demo/replay?n=4000&rate=250", { method: "POST" }); } catch (e) { $("replayNote").textContent = e.message; }
};

// ---------------- policy ----------------
const FIELDS = [
  ["chargeback_fee", "Chargeback fee", 0, 100, 1, "$", "Paid on every fraud let through, on top of the amount."],
  ["decline_fixed", "Cost of declining a real customer", 0, 60, 1, "$", "Support calls, abandoned baskets, churn."],
  ["decline_margin", "Margin lost on a declined sale", 0, 0.5, 0.01, "%", "Share of the amount you would have earned."],
  ["review_cost", "Analyst time per review", 0, 30, 0.5, "$", ""],
  ["review_capacity", "Reviews per day", 0, 400, 5, "", "0 means no review team: approve or decline only."],
];
let explorer = null;
let costs = null;

async function initPolicy() {
  if (explorer) return;
  [explorer, costs] = await Promise.all([api("/v1/explorer"), api("/v1/policy")]);
  $("costs").innerHTML = FIELDS.map(([k, label, min, max, step, unit, help]) => `
    <label><span class="lab">${label}<output id="o-${k}"></output></span>
    <input type="range" name="${k}" min="${min}" max="${max}" step="${step}" value="${costs[k]}">
    ${help ? `<small>${help}</small>` : ""}</label>`).join("");
  $("costs").oninput = () => { for (const [k] of FIELDS) costs[k] = Number($("costs").elements[k].value); update(); };
  update();
}

function fmt(k, v) {
  const f = FIELDS.find((x) => x[0] === k);
  return f[5] === "$" ? money(v, v % 1 ? 1 : 0) : f[5] === "%" ? `${Math.round(v * 100)}%` : v;
}

function simulate(mode) {
  const { p, y, amount, day, w, days } = explorer;
  const c = costs, n = p.length;
  const act = new Uint8Array(n); // 0 approve 1 review 2 decline
  if (mode === "threshold") {
    for (let i = 0; i < n; i++) act[i] = p[i] >= 0.5 ? 2 : 0;
  } else if (mode === "policy") {
    const cand = [];
    for (let i = 0; i < n; i++) {
      const loss = amount[i] + c.chargeback_fee;
      const ca = p[i] * loss, cd = (1 - p[i]) * (c.decline_fixed + c.decline_margin * amount[i]);
      const cr = c.review_cost + (1 - p[i]) * c.review_friction + p[i] * (1 - c.review_catch) * loss;
      const best = ca <= cd ? 0 : 2;
      act[i] = best;
      if (cr < Math.min(ca, cd) && c.review_capacity > 0) cand.push([day[i], Math.min(ca, cd) - cr, i]);
    }
    cand.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    let d = -1, used = 0;
    for (const [dd, , i] of cand) { if (dd !== d) { d = dd; used = 0; } if (used < c.review_capacity) { act[i] = 1; used++; } }
  }
  let fraudLoss = 0, declineCost = 0, reviewCost = 0, stopped = 0, fraudTotal = 0, genuineDeclined = 0, genuine = 0, reviews = 0;
  for (let i = 0; i < n; i++) {
    const loss = amount[i] + c.chargeback_fee;
    if (y[i]) {
      fraudTotal += amount[i];
      if (act[i] === 0) fraudLoss += loss;
      else if (act[i] === 1) { fraudLoss += (1 - c.review_catch) * loss; stopped += c.review_catch * amount[i]; }
      else stopped += amount[i];
    } else {
      genuine += w[i];
      if (act[i] === 2) { declineCost += w[i] * (c.decline_fixed + c.decline_margin * amount[i]); genuineDeclined += w[i]; }
      if (act[i] === 1) reviewCost += c.review_friction;
    }
    if (act[i] === 1) { reviewCost += c.review_cost; reviews++; }
  }
  return { total: fraudLoss + declineCost + reviewCost, fraudLoss, declineCost, reviewCost, stoppedShare: stopped / fraudTotal, per10k: (genuineDeclined / genuine) * 1e4, reviewsPerDay: reviews / days };
}

function update() {
  for (const [k] of FIELDS) $(`o-${k}`).textContent = fmt(k, costs[k]);
  const rows = [["No model, approve everything", simulate("none")], ["Decline when risk is over 50%", simulate("threshold")], ["Expected-cost policy", simulate("policy")]];
  const max = rows[0][1].total;
  $("compare").innerHTML = rows.map(([label, r]) => `
    <div class="bar"><div class="lbl"><span>${label}</span><b>${money(r.total)}</b></div>
    <div class="stack"><i class="fl" style="width:${(r.fraudLoss / max) * 100}%"></i><i class="fd" style="width:${(r.declineCost / max) * 100}%"></i><i class="rv" style="width:${(r.reviewCost / max) * 100}%"></i></div></div>`).join("") +
    `<div class="legend"><span><i style="background:var(--accent)"></i>fraud let through</span><span><i style="background:var(--ink)"></i>real customers declined</span><span><i style="background:var(--amber)"></i>reviews</span><span>over ${Math.round(explorer.days)} days</span></div>`;
  const pol = rows[2][1], thr = rows[1][1];
  $("policyKpis").innerHTML = [
    [money(thr.total - pol.total), "cheaper than a 50% cut-off"],
    [`${(pol.stoppedShare * 100).toFixed(1)}%`, "of fraud value stopped"],
    [pol.per10k.toFixed(1), "genuine declines per 10,000"],
    [pol.reviewsPerDay.toFixed(1), "reviews a day"],
    [money(max - pol.total), "saved vs no model"],
  ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
}

$("apply").onclick = async () => {
  try {
    await api("/v1/policy", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(costs) });
    $("applied").textContent = "Live decisions now use these costs.";
  } catch (e) { $("applied").textContent = e.message; }
};

// ---------------- rules ----------------
const CATEGORIES = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel"];
const WINDOW = { "1h": "hour", "24h": "day", "7d": "week" };
const form = $("ruleForm");
form.elements.category.innerHTML = '<option value="">any</option>' + CATEGORIES.map((c) => `<option value="${c}">${esc(cat(c))}</option>`).join("");

function readRule() {
  const v = (k) => form.elements[k].value.trim();
  const lines = (k) => v(k).split("\n").map((s) => s.trim()).filter(Boolean);
  const when = {};
  for (const k of ["merchants", "cards"]) if (lines(k).length) when[k] = lines(k);
  if (v("category")) when.categories = [v("category")];
  for (const k of ["amount_over", "amount_under", "count_over", "spend_over"]) if (v(k)) when[k] = Number(v(k));
  for (const k of ["risk_over", "risk_under"]) if (v(k)) when[k] = Number(v(k)) / 100;
  if ("count_over" in when || "spend_over" in when) when.window = v("window");
  return { action: v("action"), when };
}

function describe(w) {
  const some = (list) => list.slice(0, 3).join(", ") + (list.length > 3 ? ` and ${list.length - 3} more` : "");
  const risk = (p) => `${+(p * 100).toFixed(2)}%`;
  return [
    w.cards && `card ${some(w.cards)}`,
    w.merchants && `merchant ${some(w.merchants)}`,
    w.categories && some(w.categories.map(cat)),
    w.amount_over != null && `amount over ${money(w.amount_over, w.amount_over % 1 ? 2 : 0)}`,
    w.amount_under != null && `amount under ${money(w.amount_under, w.amount_under % 1 ? 2 : 0)}`,
    w.risk_over != null && `risk over ${risk(w.risk_over)}`,
    w.risk_under != null && `risk under ${risk(w.risk_under)}`,
    w.count_over != null && `more than ${w.count_over} payments in the last ${WINDOW[w.window]}`,
    w.spend_over != null && `more than ${money(w.spend_over)} spent in the last ${WINDOW[w.window]}`,
  ].filter(Boolean).join(", ");
}

async function loadRules() {
  let rules;
  try { rules = await api("/v1/rules"); } catch (e) { $("rules").innerHTML = `<p class="note">${esc(e.message)}</p>`; return; }
  $("rules").innerHTML = rules.map((r) => `
    <div class="rule ${r.live ? "" : "off"}">
      <div><span class="pill ${r.action}">${r.action}</span> <b>${esc(r.name)}</b>
        <div class="muted">${esc(describe(r.when))}</div>
        <div class="note">${r.decided.toLocaleString()} decided: ${r.fraud} fraud, ${r.genuine} genuine, ${r.decided - r.fraud - r.genuine} pending${r.expires_at ? ` · ${new Date(r.expires_at) > new Date() ? "ends" : "ended"} ${esc(new Date(r.expires_at).toLocaleString())}` : ""}</div></div>
      <div class="btns"><button class="line" data-id="${r.id}" data-on="${r.enabled ? 0 : 1}">${r.enabled ? "Turn off" : "Turn on"}</button><button class="line" data-id="${r.id}" data-del="1">Delete</button></div>
    </div>`).join("") || '<p class="note">No rules. The model decides every payment.</p>';
  for (const b of $("rules").querySelectorAll("button")) {
    b.onclick = async () => {
      try {
        if (b.dataset.del) await send(`/v1/rules/${b.dataset.id}`, "DELETE");
        else await send(`/v1/rules/${b.dataset.id}`, "PATCH", { enabled: b.dataset.on === "1" });
      } catch (e) { $("ruleNote").textContent = e.message; }
      loadRules();
    };
  }
}

$("tryRule").onclick = async () => {
  $("ruleNote").textContent = "";
  try {
    const t = await send("/v1/rules/test", "POST", readRule());
    $("ruleTest").hidden = false;
    $("ruleTest").innerHTML = [
      [`${t.matched.toLocaleString()} / ${t.checked.toLocaleString()}`, "past payments matched"],
      [t.changed.toLocaleString(), "decisions it changes"],
      [t.fraud.toLocaleString(), "were fraud"],
      [t.genuine.toLocaleString(), "were genuine"],
      [money(t.amount), "total amount"],
    ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
  } catch (e) { $("ruleNote").textContent = e.message; }
};

form.onsubmit = async (e) => {
  e.preventDefault();
  const hours = Number(form.elements.hours.value);
  const rule = { ...readRule(), name: form.elements.name.value.trim() };
  if (hours) rule.expires_at = new Date(Date.now() + hours * 3600e3).toISOString();
  try {
    await send("/v1/rules", "POST", rule);
    $("ruleNote").textContent = `"${rule.name}" is on.`;
    form.reset();
    $("ruleTest").hidden = true;
    loadRules();
  } catch (err) { $("ruleNote").textContent = err.message; }
};

refresh();
setInterval(refresh, 1200);
if (["#policy", "#rules"].includes(location.hash)) document.querySelector(`[data-view="${location.hash.slice(1)}"]`).click();
