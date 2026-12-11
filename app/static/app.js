"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ------------------------------------------------------------------ state
let threadId = localStorage.getItem("threadId") || null;
let llmActive = false;
const roleSel = $("#role");
const tokenInput = $("#jury-token");
roleSel.value = localStorage.getItem("role") || "participant";
tokenInput.value = sessionStorage.getItem("juryToken") || "";

function role() { return roleSel.value; }
function syncRole() {
  tokenInput.classList.toggle("hidden", role() !== "jury");
  localStorage.setItem("role", role());
}
roleSel.addEventListener("change", syncRole);
tokenInput.addEventListener("input", () => sessionStorage.setItem("juryToken", tokenInput.value));
syncRole();

// ------------------------------------------------------------------ api helper
async function api(path, { method = "GET", body, jury = false } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (jury || role() === "jury") headers["X-Jury-Token"] = tokenInput.value;
  const res = await fetch(path, { method, headers, body: body ? JSON.stringify(body) : undefined });
  let data = null;
  try { data = await res.json(); } catch { /* empty */ }
  if (!res.ok) {
    let msg = data && data.detail ? data.detail : res.statusText;
    if (Array.isArray(msg)) msg = msg.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("; ");
    throw new Error(msg);
  }
  return data;
}

// Tiny, safe markdown: escape first, then **bold**, *italic*, `code`, lists, paragraphs.
function md(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*]+?)\*/g, "$1<i>$2</i>")
    .replace(/`(.+?)`/g, "<code>$1</code>");
  for (const line of lines) {
    const m = line.match(/^\s*(?:-|\d+\.)\s+(.*)/);
    if (m) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${inline(m[1])}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    if (line.trim()) html += `<p>${inline(line)}</p>`;
  }
  if (inList) html += "</ul>";
  return html;
}

// ------------------------------------------------------------------ tabs
$$("#tabs button").forEach((b) => b.addEventListener("click", () => {
  $$("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${b.dataset.tab}`));
  const loaders = { teams: loadTeams, submissions: loadSubs, jury: loadBoard, audit: loadAudit, workflows: loadWorkflows };
  loaders[b.dataset.tab]?.();
}));

// ------------------------------------------------------------------ agent chat
const chat = $("#chat");
function addMsg(kind, html) {
  const div = document.createElement("div");
  div.className = `msg ${kind}`;
  div.innerHTML = html;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function renderTrace(r) {
  const v = r.validation || {};
  const tools = (r.tool_results || []).map((t) => `
    <div class="tool">
      <span class="name">${esc(t.tool)}</span>
      <span class="${t.result.ok ? "st-ok" : "st-err"}">${t.result.ok ? "✓ ok" : "✗ " + esc(t.result.error)}</span>
      <pre>${esc(JSON.stringify(t.args))}</pre>
    </div>`).join("");
  const crit = [];
  if (v.success_criteria_met !== undefined) crit.push(`Success criteria met: <b>${v.success_criteria_met ? "yes" : "no"}</b>`);
  if (v.stopped_reason) crit.push(`Stopped: ${esc(v.stopped_reason)}`);
  if (v.missing) crit.push(`Missing info: ${esc(v.missing.join(", "))}`);
  if (v.denied) crit.push("Permission denied for this role");
  if (r.awaiting_approval) crit.push("<b>Waiting for your approval</b>");
  $("#trace").innerHTML = `
    <h3>Understood goal</h3><p class="small">${esc(r.current_task)}</p>
    <p class="small muted">Intent: <b>${esc(r.intent)}</b> · Planner: ${esc(r.llm_mode)} · Role: ${esc(r.role)}</p>
    ${r.llm_error ? `<p class="small err">⚠ ${esc(r.llm_error)} Used the offline planner instead.</p>` : ""}
    <h3>Plan</h3><ol>${(r.plan || []).map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>—</li>"}</ol>
    <h3>Tool calls</h3>${tools || "<p class='muted small'>None</p>"}
    <h3>Validation</h3><p class="small">${crit.join("<br>") || "—"}</p>`;
}

function renderApproval(r) {
  const box = $("#approval");
  const a = r.awaiting_approval;
  if (!a) { box.classList.add("hidden"); box.innerHTML = ""; return; }
  box.classList.remove("hidden");
  box.innerHTML = `<b>⚠ Approval needed</b><p class="small">${esc(a.question)}</p>
    ${a.actions.map((x) => `<div class="tool"><span class="name">${esc(x.tool)}</span> — ${esc(x.description)}<pre>${esc(JSON.stringify(x.args))}</pre></div>`).join("")}
    <div class="actions"><button id="approve-yes">Approve</button><button id="approve-no" class="danger">Reject</button></div>`;
  $("#approve-yes").onclick = () => decide(true);
  $("#approve-no").onclick = () => decide(false);
}

function handleAgentResult(r) {
  threadId = r.thread_id;
  localStorage.setItem("threadId", threadId);
  renderTrace(r);
  renderApproval(r);
  if (r.awaiting_approval) addMsg("sys", "The agent paused before a critical action — please approve or reject below.");
  else if (r.final_output) addMsg("bot", md(r.final_output));
}

async function decide(approved) {
  $$("#approval button").forEach((b) => (b.disabled = true));
  addMsg("sys", approved ? "You approved the action." : "You rejected the action.");
  try { handleAgentResult(await api("/api/agent/approve", { method: "POST", body: { thread_id: threadId, approved } })); }
  catch (e) { addMsg("bot", `<span class="err">${esc(e.message)}</span>`); }
}

$("#chat-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  addMsg("user", esc(text));
  const thinking = addMsg("sys", llmActive
    ? "Agent is planning and working… (the Mistral plan allows 2 requests/minute, so this can take up to a minute)"
    : "Agent is planning and working…");
  $("#send").disabled = true;
  try {
    const r = await api("/api/agent/chat", { method: "POST", body: { message: text, thread_id: threadId, role: role() } });
    thinking.remove();
    handleAgentResult(r);
  } catch (e) {
    thinking.remove();
    addMsg("bot", `<span class="err">${esc(e.message)}</span>`);
  } finally { $("#send").disabled = false; }
});
$("#chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); }
});
$$(".chip:not(.wf-ex)").forEach((c) => c.addEventListener("click", () => { $("#chat-input").value = c.dataset.ex; $("#chat-input").focus(); }));
$("#new-thread").addEventListener("click", () => {
  threadId = null; localStorage.removeItem("threadId");
  chat.innerHTML = ""; $("#trace").innerHTML = "<p class='muted'>No run yet.</p>"; renderApproval({});
  addMsg("sys", "New conversation started.");
});

async function restoreHistory() {
  if (!threadId) { addMsg("bot", md("Hi! I'm the **Challenge Concierge**. Tell me your goal — register, form a team, prepare a submission, or (jury) score and run selection.")); return; }
  try {
    const h = await api(`/api/agent/history/${threadId}`);
    if (!h.length) throw new Error("empty");
    for (const m of h) {
      if (m.role === "user") addMsg("user", esc(m.content));
      else if (m.role === "assistant") addMsg("bot", md(m.content));
    }
  } catch { threadId = null; localStorage.removeItem("threadId"); restoreHistory(); }
}

// ------------------------------------------------------------------ forms
function formData(form) {
  const o = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    o[el.name] = el.type === "checkbox" ? el.checked : el.type === "number" ? (el.value === "" ? null : Number(el.value)) : el.value.trim();
  }
  return o;
}
function bindForm(id, handler) {
  const form = $(id);
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const out = $(".result", form);
    const btn = $("button[type=submit]", form);
    btn.disabled = true;
    try { out.innerHTML = `<div class="ok">${await handler(formData(form), form)}</div>`; }
    catch (e) { out.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
    finally { btn.disabled = false; }
  });
}

bindForm("#form-register", async (d, f) => {
  const p = await api("/api/participants", { method: "POST", body: d });
  f.reset();
  return `Registered ${esc(p.full_name)} (${esc(p.email)}) as participant #${p.id}. Fee: 0.`;
});
bindForm("#form-status", async (d) => {
  const s = await api(`/api/participants/status?email=${encodeURIComponent(d.email)}`);
  const subs = s.submissions.map((x) => `<li>#${x.id} ${esc(x.title)} — ${pill(x.status)} ${esc(x.stage)}</li>`).join("");
  return `<b>${esc(s.participant.full_name)}</b> · ${esc(s.participant.category)} · ${esc(s.participant.project_stage)}<br>
    Team: ${s.team ? esc(s.team.name) + " (" + esc(s.team.role) + ")" : "none"}<ul>${subs || "<li>No submissions</li>"}</ul>`;
});
bindForm("#form-team", async (d) => {
  const t = await api("/api/teams", { method: "POST", body: d });
  loadTeams();
  return `Team "${esc(t.name)}" created.`;
});
bindForm("#form-member", async (d) => {
  const t = await api(`/api/teams/${encodeURIComponent(d.team)}/members`, { method: "POST", body: { email: d.email } });
  loadTeams();
  return `Team "${esc(t.name)}" now has ${t.members.length} members.`;
});
bindForm("#form-submission", async (d, f) => {
  const s = await api("/api/submissions", { method: "POST", body: d });
  loadSubs();
  f.reset();
  const c = s.completeness;
  return `Draft #${s.id} saved. ${c.complete ? "Ready to finalise." : "Still missing: " + esc(c.missing.concat(c.invalid_urls, c.non_english_fields).join(", "))}`;
});
bindForm("#form-score", async (d) => {
  const s = await api("/api/jury/scores", { method: "POST", body: d, jury: true });
  loadBoard();
  return `Saved: total ${s.total}/30 for #${s.submission_id}.`;
});

// ------------------------------------------------------------------ lists
const pill = (s) => `<span class="pill ${esc(s)}">${esc(s)}</span>`;

async function loadTeams() {
  try {
    const teams = await api("/api/teams");
    $("#teams-list").innerHTML = teams.length ? `<table><tr><th>Team</th><th>Category</th><th>Members</th></tr>${teams.map((t) =>
      `<tr><td>${esc(t.name)}</td><td>${esc(t.category)}</td><td>${t.members.map((m) => `${esc(m.full_name)}${m.role === "lead" ? " ★" : ""}`).join(", ")} <span class="muted">(${t.members.length}/6)</span></td></tr>`).join("")}</table>`
      : "<p class='muted'>No teams yet.</p>";
  } catch (e) { $("#teams-list").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

async function loadSubs() {
  try {
    const subs = await api("/api/submissions");
    $("#subs-list").innerHTML = subs.length ? `<table><tr><th>#</th><th>Title</th><th>Team</th><th>Status</th><th>Stage</th><th></th></tr>${subs.map((s) =>
      `<tr><td>${s.id}</td><td>${esc(s.title)}<div class="muted small">${esc(s.category)}</div></td><td>${esc(s.team_name || "—")}</td><td>${pill(s.status)}</td><td>${esc(s.stage)}</td>
       <td>${s.status === "draft" ? `<button data-fin="${s.id}">Finalise</button>` : ""}</td></tr>`).join("")}</table>`
      : "<p class='muted'>No submissions yet.</p>";
    $$("[data-fin]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm(`Finalise submission #${b.dataset.fin}? It will be locked for judging.`)) return;
      try { await api(`/api/submissions/${b.dataset.fin}/finalize`, { method: "POST" }); loadSubs(); }
      catch (e) { alert(e.message); }
    }));
  } catch (e) { $("#subs-list").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

async function loadBoard() {
  try {
    const [stats, board] = await Promise.all([api("/api/stats"), api("/api/leaderboard")]);
    const st = [["Participants", stats.participants], ["Teams", stats.teams], ["Final submissions", stats.submissions_final],
      ["Drafts", stats.submissions_draft], ["Scores", stats.scores]];
    $("#stats").innerHTML = st.map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join("");
    $("#board").innerHTML = board.length ? `<table><tr><th>Rank</th><th>Submission</th><th>Stage</th><th>Impact</th><th>Technical</th><th>Business</th><th>Avg total</th><th>Scores</th></tr>${board.map((r, i) =>
      `<tr><td>${i + 1}</td><td>#${r.id} ${esc(r.title)}<div class="muted small">${esc(r.team_name || "individual")} · ${esc(r.category)}</div></td><td>${esc(r.stage)}</td>
      <td>${r.avg_impact ?? "—"}</td><td>${r.avg_technical ?? "—"}</td><td>${r.avg_business ?? "—"}</td><td><b>${r.avg_total ?? "—"}</b></td><td>${r.num_scores}</td></tr>`).join("")}</table>`
      : "<p class='muted'>No final submissions yet.</p>";
  } catch (e) { $("#board").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

async function advance(preview) {
  const from = $("#advance-from").value;
  const out = $("#advance-result");
  try {
    if (preview) {
      const p = await api(`/api/jury/advance/preview?from_stage=${from}`, { jury: true });
      out.innerHTML = `<div>${p.selected.length}/${p.slots} would advance to <b>${esc(p.to_stage)}</b>: ${p.selected.map((s) => "#" + s.id).join(", ") || "none"}.
        ${p.unscored.length ? `<br><span class="muted">${p.unscored.length} unscored submission(s) stay in stage.</span>` : ""}</div>`;
    } else {
      if (!confirm(`Advance top submissions from "${from}"? This cannot be undone.`)) return;
      const r = await api("/api/jury/advance", { method: "POST", body: { from_stage: from }, jury: true });
      out.innerHTML = `<div class="ok">Advanced ${r.advanced.length} to ${esc(r.to_stage)}; ${r.not_selected.length} not selected.</div>`;
      loadBoard();
    }
  } catch (e) { out.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}
$("#preview-advance").addEventListener("click", () => advance(true));
$("#do-advance").addEventListener("click", () => advance(false));

async function loadAudit() {
  try {
    const rows = await api("/api/audit?limit=150", { jury: true });
    $("#audit-list").innerHTML = rows.length ? `<table><tr><th>Time (UTC)</th><th>Event</th><th>Detail</th></tr>${rows.map((r) =>
      `<tr><td class="small">${esc(r.created_at)}</td><td>${esc(r.event)}</td><td><pre>${esc(r.detail)}</pre></td></tr>`).join("")}</table>`
      : "<p class='muted'>No entries.</p>";
  } catch (e) { $("#audit-list").innerHTML = `<p class="err">${esc(e.message)} — switch role to Jury and enter the token.</p>`; }
}

$("#refresh-teams").addEventListener("click", loadTeams);
$("#refresh-subs").addEventListener("click", loadSubs);
$("#refresh-board").addEventListener("click", loadBoard);
$("#refresh-audit").addEventListener("click", loadAudit);

// ------------------------------------------------------------------ workflow builder
let wfDraft = null;     // last generated (unsaved) workflow: {spec, role, requirement}
let wfRun = null;       // {workflow, thread_id}

function flowHtml(steps, trace) {
  const byStep = Object.fromEntries((trace || []).map((t) => [t.step, t]));
  return `<div class="flow">${steps.map((s, i) => {
    const t = byStep[s.id];
    const cls = ["wf-step", s.critical ? "critical" : "", t ? (t.ok && !t.check ? "ok" : "fail") : ""].join(" ");
    const status = t ? (t.ok ? (t.check ? `<span class="st-err">✗ ${esc(t.check)}</span>` : `<span class="st-ok">✓ ok</span>`)
      : `<span class="st-err">✗ ${esc(t.error)}</span>`) : "";
    return `${i ? '<div class="arrow">↓</div>' : ""}<div class="${cls}">
      <b>${esc(s.id)}</b> <span class="name">${esc(s.tool)}</span>${s.critical ? '<span class="tag warn">needs approval</span>' : ""} ${status}
      <div class="muted">${esc(s.description)}</div>
      <pre>${esc(JSON.stringify(t ? t.args : s.args))}</pre></div>`;
  }).join("")}</div>`;
}

function inputsHtml(inputs) {
  if (!inputs.length) return "<p class='muted small'>No inputs: the workflow runs as is.</p>";
  return `<ul class="small">${inputs.map((i) => `<li><code>${esc(i.name)}</code> — ${esc(i.description)}${i.required ? "" : " <span class='muted'>(optional)</span>"}</li>`).join("")}</ul>`;
}

function renderDraft(out) {
  const spec = out.spec;
  const modeNote = out.mode === "llm" ? `Designed by the LLM` : out.mode === "offline-fallback"
    ? `<span class="err">⚠ ${esc(out.llm_error)} Used the offline designer instead.</span>` : "Designed by the offline (keyword) designer";
  $("#wf-draft").innerHTML = `
    <p class="small muted">${modeNote} · role: ${esc(out.role)}</p>
    ${out.warnings.length ? `<ul class="warnings">${out.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
    <label>Name<input id="wf-name" value="${esc(spec.name)}"></label>
    <label>Description<input id="wf-desc" value="${esc(spec.description)}"></label>
    <h3 class="small muted">INPUTS (asked for on every run)</h3>${inputsHtml(spec.inputs)}
    <h3 class="small muted">STEPS</h3>${flowHtml(spec.steps)}
    <details><summary>Edit the workflow definition (JSON)</summary>
      <textarea id="wf-json" class="json" rows="14">${esc(JSON.stringify(spec, null, 2))}</textarea></details>
    <button id="wf-save" type="button">Save workflow agent</button> <span id="wf-save-msg" class="small"></span>`;
  $("#wf-save").onclick = saveDraft;
}

$("#wf-generate").addEventListener("click", async () => {
  const requirement = $("#wf-requirement").value.trim();
  if (!requirement) return;
  const btn = $("#wf-generate");
  btn.disabled = true;
  $("#wf-draft").innerHTML = `<p class="muted small">${llmActive ? "The LLM is designing the workflow… (rate limits can make this take up to a minute)" : "Designing the workflow…"}</p>`;
  try {
    const out = await api("/api/workflows/generate", { method: "POST", body: { requirement, role: role() } });
    wfDraft = { ...out, requirement };
    renderDraft(out);
  } catch (e) { $("#wf-draft").innerHTML = `<div class="err">${esc(e.message)}</div>`; }
  finally { btn.disabled = false; }
});
$$(".wf-ex").forEach((c) => c.addEventListener("click", () => { $("#wf-requirement").value = c.dataset.ex; $("#wf-requirement").focus(); }));

async function saveDraft() {
  const msg = $("#wf-save-msg");
  let spec;
  try { spec = JSON.parse($("#wf-json").value); } catch (e) { msg.innerHTML = `<span class="err">Invalid JSON: ${esc(e.message)}</span>`; return; }
  spec.name = $("#wf-name").value.trim() || spec.name;
  spec.description = $("#wf-desc").value.trim();
  try {
    const wf = await api("/api/workflows", { method: "POST", body: { spec, requirement: wfDraft.requirement, role: wfDraft.role } });
    msg.innerHTML = `<span class="ok">Saved as workflow #${wf.id}.</span>${wf.warnings.length ? ` <span class="muted">${esc(wf.warnings.join(" "))}</span>` : ""}`;
    await loadWorkflows();
    openRun(wf);
  } catch (e) { msg.innerHTML = `<span class="err">${esc(e.message)}</span>`; }
}

async function loadWorkflows() {
  try {
    const list = await api("/api/workflows");
    $("#wf-list").innerHTML = list.length ? list.map((w) => `
      <div class="wf-item"><div><b>#${w.id} ${esc(w.name)}</b>${w.role === "jury" ? '<span class="tag">jury</span>' : ""}
        <div class="muted small">${esc(w.description)}</div>
        <div class="small">${w.spec.steps.map((s) => `<code>${esc(s.tool)}</code>`).join(" → ")}</div></div>
        <div class="actions"><button data-wf-run="${w.id}">Run</button>${role() === "jury" ? `<button class="ghost" data-wf-del="${w.id}">Delete</button>` : ""}</div></div>`).join("")
      : "<p class='muted'>No workflow agents yet. Describe one on the left.</p>";
    $$("[data-wf-run]").forEach((b) => b.addEventListener("click", async () => openRun(await api(`/api/workflows/${b.dataset.wfRun}`))));
    $$("[data-wf-del]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm(`Delete workflow #${b.dataset.wfDel}?`)) return;
      try { await api(`/api/workflows/${b.dataset.wfDel}`, { method: "DELETE", jury: true }); loadWorkflows(); }
      catch (e) { alert(e.message); }
    }));
  } catch (e) { $("#wf-list").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}
$("#refresh-wf").addEventListener("click", loadWorkflows);

function openRun(wf) {
  wfRun = { workflow: wf, thread_id: null };
  const box = $("#wf-run");
  box.classList.remove("hidden");
  const field = (i) => `<label>${esc(i.description)}${i.required || /optional/i.test(i.description) ? "" : " (optional)"}
    <input name="${esc(i.name)}" ${i.type === "integer" ? 'type="number"' : ""} ${i.required ? "required" : ""}></label>`;
  box.innerHTML = `<h2>Run: ${esc(wf.spec.name)}</h2>
    ${wf.role === "jury" ? "<p class='small muted'>Jury workflow: needs the Jury role and token.</p>" : ""}
    <form id="wf-run-form" class="form">${wf.spec.inputs.map(field).join("")}
      <button type="submit">Run workflow agent</button></form>
    <div id="wf-run-out"></div>`;
  $("#wf-run-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const inputs = {};
    for (const el of ev.target.elements) if (el.name && el.value.trim() !== "") inputs[el.name] = el.value.trim();
    const btn = $("button[type=submit]", ev.target);
    btn.disabled = true;
    try { renderRun(await api(`/api/workflows/${wf.id}/run`, { method: "POST", body: { inputs }, jury: wf.role === "jury" })); }
    catch (e) { $("#wf-run-out").innerHTML = `<div class="err">${esc(e.message)}</div>`; }
    finally { btn.disabled = false; }
  });
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderRun(r) {
  wfRun.thread_id = r.thread_id;
  const a = r.awaiting_approval;
  $("#wf-run-out").innerHTML = `
    <p class="small muted">Run ${esc(r.thread_id)} · status: <b>${esc(r.status)}</b></p>
    ${flowHtml(wfRun.workflow.spec.steps, r.trace)}
    ${a ? `<div class="approval"><b>⚠ Approval needed</b><p class="small">${esc(a.question)}</p>
      ${a.actions.map((x) => `<div class="tool"><span class="name">${esc(x.tool)}</span> — ${esc(x.description)}<pre>${esc(JSON.stringify(x.args))}</pre></div>`).join("")}
      <div class="actions"><button id="wf-yes">Approve</button><button id="wf-no" class="danger">Reject</button></div></div>` : ""}
    ${r.final_output ? `<div class="msg bot">${md(r.final_output)}</div>` : ""}`;
  if (a) {
    const decideWf = async (approved) => {
      $$("#wf-run-out .approval button").forEach((b) => (b.disabled = true));
      try {
        renderRun(await api(`/api/workflows/runs/${r.thread_id}/approve`, { method: "POST", body: { approved }, jury: wfRun.workflow.role === "jury" }));
      } catch (e) { $("#wf-run-out").insertAdjacentHTML("beforeend", `<div class="err">${esc(e.message)}</div>`); }
    };
    $("#wf-yes").onclick = () => decideWf(true);
    $("#wf-no").onclick = () => decideWf(false);
  }
}

// ------------------------------------------------------------------ init
(async function init() {
  try {
    const [h, info] = await Promise.all([api("/api/health"), api("/api/info")]);
    llmActive = h.llm_mode.startsWith("llm");
    $("#mode-badge").textContent = h.llm_mode.startsWith("llm") ? `LLM: ${h.provider} · ${h.model}` : "Planner: offline (rule-based)";
    const opt = (v) => `<option>${esc(v)}</option>`;
    $$(".sel-category").forEach((s) => (s.innerHTML = info.categories.map(opt).join("")));
    $$(".sel-stage").forEach((s) => (s.innerHTML = info.project_stages.map(opt).join("")));
  } catch (e) { $("#mode-badge").textContent = "API unavailable"; }
  restoreHistory();
})();
