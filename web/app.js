"use strict";
const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  soap: "S: 45F c/o burning on passing urine and frequency x3/7. No fever, no flank pain, no vaginal discharge.\nO: T 36.8, BP 124/78. Mild suprapubic tenderness, no renal angle tenderness.\nIx: Urinalysis leucocytes 3+, nitrites positive.\nA: Acute cystitis.\nP: Nitrofurantoin 100mg BD x5/7, fluids, review if fever.",
  scribe: "Doctor: What brings you in?\nPatient: My right ear has been painful for two days and I can't hear well from it.\nDoctor: Any discharge, or swimming recently?\nPatient: No swimming. I had a cold last week.\nDoctor: The eardrum is red and bulging. This is an acute middle ear infection, acute otitis media. I'll give you amoxicillin and something for the pain.",
  swahili: "Mgonjwa wa miaka 30 ana homa, kikohozi cha wiki tatu, kutokwa jasho usiku na kupungua uzito. Makohozi: AFB positive.\nUtambuzi: kifua kikuu cha mapafu.\nMpango: kuanza dawa za TB, kupima VVU.",
};
const CHECK = { agree: "Both methods agree", detail: "Check the exact type", review: "Check this one carefully", high: "Likely right", type: "Check the exact type", medium: "Compare before using", low: "Only a guess", none: "No code for this text" };

function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.filter((k) => k !== null && k !== undefined));
  return n;
}
function copyButton(code) {
  const b = el("button", { type: "button", className: "quiet", textContent: "Copy" });
  b.setAttribute("aria-label", `Copy ${code}`);
  b.onclick = async () => {
    try { await navigator.clipboard.writeText(code); b.textContent = "Copied"; }
    catch { b.textContent = "Copy failed"; }
    setTimeout(() => (b.textContent = "Copy"), 1500);
  };
  return b;
}
const link = (c, text) => el("a", { href: c.browser, target: "_blank", rel: "noopener noreferrer", textContent: text });

function render(r) {
  const box = $("result");
  const notice = r.notice ? el("p", { className: "notice", textContent: r.codes.length ? `${r.notice} This answer was made without AI.` : r.notice }) : null;
  const check = el("p", { className: `check ${r.check}` }, el("b", { textContent: CHECK[r.check] }), r.codes.length ? null : r.why);
  if (!r.codes.length) { box.replaceChildren(check, ...(notice ? [notice] : [])); return; }
  const advice = el("div", { className: "others" }, el("h2", { textContent: "Before you use this code" }), el("p", { className: "advice", textContent: r.why }));
  const [top, ...rest] = r.codes;
  const facts = el("dl");
  const fact = (k, v) => facts.append(el("dt", { textContent: k }), el("dd", {}, v));
  if (r.evidence) fact("From the note", el("mark", { textContent: r.evidence }));
  if (r.diagnosis) fact("Condition the AI found", r.diagnosis);
  if (top.matched) fact("Matching WHO term", top.matched);
  if (r.cut) fact("Long note", "The AI read its start, its end and the stated diagnosis, not all of it.");
  fact("Reference", link(top, "Open in the WHO browser"));
  const others = rest.length ? el("div", { className: "others" }, el("h2", { textContent: "Other possibilities" }),
    el("ul", {}, ...rest.map((c) => el("li", {}, el("b", { textContent: c.code }), link(c, c.title), copyButton(c.code))))) : null;
  box.replaceChildren(...[
    el("div", { className: "top" }, el("div", { className: "code", textContent: top.code }), copyButton(top.code)),
    el("p", { className: "title", textContent: top.title }),
    top.path.length ? el("p", { className: "path", textContent: top.path.join(" › ") }) : null,
    check, facts, others, advice, notice].filter(Boolean));
}

async function api(path, options) {
  let res;
  try { res = await fetch(path, options); }
  catch { throw new Error("Could not reach the server. Check your connection and try again."); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Something went wrong. Try again in a moment.");
  return data;
}
const MAX = 12000;
function count() {
  const n = $("text").value.length, over = n > MAX;
  $("count").textContent = n ? `${n.toLocaleString("en")} / 12,000${over ? ", too long" : ""}` : "";
  $("count").classList.toggle("over", over);
  $("sent").hidden = true;
}
async function upload(file) {
  $("error").textContent = "";
  if (file.size > 3e6) { $("error").textContent = "That file is over 3 MB. Upload a smaller one or paste the text."; return; }
  $("pick").disabled = true; $("pick").textContent = "Reading file";
  try {
    const r = await api("/api/extract", { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream" } });
    $("text").value = r.text; count();
    if (r.cut) $("error").textContent = "This file is longer than 12,000 characters, so only the first part was loaded. Check that the diagnosis is in it.";
  }
  catch (e) { $("error").textContent = e.message; }
  $("pick").disabled = false; $("pick").textContent = "Upload a file"; $("file").value = "";
}

$("text").oninput = count;
$("pick").onclick = () => $("file").click();
$("file").onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
for (const type of ["dragover", "dragleave", "drop"]) $("drop").addEventListener(type, (e) => {
  if (type !== "dragleave" && !e.dataTransfer.types.includes("Files")) return;
  e.preventDefault(); $("drop").classList.toggle("over", type === "dragover");
  if (type === "drop" && e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
});
for (const b of document.querySelectorAll("[data-ex]")) b.onclick = () => { $("text").value = EXAMPLES[b.dataset.ex]; count(); $("error").textContent = ""; };
// Shows the note after names and numbers are removed. Nothing goes to the AI company here.
$("show").onclick = async () => {
  const box = $("sent");
  if (!box.hidden) { box.hidden = true; return; }
  try {
    const r = await api("/api/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("text").value }) });
    box.replaceChildren(el("p", { textContent: r.cut ? "This note is long, so the AI gets its start, its end and the stated diagnosis." : "Check that no name is left. If one is, remove it in the note above." }),
      el("pre", { textContent: r.text }));
    box.hidden = false; $("error").textContent = "";
  } catch (e) { $("error").textContent = e.message; }
};
// The server gives no progress figures, so the bar shows activity and not a percentage.
function loading() {
  const text = el("p", { textContent: "Reading your note" });
  const bar = el("div", { className: "progress" }, el("span"));
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-label", "Finding codes");
  $("result").replaceChildren(el("div", { className: "loading" }, text, bar));
  const timers = [setTimeout(() => (text.textContent = "Finding the ICD-11 codes that fit"), 1500),
    setTimeout(() => (text.textContent = "Still working. This can take a few more seconds"), 8000)];
  return () => timers.forEach(clearTimeout);
}

$("form").onsubmit = async (e) => {
  e.preventDefault();
  if ($("go").disabled) return;
  $("error").textContent = "";
  if ($("text").value.trim().length < 8) { $("error").textContent = "Paste a note or upload a file first."; $("text").focus(); return; }
  if ($("text").value.length > MAX) { $("error").textContent = "This note is longer than 12,000 characters. Send one visit at a time."; $("text").focus(); return; }
  const before = [...$("result").childNodes];
  $("go").disabled = true; $("go").textContent = "Finding codes";
  const stop = loading();
  if (matchMedia("(max-width: 820px)").matches) $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  try {
    render(await api("/api/code", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("text").value, ai: $("ai").checked && !$("ai").disabled }) }));
  } catch (err) {
    $("result").replaceChildren(...before);
    $("error").textContent = err.message;
    $("error").scrollIntoView({ block: "nearest" });
  }
  stop();
  $("go").disabled = false; $("go").textContent = "Find codes";
};
api("/api/status").then((s) => {
  if (!s.ai) { $("ai").checked = false; $("ai").disabled = true; $("aihint").textContent = "Not available right now. You can still get codes without it, and the note stays on this server."; }
}).catch(() => {});
