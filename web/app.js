"use strict";
const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  soap: "S: 45F c/o burning on passing urine and frequency x3/7. No fever, no flank pain, no vaginal discharge.\nO: T 36.8, BP 124/78. Mild suprapubic tenderness, no renal angle tenderness.\nIx: Urinalysis leucocytes 3+, nitrites positive.\nA: Acute cystitis.\nP: Nitrofurantoin 100mg BD x5/7, fluids, review if fever.",
  scribe: "Doctor: What brings you in?\nPatient: My right ear has been painful for two days and I can't hear well from it.\nDoctor: Any discharge, or swimming recently?\nPatient: No swimming. I had a cold last week.\nDoctor: The eardrum is red and bulging. This is an acute middle ear infection, acute otitis media. I'll give you amoxicillin and something for the pain.",
  swahili: "Mgonjwa wa miaka 30 ana homa, kikohozi cha wiki tatu, kutokwa jasho usiku na kupungua uzito. Makohozi: AFB positive.\nUtambuzi: kifua kikuu cha mapafu.\nMpango: kuanza dawa za TB, kupima VVU.",
};
const CHECK = { agree: "Two methods agree", detail: "Check the detail", review: "Needs a careful check", none: "No match" };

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
  const check = el("p", { className: `check ${r.check}` }, el("b", { textContent: CHECK[r.check] }), r.why);
  const notice = r.notice ? el("p", { className: "notice", textContent: `${r.notice} This answer is from word search, without AI.` }) : null;
  if (!r.codes.length) { box.replaceChildren(check, ...(notice ? [notice] : [])); return; }
  const [top, ...rest] = r.codes;
  const facts = el("dl");
  const fact = (k, v) => facts.append(el("dt", { textContent: k }), el("dd", {}, v));
  if (r.evidence) fact("From the note", el("mark", { textContent: r.evidence }));
  if (r.diagnosis) fact("Read by the AI as", r.diagnosis);
  if (top.matched) fact("Closest WHO term", top.matched);
  fact("Reference", link(top, "Open in the WHO browser"));
  const others = rest.length ? el("div", { className: "others" }, el("h2", { textContent: "Other possibilities" }),
    el("ul", {}, ...rest.map((c) => el("li", {}, el("b", { textContent: c.code }), link(c, c.title), copyButton(c.code))))) : null;
  box.replaceChildren(...[
    el("div", { className: "top" }, el("div", { className: "code", textContent: top.code }), copyButton(top.code)),
    el("p", { className: "title", textContent: top.title }),
    top.path.length ? el("p", { className: "path", textContent: top.path.join(" › ") }) : null,
    check, facts, others, notice].filter(Boolean));
}

async function api(path, options) {
  let res;
  try { res = await fetch(path, options); }
  catch { throw new Error("Could not reach the server. Check your connection and try again."); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Something went wrong. Try again in a moment.");
  return data;
}
function count() {
  const n = $("text").value.length;
  $("count").textContent = n ? `${n.toLocaleString("en")} / 12,000` : "";
}
async function upload(file) {
  $("error").textContent = "";
  if (file.size > 3e6) { $("error").textContent = "That file is over 3 MB. Upload a smaller one or paste the text."; return; }
  $("pick").disabled = true; $("pick").textContent = "Reading file";
  try { $("text").value = (await api("/api/extract", { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream" } })).text; count(); }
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
$("form").onsubmit = async (e) => {
  e.preventDefault();
  $("error").textContent = "";
  if ($("text").value.trim().length < 8) { $("error").textContent = "Paste a note or upload a file first."; $("text").focus(); return; }
  $("go").disabled = true; $("go").textContent = "Reading note"; $("result").classList.add("busy");
  try {
    render(await api("/api/code", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("text").value, ai: $("ai").checked && !$("ai").disabled }) }));
    if (matchMedia("(max-width: 820px)").matches) $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  } catch (err) { $("error").textContent = err.message; }
  $("go").disabled = false; $("go").textContent = "Find codes"; $("result").classList.remove("busy");
};
api("/api/status").then((s) => {
  if (!s.ai) { $("ai").checked = false; $("ai").disabled = true; $("aihint").textContent = "Not available right now. Word search still works, and the note stays on this server."; }
}).catch(() => {});
