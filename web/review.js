"use strict";
// What the coder decided about each condition. It lives in this page only: nothing here is sent
// anywhere, and it is gone when the page closes. The download is the only copy.
const Review = {
  start(result) {
    return result.conditions.map((x) => ({
      suggested: x.codes[0], code: x.codes[0].code, title: x.codes[0].title, browser: x.codes[0].browser,
      decision: "open", check: x.check, words: x.evidence || x.words || "" }));
  },
  set(row, c, decision) { row.code = c.code; row.title = c.title; row.browser = c.browser; row.decision = decision; },
  accept(row) { this.set(row, row.suggested, "accepted"); },
  change(row, c) { this.set(row, c, c.code === row.suggested.code ? "accepted" : "changed"); },
  reject(row) { this.set(row, row.suggested, "rejected"); },
  reopen(row) { this.set(row, row.suggested, "open"); },
  add(rows, c) {
    if (rows.some((r) => r.code === c.code && r.decision !== "rejected")) return false;
    rows.push({ suggested: null, code: c.code, title: c.title, decision: "added", check: "", words: "" });
    return true;
  },
  final(rows) {
    return [...new Set(rows.filter((r) => ["accepted", "changed", "added"].includes(r.decision)).map((r) => r.code))];
  },
  progress(rows) { return { done: rows.filter((r) => r.decision !== "open").length, total: rows.length }; },
  csv(rows) {
    // A cell that starts with = + - or @ would run as a formula in a spreadsheet.
    const cell = (v) => {
      const s = /^[=+\-@\t\r]/.test(v) ? `'${v}` : v;
      return /[",\r\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
    };
    const lines = rows.map((r) => {
      const kept = !["open", "rejected"].includes(r.decision);
      return [kept ? r.code : "", kept ? r.title : "", r.decision === "open" ? "not checked" : r.decision,
        r.suggested?.code ?? "", r.suggested?.title ?? "", r.check, r.words].map(cell).join(",");
    });
    return "\ufeff" + ["final_code,final_title,decision,suggested_code,suggested_title,how_sure,words_in_note", ...lines].join("\r\n") + "\r\n";
  },
};
