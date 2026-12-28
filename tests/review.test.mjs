// node --test tests/review.test.mjs   (no packages needed)
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const page = vm.createContext({});
vm.runInContext(readFileSync(new URL("../web/review.js", import.meta.url), "utf8") + ";this.Review = Review", page);
const { Review } = page;
const plain = (x) => JSON.parse(JSON.stringify(x));

const code = (c, title) => ({ code: c, title });
const found = () => ({ conditions: [
  { codes: [code("BA00.Z", "Essential hypertension, unspecified")], check: "named", words: "HTN" },
  { codes: [code("FA25.0", "Primary gout"), code("FA25.2Z", "Gout, unspecified")], check: "low", evidence: "gout, big toe", words: "" },
  { codes: [code("CA40.Z", "Pneumonia, organism unspecified")], check: "mentioned", words: "pneumonia" }] });

test("nothing is decided until the coder decides", () => {
  const rows = Review.start(found());
  assert.deepEqual(plain(Review.progress(rows)), { done: 0, total: 3 });
  assert.deepEqual(plain(Review.final(rows)), []);
});

test("accept, change, reject and add give the final codes", () => {
  const rows = Review.start(found());
  Review.accept(rows[0]);
  Review.change(rows[1], code("FA25.2Z", "Gout, unspecified"));
  Review.reject(rows[2]);
  Review.add(rows, code("5A11", "Type 2 diabetes mellitus"));
  assert.deepEqual(plain(Review.final(rows)), ["BA00.Z", "FA25.2Z", "5A11"]);
  assert.deepEqual(rows.map((r) => r.decision), ["accepted", "changed", "rejected", "added"]);
  assert.deepEqual(plain(Review.progress(rows)), { done: 4, total: 4 });
});

test("a decision can be taken back, and the first suggestion returns", () => {
  const rows = Review.start(found());
  Review.change(rows[1], code("FA25.2Z", "Gout, unspecified"));
  Review.reopen(rows[1]);
  assert.equal(rows[1].decision, "open");
  assert.equal(rows[1].code, "FA25.0");
});

test("a changed code brings its own link", () => {
  const rows = Review.start(found());
  Review.change(rows[0], { ...code("5A11", "Type 2 diabetes mellitus"), browser: "https://icd.who.int/5A11" });
  assert.equal(rows[0].browser, "https://icd.who.int/5A11");
});

test("changing to the suggested code is the same as accepting it", () => {
  const rows = Review.start(found());
  Review.change(rows[0], code("BA00.Z", "Essential hypertension, unspecified"));
  assert.equal(rows[0].decision, "accepted");
});

test("the same code is not added or listed twice", () => {
  const rows = Review.start(found());
  Review.accept(rows[0]);
  assert.equal(Review.add(rows, code("BA00.Z", "Essential hypertension, unspecified")), false);
  Review.change(rows[1], code("BA00.Z", "Essential hypertension, unspecified"));
  assert.deepEqual(plain(Review.final(rows)), ["BA00.Z"]);
});

test("a rejected code can be added back", () => {
  const rows = Review.start(found());
  Review.reject(rows[2]);
  assert.equal(Review.add(rows, code("CA40.Z", "Pneumonia, organism unspecified")), true);
  assert.deepEqual(plain(Review.final(rows)), ["CA40.Z"]);
});

test("the file holds what was suggested, what was decided and the words it came from", () => {
  const rows = Review.start(found());
  Review.change(rows[1], code("FA25.2Z", "Gout, unspecified"));
  const file = Review.csv(rows), lines = file.slice(1).split("\r\n");
  assert.equal(file[0], "\ufeff");   // tells Excel that the file is UTF-8, for Hindi and Arabic
  assert.equal(lines[0], "final_code,final_title,decision,suggested_code,suggested_title,how_sure,words_in_note");
  assert.equal(lines[1], ',,not checked,BA00.Z,"Essential hypertension, unspecified",named,HTN');
  assert.equal(lines[2], 'FA25.2Z,"Gout, unspecified",changed,FA25.0,Primary gout,low,"gout, big toe"');
});

test("words from a note cannot run as a formula in a spreadsheet", () => {
  const rows = Review.start({ conditions: [{ codes: [code("BA00.Z", "x")], check: "named", words: '=HYPERLINK("http://x","y")' }] });
  assert.ok(Review.csv(rows).includes(`"'=HYPERLINK(""http://x"",""y"")"`));
});
