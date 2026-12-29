"""Find every condition a note names, by looking each clause up in WHO's own terms.

retrieve.py scores a whole note and gives its main code. A visit often covers three or four
conditions, and a whole-note score blends them. Here a clause must contain every word of a WHO
term, close together: "fatty liver" is found in "US = fatty liver", never in "liver, fatty meals".
The rules below then drop what is named but is not a condition of this visit.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .mms import MMS
from .retrieve import Retriever
from .negation import fold
from .text import _SPOKEN_DX, _WORD, ABBREV, clean, gloss, tokens

MAX_WORDS, MAX_REPEATS = 6, 20
GAP = 2                      # words that may stand between the words of a term
TITLE_SHARE = 0.15           # and a single word must carry this much of the code's own title
ONE_WORD = 5.0               # a single word lighter than this ("fever", "skin") names nothing
NOT_A_CONDITION = {"23", "24", "25", "26"}   # causes, visits, special purposes, traditional medicine
SYMPTOMS = "21"
TOO_WIDE = re.compile(r"infection,|diseases|allergic or hypersensitivity|respiratory diseases|other ")   # says next to nothing
NEEDS_STATING = {"18", "20", "22"}   # pregnancy, malformations, injuries: too easily named in passing

_CLAUSE = re.compile(r"[\n;?!।؟:,]+|\.(?!\d)|\s[-–]+>?\s|->|\s[+/]\s")
_LABEL_A = r"(?:a|a/p|ax|assessment|assessment (?:and|&) plan|imp|impression|impression (?:and|&) plan|dx|dg|ddx|diagnos[a-z]*|hd|hd e conduta|problems?|tathmini|utambuzi|التشخيص|निदान)"
_LABEL_X = r"(?:s|o|p|rx|tx|plan|plano|cat|subjective|objective|hpi|hda|ef|exam|o/e|labs?|ix|investigations|meds|pmh|treatment|management|mpango|الخطة|योजना)"
_HEAD = re.compile(rf"(?:(?<=\n)|(?<=[.;]\s)|(?<=\|\s)|^)[ \t]*(?:(?P<a>{_LABEL_A})|(?P<x>{_LABEL_X}))[ \t]*(?::|-(?=\s)|(?=\n)|(?<=dx)\s)", re.M)
# Past, or somebody else's: the whole sentence is about that.
_KIN = r"(?:mother|father|mum|mom|dad|brother|sister|uncle|aunt|cousin|grand(?:mother|father|parents?|ma|pa)|pere|mere|padre|madre|pai|mae|vater|mutter)"
_NOT_NOW = re.compile(
    r"\b(?:history of|hx of|h/o|previous(?!ly)|previously (?:had|treated)|fully recovered|family (?:history|hx)|fam hx|fhx|fh(?!\s*\d)|antecedent\w*|"
    rf"{_KIN}(?:['’]s\b|\s(?:also |who |\w+ )?(?:has|had|have|died|is|was|with|a eu|avait|tiene|tuvo|tem|teve|hat|hatte)\b)|"
    r"treated (?:for|once|twice|before)|last (?:wk|week|month|year) for|warned|"
    r"(?:return|come back|back|call|seek help|go to) (?:\w+ ){0,4}if|counsell?ed (?:about|on|re))\b|\u091a\u093e\u091a\u093e|"
    r"^[^,]*,? (?:now |fully |completely )?resolved\s*$")
_YEAR, _STILL = re.compile(r"\bin (?:19|20)\d\d\b"), re.compile(r"\b(?:diagnos\w*|dx|since|known|still|ongoing|on)\b")
# Named only as a worry, a vaccine, a test or a possibility: true of the clause, not of the sentence.
_ONLY_NAMED = re.compile(r"\b(?:jabs?|vaccin\w*|risk|screen\w*|worried|scared|afraid|to prevent|in case|if|si|signs?|"
                         r"suspected|suspicion|possible|possibly|counsell?\w*|"
                         r"test\w*|serolog\w*|neg|negative|normal\w*|no known|referral|ni \d+|gota (?:espessa|gruesa))\b|डर")
# A test or a vaccine names an illness without saying that the patient has it, unless a result follows.
_PLANNED = re.compile(r"\b(?:tests?|testing|screen\w*|jabs?|vaccin\w*|immuni[sz]\w*|kupima|apimwe|apime|chanjo|d[eé]pist\w*|pruebas?|cribado|vacuna\w*|"
                      r"rastrei\w*|teste|vacina\w*|impf\w*)\b|जा[ंँ]च|टेस्ट|टीका|فحص|تحليل|لقاح|تطعيم")
_RESULT = re.compile(r"\d|\bpositi|\b(?:tested|shows?|showed|showing|confirm\w*|reveal\w*|detected|reactive|abnormal|raised|failed|chanya)\b|पॉजिटिव|सकारात्मक|ايجابي|إيجابي")
# "This looks like gastroenteritis, since his cousin had it too": still the diagnosis.
_VERDICT = re.compile(r"\b(?:this is|this looks like|my assessment|consistent with|i think|diagnosis is)\b|" + rf"^\W*{_LABEL_A}\s*:")
_UNSURE = re.compile(r"^\W*(?:\w+\s*:\s*)?(?:\?|(?:suspected|possible|possibly|query)\b)")
_MAYBE = re.compile(r"(?:(?<=[\s:,(])|^)\?\s*(?=[^\W\d_])")                      # "?PE"
_SPOKEN = re.compile(_SPOKEN_DX.pattern + r"|\b(?:that's|that is|you're|i'd call it)\s+([^.?!\n]+)", re.I)
_ITEM = re.compile(r"^[ \t]*(?:[-•*]|\d+[ \t]*[.)/])?[ \t]*([^\n.:;]{2,60}?)[ \t]*(?:\s[-–]+>?\s|:\s|->).{8,}$", re.M)
_AGE = re.compile(r"\b(\d{1,2})\s*(?:-?\s*(?:years?|yrs?|yr)[- ]?(?:old)?|y/?o|[mf]\b|ans|anos|jahre|साल|वर्ष|سنة)|\b(?:h|f|homme|femme)\s(\d\d) ans")
_QUESTION = re.compile(r"(?:^|(?<=[.!?؟।\n:]))[^.!?؟।\n:]*+[?؟]")


@dataclass
class Mention:
    code: str
    weight: float
    ids: frozenset[int]
    stated: bool                      # stands in the assessment, or the doctor says "this is ..."
    clause: str
    others: list[str] = field(default_factory=list)
    words: str = ""                   # as the note itself writes it


def _elsewhere(sentence: str) -> bool:
    """Is this sentence (folded) about the past, a relative or a warning, not about today's patient?"""
    sentence = re.sub(r"\([^)]*\)", " ", sentence)       # "deafness, likely genetic (family hx)" is about the patient
    return bool(_NOT_NOW.search(sentence) or _YEAR.search(sentence) and not _STILL.search(sentence))


def only_planned(clause: str) -> bool:
    return bool(_PLANNED.search(clause)) and not _RESULT.search(clause)


def not_the_patients(quote: str) -> bool:
    """Do these words of the note only plan a test, or speak of the past, a relative or a warning?"""
    said = clean(quote)
    return _elsewhere(fold(said)) or all(only_planned(c) or only_planned(fold(c)) for c in _CLAUSE.split(said) if c.strip())


def about_today(text: str, sure: bool) -> str:
    """The note without those sentences, for the whole-note search. The whole note if nothing is left.
    `sure`: the note states a condition, so sentences that only suspect one can go too."""
    parts = re.split(r"(\n|[.;](?!\d))", text)

    def drop(p: str) -> bool:
        return not _VERDICT.search(p) and (_elsewhere(p) or sure and bool(_UNSURE.search(p)))
    kept = "".join(p for i, p in enumerate(parts) if i % 2 or not drop(fold(p)))
    return kept if len(re.findall(r"\w+", kept)) > 1 else text


def _forms(w: str) -> list[str]:
    """Arabic writes "the" and "for the" as part of the word."""
    m = re.fullmatch(r"و?(?:ال|لل|بال)(\w{3,})", w)
    if m:
        return [w, m.group(1), "ال" + m.group(1)]
    if "\u0600" <= w[0] <= "\u06ff":
        return [w, "ال" + w]
    return [w, w[:-1]] if w.endswith("es") else [w]       # migraines, headaches


def _closest(places: list[list[int]]) -> list[int]:
    """One position per word, chosen so that the words stand as close together as they can."""
    tries = [sorted({min(ps, key=lambda p: abs(p - start)) for ps in places}) for start in min(places, key=len)]
    return min(tries, key=lambda at: at[-1] - at[0])


def clauses(text: str) -> list[tuple[str, bool, int]]:
    """(clause, is it part of the assessment, sentence number) for cleaned text."""
    text = _QUESTION.sub(" ", _MAYBE.sub("possible ", text))
    marks = [(0, 0, False)] + [(m.start(), m.end(), bool(m.group("a"))) for m in _HEAD.finditer(text)]
    # "HTN - swap to ...", one to a line, is a problem list even without a heading.
    heads = [m.span(1) for m in _ITEM.finditer(text) if not _HEAD.match(m.group(0).strip())]
    heads = heads if len(heads) > 1 else []
    out, n = [], 0
    for (_, start, stated), (end, *_) in zip(marks, marks[1:] + [(len(text), 0, False)]):
        part = text[start:end]
        spoken = [m.span(1) if m.group(1) else m.span(2) for m in _SPOKEN.finditer(part)]
        for sentence in re.finditer(r"(?:[^.;\n]|\.(?=\d))+", part):
            if _elsewhere(sentence.group(0)):
                continue
            n += 1
            pos = sentence.start()
            for c in _CLAUSE.split(sentence.group(0)):
                at = part.find(c, pos)
                pos = at + len(c)
                if c.strip() and not _ONLY_NAMED.search(c) and not only_planned(c):
                    out.append((c, stated or any(a < pos and at < b for a, b in spoken)
                                or any(a < start + pos and start + at < b for a, b in heads), n))
    return out


def stated_words(text: str) -> set[str]:
    """The words of the note's assessment. Empty if no part of the note is marked as one: in a
    conversation, a complaint outside "this is gout" may well be the second reason for the visit."""
    body = clean(text)
    if not any(m.group("a") for m in _HEAD.finditer(body)):
        return set()
    return {t for c, stated, _ in clauses(body) if stated for t in tokens(c)}


class Finder:
    def __init__(self, mms: MMS, r: Retriever):
        self.mms, self.r = mms, r
        self.word = list(r.vocab)

    def _in_title(self, i: int, leaf: int) -> bool:
        """Is this word a good part of the code's own title, in any language?"""
        t = self.r.term_idx[self.r.term_ptr[i]:self.r.term_ptr[i + 1]]
        t = t[self.r.term_title[t] & (self.r.term_code[t] == leaf)]
        return bool(len(t)) and self.r.idf[i] > TITLE_SHARE * float(self.r.term_mass[t].min())

    @staticmethod
    def _can_stand_alone(words: list[str], p: int, weight: float) -> bool:
        w, after = words[p], [x.isdigit() for x in words[p + 1:p + 3]]
        reading = len(w) < 4 and after[:1] == [True] and after[1:] != [True]     # "HF 120", but "LBP 3/52"
        return weight >= ONE_WORD and (len(w) > 3 or w in ABBREV) and not reading

    def _choose(self, terms: list[int], said: set[str]) -> list[str]:
        """The codes these words name, plainest first: no detail the note did not give."""
        named: dict[str, bool] = {}
        for t in terms:
            c = self.r.leaves[self.r.term_code[t]]
            named[c] = named.get(c, False) or bool(self.r.term_title[t])

        def key(c):
            r = self.mms.by_code[c]
            title = _WORD.findall(r["title"].lower())
            return (("non" in title) != ("non" in said), r["title"].startswith("Other") or c.endswith("Y"), not named[c],
                    sum(len(w) == 1 and f"{before} {w}" not in said for before, w in zip(title, title[1:])), not r["residual"], len(title))
        return sorted(named, key=key)

    def _for_age(self, code: str, text: str) -> str:
        """WHO splits a few conditions into "in adults" and "in children"; the note gives the age."""
        m = _AGE.search(text)
        if not m or not code.endswith("Z"):
            return code
        want = "in adults" if int(m.group(1) or m.group(2)) >= 18 else "in children"
        name = self.mms.title(code).split(",")[0].lower()
        return next((c for c in self.mms.leaves_under(code.split(".")[0])
                     if want in self.mms.title(c).lower() and self.mms.title(c).lower().startswith(name)), code)

    def clause(self, text: str) -> list[tuple[list[str], float, frozenset[int], int]]:
        r, where = self.r, defaultdict(list)
        words = _WORD.findall(text)
        said = {x for w in words for x in [w, *_WORD.findall(ABBREV.get(w, ""))]} | set(map(" ".join, zip(words, words[1:])))
        for p, w in enumerate(words):
            for form in _forms(w):
                for t in tokens(form):
                    if t in r.vocab and len(where[r.vocab[t]]) < MAX_REPEATS and p not in where[r.vocab[t]]:
                        where[r.vocab[t]].append(p)
        where = {i: at for i, at in where.items() if at}
        if not where:
            return []
        posts = [r.term_idx[r.term_ptr[i]:r.term_ptr[i + 1]] for i in where]
        terms, inv = np.unique(np.concatenate(posts), return_inverse=True)
        mass = np.bincount(inv, np.concatenate([np.full(len(p), r.idf[i]) for p, i in zip(posts, where)]))
        full = terms[mass > 0.99 * r.term_mass[terms]]
        ids_of = defaultdict(set)
        for p, i in zip(posts, where):
            for t in p[np.isin(p, full)].tolist():
                ids_of[t].add(i)
        groups = defaultdict(list)
        for t, ids in ids_of.items():
            groups[frozenset(ids)].append(t)
        used, out = set(), []
        for ids, ts in sorted(groups.items(), key=lambda g: -sum(float(r.idf[i]) for i in g[0])):
            at = _closest([where[i] for i in ids])
            if used & set(at) or at[-1] - at[0] + 1 > len(at) + GAP:
                continue
            weight = sum(float(r.idf[i]) for i in ids)
            if all(words[p].isdigit() for p in at) or len(at) == 1 and not self._can_stand_alone(words, at[0], weight):
                continue
            if len(at) == 1:  # one word names a condition only if the code's own title uses it
                ts = [t for t in ts if any(self._in_title(i, r.term_code[t]) for i, ps in where.items() if at[0] in ps)]
            codes = [c for c in self._choose(ts, said) if self.mms.by_code[c]["chapter"] not in NOT_A_CONDITION
                     and not TOO_WIDE.match(self.mms.title(c).lower())]
            if at[0] and words[at[0] - 1] == "non":
                codes = [c for c in codes if "non" in self.mms.title(c).lower()]
            if len(at) == 1:
                codes = [c for c in codes if not c.endswith("Y")]
            if codes:
                used |= set(at)
                out.append((codes, weight, ids, sum(not w.isdigit() for w in words) - len(at)))
        return out

    def __call__(self, text: str) -> list[Mention]:
        body = clean(text)
        best: dict[str, Mention] = {}
        last, list_so_far = 0, True      # "Low back pain, hypertension": a symptom counts at the head of the assessment
        for c, stated, sentence in clauses(body):
            if sentence != last:
                last, list_so_far = sentence, True
            hits = self.clause(c)
            for codes, w, ids, rest in hits:
                chapter = self.mms.by_code[codes[0]]["chapter"]
                if (chapter == SYMPTOMS or chapter in NEEDS_STATING and not stated) and not (stated and list_so_far and rest <= 2):
                    continue
                old = best.get(codes[0])
                if old:
                    old.stated |= stated
                    old.weight = max(old.weight, w)
                else:
                    best[codes[0]] = Mention(codes[0], w, ids, stated, c, codes[1:])
            list_so_far &= bool(hits) or len(c.split()) == 1       # one word: "Doctor:"
        out = list(best.values())
        for a in out:
            a.code = self._for_age(a.code, body)

        name = {a.code: frozenset(self.word[i][:6] for i in a.ids) for a in out}   # diabetes and diabète are one word

        def said_better(a: Mention) -> bool:
            """ "diabetes" beside "type 2 diabetes", "ear infection" beside "acute otitis media" (AB0Z is WHO's
            "unspecified" for the whole AB0 block), or a symptom of the stated condition's own family."""
            return any(name[a.code] < name[b.code] or a.code == b.code[:3] + "Z" or (b.stated and not a.stated and (
                a.code.split(".")[0] == b.code.split(".")[0] or a.ids & b.ids and a.code[:3] == b.code[:3]))
                       for b in out if b is not a)
        return [a for a in out if not said_better(a)]

    def words(self, a: Mention, text: str) -> str:
        """The shortest piece of the note itself that names the condition."""
        spans = [m.span() for m in _WORD.finditer(text)]
        for size in range(1, MAX_WORDS + 1):
            for first, last in zip(spans, spans[size - 1:]):
                piece = text[first[0]:last[1]]
                if "\n" not in piece and a.ids <= self._ids(piece):
                    before = re.search(r"\b(?:type|typ|tipo) $", text[:first[0]], re.I)     # "Type" 2 diabetes
                    return (before.group(0) if before else "") + piece
        return ""

    def _ids(self, piece: str) -> frozenset[int]:
        return frozenset(self.r.vocab[t] for w in _WORD.findall(gloss(piece)) for f in _forms(w) for t in tokens(f) if t in self.r.vocab)
