"""Drop what a note says is NOT there: "no fever", "malaria excluded", "Any cough? No."

Rules, not a model, so every decision can be read here and tested (tests/test_reading.py).
A sentence is read in comma pieces, because the comma is where it gets hard:
  "no fever, cough or vomiting"   the "or" ties the list together: all three are denied
  "denies fever, chills, rash"    a verb of denial covers its whole list
  "no fever, cough for 3 days"    nothing ties them: the cough is real
"""
from __future__ import annotations

import re
import unicodedata


def fold(s: str) -> str:
    """Lowercase and strip accents (so French/Spanish titles and notes still tokenise)."""
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch)).lower()


# \b does not work around Hindi vowel signs, so word edges are spelled out.
_L, _R = r"(?<![\w\u0900-\u0963])", r"(?![\w\u0900-\u0963])"


def _rx(*parts: str) -> re.Pattern:
    return re.compile(_L + "(?:" + "|".join(fold(p) for p in parts) + ")" + _R)


# "No relief", "not sleeping", "without treatment": the finding after these words is present.
_NO = r"no(?! (?:known|clear|specific|further|relief|change|improvement|better|response|longer)\b)"
_CUE = [
    r"without(?! (?:treatment|medication|relief|improvement|warning)\b)", r"nil(?! by\b)", "absent", "r/o", "negative for",
    "neg for", "ruled out", "excluded",
    r"not(?! (?:specified|stated|known|otherwise|clear|elsewhere|yet|confirmed|only|sure|better|able|controlled|well|taking|"
    r"improv\w*|sleep\w*|reliev\w*|respond\w*|settl\w*|resolv\w*|eat\w*|walk\w*|tolerat\w*|healing|working)\b)",
    "hakuna", r"pas d(?:e\b|['’])", "aucune?", r"sans(?! (?:traitement|amelioration)\b)", "absence de",
    r"sin(?! (?:tratamiento|mejoria)\b)", "ausencia de", r"nao(?! (?:melhor|dorm|control|consegu))", r"sem(?! (?:tratamento|melhora)\b)",
    r"kein(?:e|en|er|em|es)?(?! besserung\b)", "ohne", r"nicht(?! (?:besser|kontrolliert|bekannt|schlaf))",
    "never had", "never", r"no longer(?: (?:has|have|had)\b)?", "no evidence of", "rule out",
    r"(?:isn|wasn)['’]t(?! (?:real|working|helping|better|sure|controlled|improving|settling|healing)\b)",
    "و?لا يوجد", "و?لا توجد", "و?بدون", "و?ليس", "बिना",
]
_DENY = ["exclude", "denies", "denied", "denying", "nie", "niega", "nega", "verneint", "و?ينفي", "و?تنفي", "و?نفى"]
_CUES, _CUES_PT = _rx(_NO, *_CUE, *_DENY), _rx(*_CUE, *_DENY)
_DENIES = _rx(*_DENY)
_AFTER = _rx("(?:is |was |has been |have been |were )?(?:ruled out|excluded|unlikely)", r"(?:tests?|smears?|screen|rdt|swab|culture) (?:is |was |were |came back )?neg(?:ative)?", r"का (?:टेस्ट|जाँच|जांच) नेगेटिव",
             "descartad[oa]s?", "ausgeschlossen",
             "exclue?s?", "ecartee?s?", r"नहीं(?! (?:हो|पा|आ|रह))", r"नही(?! (?:हो|पा|आ|रह))")
# "HIV negative", "malaria neg" at the end of a piece. Not "gram negative sepsis": there it describes the next word.
_NEGATIVE = re.compile(r"(?<!gram)(?<!triple)(?<!receptor)\s+(?:is |was )?neg(?:ative)?\s*$")
_JOIN = re.compile(r".*\b(?:and|with|but|y|et|und|e|con|avec|mit|com)\b")
_COLON_DENIAL = re.compile(r"\b(?:ruled? out|excluded?|r/o|negative for|denies)\s*:\s*")
_COLON_NEGATIVE = re.compile(r"(\w)\s*:\s*(neg(?:ative)?)\b")
_OR = _rx("or", "nor", "ou", "ni", "oder", "o", "au", "أو", "ولا", "या")
_TURN = _rx("but", "however", "has", "reports?", "presents?", "complains?", "pero", "aber", "lakini", "لكن", "लेकिन", "tiene", "hat")
_TURN_FR, _TURN_PT = _rx("mais"), _rx("mas")
# In Portuguese "no" is "in the" ("dor no peito"), so there it is not a denial.
_PORTUGUESE = set("nao uma com ha dor febre ao pela pelo foi muito tosse joelho peito em sem nega garganta lesao sinais "
                  "direita esquerda ombro da".split())
_SENTENCE = re.compile(r"([;:!?।؟]|\.(?!\d))")
_SPEAKER = re.compile(r"\s*[^\W\d_]+\s*:")
_SAYS_NO = re.compile(r"\s*[^\W\d_]+\s*:\s*" + _rx("no", "nope", "none", "non", "nein", "nao", "hapana", "नहीं", "जी नहीं", "لا").pattern)
_QUESTION = re.compile(r"(?:^|(?<=[.!?؟:]))[^.!?؟:]*+[?؟]")


def _answered_no(text: str) -> str:
    """In a conversation, remove a question that is answered with "No"."""
    lines = text.split("\n")
    said = [i for i, line in enumerate(lines) if line.strip()]
    for a, b in zip(said, said[1:]):
        if _SPEAKER.match(lines[a]) and _SAYS_NO.match(lines[b]):
            lines[a] = _QUESTION.sub(" ", lines[a])
    return "\n".join(lines)


def _sentence(s: str, cues: re.Pattern, turn: list[re.Pattern]) -> str:
    pieces = s.split(",")
    out, i = [], 0

    def turns(p: str, start: int = 0) -> int:
        at = [m.start() for rx in turn if (m := rx.search(p, start))]
        return min(at) if at else -1

    while i < len(pieces):
        p = pieces[i]
        after = _AFTER.search(p)
        if after and p[:after.start()].strip():        # "malaria ruled out", "बुखार नहीं है"
            out.append("")
            i += 1
            continue
        if _NEGATIVE.search(p):
            before = _JOIN.match(p)
            out.append(before.group(0) if before else "")
            i += 1
            continue
        m = cues.search(p)
        if not m:
            out.append(p)
            i += 1
            continue
        kept, stop = p[:m.start()], turns(p, m.end())
        if stop >= 0:                                   # "denies fever but has a cough"
            pieces[i] = p[stop:]
            out.append(kept)
            continue
        out.append(kept)
        # How far along the commas does the denial reach?
        reach = i
        for j in range(i + 1, len(pieces)):
            if turns(pieces[j]) >= 0 or cues.search(pieces[j]) or _AFTER.search(pieces[j]):
                break
            if _DENIES.search(m.group(0)):
                reach = j
            if _OR.search(pieces[j]):
                reach = j
                break
        i = reach + 1 if p[m.end():].strip() else i + 1  # "No, I have had chest pain": nothing is denied
    return ",".join(out)


def drop_negated(text: str) -> str:
    """The note without its denied findings, folded to lower case without accents."""
    text = _answered_no(fold(text))
    text = _COLON_NEGATIVE.sub(r"\1 \2", _COLON_DENIAL.sub("denies ", text))      # "Ruled out: fracture", "HIV: negative"
    portuguese = len(_PORTUGUESE & set(re.findall(r"\w+", text))) >= 2
    cues, turn = (_CUES_PT, [_TURN, _TURN_PT]) if portuguese else (_CUES, [_TURN, _TURN_FR])
    return "\n".join("".join(p if k % 2 else _sentence(p, cues, turn) for k, p in enumerate(_SENTENCE.split(line)))
                     for line in text.split("\n"))
