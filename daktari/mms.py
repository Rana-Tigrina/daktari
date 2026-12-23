"""ICD-11 MMS code list: lookup, hierarchy, and leaf resolution.

Every code the project returns passes through `to_leaf`, so it is always a real code at the most
specific level.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MMS_PATH = ROOT / "data" / "mms-2026-01.json"

_STEM = re.compile(r"[&/]")


def norm(code: str | None) -> str | None:
    """Strip postcoordination, uppercase."""
    if not isinstance(code, str):
        return None
    c = _STEM.split(code.strip())[0].strip().upper()
    return c or None


class MMS:
    def __init__(self, path: Path = MMS_PATH):
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        self.by_code: dict[str, dict] = {r["code"]: r for r in rows}
        self.children: dict[str, list[str]] = defaultdict(list)
        self._top_level_by_block: dict[str, list[str]] = defaultdict(list)
        for code in self.by_code:
            p = self.parent(code)
            if p:
                self.children[p].append(code)
            elif "." not in code:
                self._top_level_by_block[code[:3]].append(code)

    def __contains__(self, code: str) -> bool:
        return code in self.by_code

    def is_valid(self, code: str | None) -> bool:
        return code is not None and code in self.by_code

    def title(self, code: str) -> str:
        r = self.by_code.get(code)
        return r["title"] if r else ""

    def is_leaf(self, code: str) -> bool:
        r = self.by_code.get(code)
        return bool(r and r["leaf"])

    def parent(self, code: str) -> str | None:
        """Parent by code structure: CA23.30 -> CA23.3 -> CA23; 1F40.Z -> 1F40."""
        if "." not in code:
            return None
        stem, tail = code.split(".", 1)
        if len(tail) == 2:
            mid = f"{stem}.{tail[0]}"
            if mid in self.by_code:
                return mid
        return stem if stem in self.by_code else None

    def ancestors(self, code: str) -> list[str]:
        out = []
        p = self.parent(code)
        while p:
            out.append(p)
            p = self.parent(p)
        return out

    def family(self, code: str, limit: int = 16) -> list[str]:
        """Leaf codes a coder would weigh against `code`: the leaves under its parent, or, for
        a top-level category (no dot, e.g. AA1Z), the other top-level categories in the same
        3-character block (AA10, AA11, ... AA1Y, AA1Z), resolved to leaves."""
        p = self.parent(code)
        if p:
            # Residual leaves (.Z/.Y) sort last, so a plain [:limit] cut them for large
            # families (205 parents); the unspecified one is often the right answer.
            leaves = self.leaves_under(p)
            z = self.unspecified_leaf(p)
            head = [z] if z in leaves else []
            return (head + [c for c in leaves if c != z])[:limit]
        block = code[:3]
        out: list[str] = []
        for c in self._top_level_by_block.get(block, []):
            out.extend(self.leaves_under(c)[:4])
        return out[:limit]

    def leaves_under(self, code: str) -> list[str]:
        if self.is_leaf(code):
            return [code]
        out: list[str] = []
        for c in self.children.get(code, []):
            out.extend(self.leaves_under(c))
        return out

    def unspecified_leaf(self, code: str) -> str:
        """Most specific code that does NOT claim detail the note may lack.

        For a non-leaf, ICD-11's residual 'unspecified' child (.Z / ..Z) is the code to use
        when no further detail is given. Falls back to the first leaf below.
        """
        if self.is_leaf(code):
            return code
        kids = self.children.get(code, [])
        for k in kids:
            if k.endswith("Z") and self.by_code[k]["residual"]:
                return self.unspecified_leaf(k)
        return self.unspecified_leaf(kids[0]) if kids else code

    def to_leaf(self, code: str | None) -> str | None:
        """Normalise any model/retriever output into a scorable leaf code, or None."""
        c = norm(code)
        if c is None:
            return None
        if c not in self.by_code:
            # Tolerate a trailing dot (lowercase/whitespace are handled by norm).
            if c.endswith(".") and c[:-1] in self.by_code:
                c = c[:-1]
            else:
                return None
        return self.unspecified_leaf(c)
