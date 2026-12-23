"""Text from an uploaded file (.txt, .docx, .pdf). The type is read from the content, not
the name, and every step has a size limit because the file comes from a stranger."""
from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree

MAX_FILE = 3_000_000
MAX_XML = 5_000_000
MAX_PAGES = 15
MAX_CHARS = 20_000


class BadFile(Exception):
    pass


def extract(data: bytes) -> str:
    if len(data) > MAX_FILE:
        raise BadFile("That file is over 3 MB. Upload a smaller one or paste the text.")
    if data[:1024].lstrip().startswith(b"%PDF"):
        text = _pdf(data)
    elif data.startswith(b"PK\x03\x04"):
        text = _docx(data)
    else:
        text = _plain(data)
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\x00", "")).strip()
    if not text:
        raise BadFile("No text found in that file. If it is a scan or photo, type or paste the note.")
    return text[:MAX_CHARS]


def _plain(data: bytes) -> str:
    for enc in ("utf-16",) if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        if sum(ch < " " and ch not in "\n\r\t\f" for ch in text) <= len(text) // 100:
            return text
    raise BadFile("That file type is not supported. Use .txt, .docx or .pdf.")


def _docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z, z.open("word/document.xml") as f:
            xml = f.read(MAX_XML + 1)
    except (KeyError, zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, EOFError, ValueError) as e:
        raise BadFile("That does not look like a Word document. Use .txt, .docx or .pdf.") from e
    # A DTD is never needed in a .docx and is how entity-expansion attacks arrive.
    if len(xml) > MAX_XML or b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise BadFile("That Word document is too large or unusual to read.")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as e:
        raise BadFile("That Word document is damaged.") from e
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paras = []
    for p in root.iter(f"{w}p"):
        paras.append("".join("\n" if n.tag == f"{w}br" else "\t" if n.tag == f"{w}tab" else (n.text or "")
                             for n in p.iter() if n.tag in (f"{w}t", f"{w}br", f"{w}tab")))
    return "\n".join(paras)


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise BadFile("That PDF is password protected.")
        if len(reader.pages) > MAX_PAGES:
            raise BadFile(f"That PDF has more than {MAX_PAGES} pages. Upload one visit note at a time.")
        out, size = [], 0
        for page in reader.pages:
            out.append(page.extract_text() or "")
            size += len(out[-1])
            if size > MAX_CHARS:
                break
        return "\n".join(out)
    except BadFile:
        raise
    except Exception as e:  # pypdf raises many types on malformed input
        raise BadFile("That PDF could not be read.") from e
