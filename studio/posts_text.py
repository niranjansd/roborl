"""Text helpers for the Posts tab: per-platform character counts and the thread splitter.

Counting rules (approximations of each platform's own counter):
    X         weighted: URLs count 23; code points outside Latin/punctuation ranges (CJK, emoji) count 2;
              an emoji's skin-tone, variation-selector and zero-width-joiner parts count 0
    Bluesky   graphemes (combining marks, variation selectors, ZWJ chains and skin tones join the previous character)
    Threads   code points; LinkedIn code points
The JS in static/tabs/posts.js mirrors x_len() for the live counter; split_thread() runs here.
"""
from __future__ import annotations

import re
import unicodedata

LIMITS = {"x": 280, "bluesky": 300, "threads": 500, "linkedin": 3000}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
BREAK_RE = re.compile(r"^\s*-{3,}\s*$", re.M)  # a line of --- forces a new post in a thread
_X_LIGHT = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))
_JOINERS = {0x200D, 0xFE0E, 0xFE0F}


def _light(cp: int) -> bool:
    return any(a <= cp <= b for a, b in _X_LIGHT)


def x_len(text: str) -> int:
    n = 0
    pos = 0
    for m in URL_RE.finditer(text):
        n += _x_plain(text[pos:m.start()]) + 23
        pos = m.end()
    return n + _x_plain(text[pos:])


def _x_plain(s: str) -> int:
    n, after_zwj = 0, False
    for ch in s:
        cp = ord(ch)
        if cp in _JOINERS or 0x1F3FB <= cp <= 0x1F3FF:
            after_zwj = cp == 0x200D
            continue
        if after_zwj and not _light(cp):  # the joined part of an emoji sequence
            after_zwj = False
            continue
        after_zwj = False
        n += 1 if _light(cp) else 2
    return n


def graphemes(text: str) -> int:
    n, join_next = 0, False
    for ch in text:
        cp = ord(ch)
        if join_next:
            join_next = False
            continue
        if cp == 0x200D:
            join_next = True
            continue
        if cp in (0xFE0E, 0xFE0F) or 0x1F3FB <= cp <= 0x1F3FF or unicodedata.combining(ch):
            continue
        n += 1
    return n


def counts(text: str) -> dict:
    text = text or ""
    c = {"x": x_len(text), "bluesky": graphemes(text), "threads": len(text), "linkedin": len(text)}
    return {k: {"n": v, "limit": LIMITS[k], "over": v > LIMITS[k]} for k, v in c.items()}


def strip_breaks(text: str) -> str:
    """The text with --- thread-break lines removed (for pasting a thread as one long post)."""
    return re.sub(r"\n{3,}", "\n\n", BREAK_RE.sub("", text or "")).strip()


# ── splitting ─────────────────────────────────────────────────────────────────
_SENT_RE = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9π#@])")
_CLAUSE_RE = re.compile(r"(?<=[,;:])\s+|\s+(?=-\s)|\s+(?=—)")


def _sentences(line: str) -> list[str]:
    out, pos = [], 0
    for m in _SENT_RE.finditer(line):
        out.append(line[pos:m.start()].strip() + line[m.start():m.end()].strip())
        pos = m.end()
    out.append(line[pos:].strip())
    return [s for s in out if s]


def _units(text: str) -> list[tuple[str, str, int]]:
    """[(sentence, joiner, paragraph index)]: joiner is "break" (must start a new post), "\\n\\n", "\\n" or " "."""
    units, pi = [], 0
    for block in BREAK_RE.split(text.replace("\r\n", "\n")):
        block = block.strip()
        if not block:
            continue
        first_in_block = True
        for para in re.split(r"\n\s*\n", block):
            first_in_para = True
            pi += 1
            for line in para.split("\n"):
                for si, s in enumerate(_sentences(line.strip())):
                    if first_in_block:
                        j = "break"
                    elif first_in_para:
                        j = "\n\n"
                    elif si == 0:
                        j = "\n"
                    else:
                        j = " "
                    units.append((s, j, pi))
                    first_in_block = first_in_para = False
    return units


def _split_long(s: str, cap: int) -> list[str]:
    """A sentence longer than cap: break at clause boundaries, then words, then characters."""
    parts = [p for p in _CLAUSE_RE.split(s) if p]
    words = []
    for p in parts:
        if x_len(p) <= cap:
            words.append(p)
        else:
            words += p.split(" ")
    out, cur = [], ""
    for w in words:
        while x_len(w) > cap:  # one very long token
            k = cap
            while k > 1 and x_len(w[:k]) > cap:
                k -= 1
            if cur:
                out.append(cur)
                cur = ""
            out.append(w[:k])
            w = w[k:]
        cand = f"{cur} {w}" if cur else w
        if x_len(cand) <= cap:
            cur = cand
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def _pack(units: list[tuple[str, str, int]], cap: int) -> list[str]:
    """Greedy, but a paragraph that will not fit in what is left starts a new post when the current one is already
    at least 40% full, so posts end at paragraph ends where they can."""
    para_len: dict[int, int] = {}
    for s, j, pi in units:
        para_len[pi] = para_len.get(pi, 0) + x_len(s) + (0 if j in ("break", "\n\n") else 1)
    chunks, cur = [], ""
    for s, j, pi in units:
        pieces = [s] if x_len(s) <= cap else _split_long(s, cap)
        for k, piece in enumerate(pieces):
            jj = j if k == 0 else " "
            if jj == "\n\n" and cur and x_len(cur) + 2 + para_len[pi] > cap and x_len(cur) >= 0.4 * cap:
                jj = "break"
            if jj == "break" or not cur:
                if cur:
                    chunks.append(cur)
                cur = piece
                continue
            cand = cur + jj + piece
            if x_len(cand) <= cap:
                cur = cand
            else:
                chunks.append(cur)
                cur = piece
    if cur:
        chunks.append(cur)
    return chunks


def split_thread(text: str, limit: int = 280, numbered: bool = True) -> list[str]:
    """Posts of at most `limit` (X-weighted) characters including the " i/n" suffix, broken at sentence boundaries
    (clauses, then words, only when one sentence is too long). A line of --- forces a break. A text that fits in one
    post and has no forced break comes back as one post without a suffix."""
    text = (text or "").strip()
    if not text:
        return []
    units = _units(text)
    if not BREAK_RE.search(text) and x_len(text) <= limit:
        return [text]
    n_guess = max(2, -(-x_len(text) // limit))
    for _ in range(6):
        reserve = len(f" {n_guess}/{n_guess}") if numbered else 0
        chunks = _pack(units, limit - reserve)
        if len(str(len(chunks))) <= len(str(n_guess)):
            break
        n_guess = len(chunks)
    n = len(chunks)
    if not numbered or n == 1:
        return chunks
    return [f"{c} {i}/{n}" for i, c in enumerate(chunks, 1)]
