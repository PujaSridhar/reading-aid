"""Shared text helpers: normalisation, edit distance, scoring."""
import unicodedata

ZW = {"‌", "‍", "﻿"}


def norm(s: str) -> str:
    """NFC, drop zero-width joiners, collapse whitespace."""
    s = unicodedata.normalize("NFC", s or "")
    s = "".join(ch for ch in s if ch not in ZW)
    return " ".join(s.split())


def lev(a, b) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(pairs):
    """pairs: list of (gt, pred). Returns word accuracy and CER (code points)."""
    n = len(pairs)
    exact = sum(norm(g).replace(" ", "") == norm(p).replace(" ", "") for g, p in pairs)
    edits = sum(lev(norm(g), norm(p)) for g, p in pairs)
    chars = sum(len(norm(g)) for g, _ in pairs) or 1
    return {"n": n, "word_acc": exact / max(n, 1), "cer": edits / chars}


import re
_KN_LETTER = r"[ಀ-಼ಾ-ೖೝ-ೣ]"  # Kannada letters and signs, not digits


def cleanup(s: str) -> str:
    """Post-process a recogniser's output before scoring or speaking.

    1. Kannada digit zero (U+0CE6) after a Kannada letter is almost always
       the anusvara (U+0C82): the two glyphs look the same, so readers mix
       them up, and a speech engine would say "zero".
    2. Drop short stray tokens with no letters or digits at all ("^", "~"),
       which come from board edges.
    """
    s = norm(s)
    s = re.sub(rf"(?<={_KN_LETTER})೦", "ಂ", s)
    toks = [t for t in s.split() if re.search(r"[ಀ-೿\w]", t) and not (len(t) == 1 and not re.search(_KN_LETTER, t) and not t.isdigit())]
    toks = [t for t in toks if not re.fullmatch(r"[\u0c81-\u0c83\u0cbc\u0cbe-\u0cd6]+", t)]  # lone vowel signs
    return " ".join(toks)
