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
from langs import LANGS


def _ranges(lang):
    b = LANGS[lang]["block"]
    c = lambda lo, hi: f"\\u{b + lo:04x}-\\u{b + hi:04x}"
    letter = f"[{c(0x00, 0x65)}{c(0x70, 0x7F)}]"          # letters and signs, not digits
    signs = f"[{c(0x01, 0x03)}{c(0x3C, 0x3C)}{c(0x3E, 0x4D)}{c(0x55, 0x57)}{c(0x62, 0x63)}]"
    return letter, signs, chr(b + 0x66), chr(b + 0x02), f"[{c(0x00, 0x7F)}]"


def cleanup(s: str, lang: str = "kn") -> str:
    """Post-process a recogniser's output before scoring or speaking.

    1. The script's digit zero after a letter is almost always the anusvara
       (Kannada U+0CE6 vs U+0C82, Devanagari U+0966 vs U+0902, and so on):
       the glyphs look alike, readers mix them up, and speech would say "zero".
       Tamil has no anusvara in normal use, so it is left alone.
    2. Drop short stray tokens with no letters or digits ("^", "~") from board edges,
       and tokens that are only vowel signs.
    """
    letter, signs, zero, anusvara, anyc = _ranges(lang)
    s = norm(s)
    if lang == "kn":
        # Old sign-painting style writes the "r" of a cluster (arkavattu) after it, a
        # mark that looks like the Kannada digit nine: ಗಾಡ್೯ -> ಗಾರ್ಡ್, ಪಾಕಿ೯೦ಗ್ -> ಪಾರ್ಕಿಂಗ್
        s = re.sub(r"([\u0c95-\u0cb9](?:\u0ccd[\u0c95-\u0cb9])*)([\u0cbe-\u0ccc\u0cd5\u0cd6]*)(\u0ccd?)\u0cef",
                   "\u0cb0\u0ccd\\1\\2\\3", s)
    if lang != "ta":
        s = re.sub(f"(?<={letter}){zero}", anusvara, s)
    toks = [t for t in s.split() if re.search(f"({anyc}|\\w)", t)
            and not (len(t) == 1 and not re.search(letter, t) and not t.isdigit())]
    toks = [t for t in toks if not re.fullmatch(f"{signs}+", t)]
    return " ".join(toks)


def cleanup_en(s: str) -> str:
    """English words read off a sign: keep letters, digits and a few joining marks."""
    s = re.sub(r"[^A-Za-z0-9.&'/-]", " ", s)
    toks = [t.strip(".-/'") or t for t in s.split()]
    return " ".join(t for t in toks if re.search(r"[A-Za-z0-9]", t))


LATIN = re.compile(r"[A-Za-z]")


_PUNCT = re.compile(r"[^\w\s\u0900-\u0d7f]")


def strip_punct(s: str) -> str:
    """For scoring real photos: drop punctuation such as . , & on both sides."""
    return " ".join(_PUNCT.sub(" ", norm(s)).split())
