"""Text preprocessing: normalisation, tokenisation, stop-words, light stemming,
and PII scrubbing. Dependency-free so every step is inspectable."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset("""a an the and or but if of to in on at by for with from is are was were be been being it its
this that these those as which who whom what when where how does do did has have had can could will would i you
he she we they my your our their me us them there per""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_SUFFIXES = ("ingly", "edly", "ing", "ies", "ied", "es", "ed", "ly", "s")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalise(text))


def stem(tok: str) -> str:
    """Tiny suffix-stripping stemmer (Porter-lite). Keeps numbers intact."""
    if tok.isdigit() or len(tok) <= 4:
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            tok = tok[: -len(suf)]
            if suf in ("ies", "ied"):
                tok += "y"
            break
    return tok


def analyse(text: str, remove_stop: bool = True, do_stem: bool = True) -> list[str]:
    """Full analysis chain used by the inverted index."""
    toks = tokenize(text)
    if remove_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if do_stem:
        toks = [stem(t) for t in toks]
    return toks


# --- PII scrubbing (responsible-AI hygiene for any user-derived text) -----------
_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"\+?\d[\d\s-]{8,}\d"), "<PHONE>"),
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "<CARD>"),
]


def scrub_pii(text: str) -> str:
    for pat, repl in _PII:
        text = pat.sub(repl, text)
    return text
