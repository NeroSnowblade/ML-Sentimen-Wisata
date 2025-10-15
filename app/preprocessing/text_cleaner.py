"""Utility helpers for normalizing Indonesian informal texts.

The normalizer keeps the implementation lightweight so it can run inside
request handlers without an additional inference service. The functions focus
on removing noisy characters, handling repeated characters that commonly
appear in social media, and mapping popular slang tokens into their more
standard forms so the vectorizer sees a consistent vocabulary.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List


DEFAULT_SLANG_MAP: Dict[str, str] = {
    # General informal Indonesian spellings and abbreviations.
    "gk": "gak",
    "ga": "gak",
    "gak": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "bangettt": "banget",
    "bangeet": "banget",
    "bener": "benar",
    "bgtu": "begitu",
    "bgt": "banget",
    "bgd": "banget",
    "bgtsss": "banget",
    "bangeet": "banget",
    "mantul": "mantap",
    "mantep": "mantap",
    "mantepp": "mantap",
    "mantepnya": "mantap",
    "bgtlah": "banget",
    "pokoknya": "pokoknya",
    "tp": "tapi",
    "tpi": "tapi",
    "krn": "karena",
    "karna": "karena",
    "bcs": "bahasa",
    "jg": "juga",
    "aja": "saja",
    "ajaah": "saja",
    "ajaa": "saja",
    "ajaak": "saja",
    "ajaahh": "saja",
    "ajaakk": "saja",
    "gitu": "begitu",
    "gituu": "begitu",
    "gituu": "begitu",
    "dgn": "dengan",
    "dg": "dengan",
    "sm": "sama",
    "sama2": "sama",
    "sma": "sama",
    "sampe": "sampai",
    "ampe": "sampai",
    "sampee": "sampai",
    "sampeee": "sampai",
    "nyesel": "menyesal",
    "nyesell": "menyesal",
    "nyaman bgt": "nyaman banget",
    "beneran": "benar",
    "bs": "bisa",
    "bisaaa": "bisa",
    "bisaa": "bisa",
    "bisaaah": "bisa",
    "klo": "kalau",
    "klu": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "blo": "belum",
    "belomm": "belum",
    "mlm": "malam",
    "siang2": "siang",
    "pgi": "pagi",
    "pg": "pagi",
    "brp": "berapa",
    "bbrp": "beberapa",
    "hrs": "harus",
    "hrus": "harus",
    "hr": "hari",
    "hrg": "harga",
    "murce": "murah",
    "muraaah": "murah",
    "murahh": "murah",
    "mahalll": "mahal",
    "mahalnya": "mahal",
    "sy": "saya",
    "aq": "aku",
    "akuuh": "aku",
    "akuuu": "aku",
    "gw": "saya",
    "gue": "saya",
    "gua": "saya",
    "ane": "saya",
    "kami": "kami",
    "kita": "kita",
    "oke": "ok",
    "okeee": "ok",
    "okee": "ok",
    "okey": "ok",
    "oklah": "ok",
    "oke banget": "ok banget",
    "balle": "balik",
    "nyuci": "mencuci",
    "nyoba": "mencoba",
    "nyobain": "mencoba",
    "wkwk": "haha",
    "wkwkwk": "haha",
    "wkwkwkwk": "haha",
    "haha": "haha",
    "hehe": "hehe",
    "hehee": "hehe",
    "hehhe": "hehe",
    "heuh": "hehe",
    "mantaaap": "mantap",
    "mantappp": "mantap",
    "mantapppp": "mantap",
    "mantab": "mantap",
    "mantabb": "mantap",
    "mantabb": "mantap",
    "mantabb banget": "mantap banget",
    "mantabb": "mantap",
    "manteb": "mantap",
    "mantaaap": "mantap",
    "mantapp": "mantap",
    "mantappu": "mantap",
    "mantep bgt": "mantap banget",
    "mantap banget": "mantap banget",
    "nyaman parah": "sangat nyaman",
    "parah": "sekali",
    "seru parah": "sangat seru",
    "super": "sangat",
    "rame": "ramai",
    "ramee": "ramai",
    "rameee": "ramai",
    "rame banget": "ramai sekali",
    "rame bgt": "ramai sekali",
    "ramenya": "ramai",
    "ramenya": "ramai",
    "rame parah": "ramai sekali",
    "sepii": "sepi",
    "sepiii": "sepi",
    "sepi bangett": "sepi sekali",
    "sepi parah": "sepi sekali",
}

_word_pattern = re.compile(r"[^a-z0-9\s]")
_multi_space_pattern = re.compile(r"\s+")
_repeated_char_pattern = re.compile(r"(.)\1{2,}")


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_token(token: str, slang_map: Dict[str, str]) -> str:
    token = slang_map.get(token, token)
    return slang_map.get(token, token)


def collapse_repeated_characters(text: str) -> str:
    """Reduce aggressively repeated characters (contoh: mantaaaaap -> mantap)."""
    return _repeated_char_pattern.sub(r"\1\1", text)


def clean_text(text: str, slang_map: Dict[str, str] | None = None) -> str:
    """Normalize informal Indonesian review sentences into a lean ASCII corpus."""
    if not isinstance(text, str):  # defensive cast for NaN values.
        text = ""

    slang_map = slang_map or DEFAULT_SLANG_MAP

    text = text.strip().lower()
    text = _strip_accents(text)
    text = collapse_repeated_characters(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = _word_pattern.sub(" ", text)
    text = _multi_space_pattern.sub(" ", text).strip()

    tokens: List[str] = [normalize_token(token, slang_map) for token in text.split()]
    return " ".join(tokens)


def tokenize(text: str, slang_map: Dict[str, str] | None = None) -> List[str]:
    cleaned = clean_text(text, slang_map)
    return cleaned.split()


def contains_any(tokens: Iterable[str], candidates: Iterable[str]) -> bool:
    token_set = set(tokens)
    return any(candidate in token_set for candidate in candidates)
