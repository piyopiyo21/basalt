"""The language-mixing filter's request flag (include/basalt/program/mix_filter.hpp): whether the reply is asked in
Japanese, Chinese or Han characters, so the filter's unconditional list (kana, multi-ideograph tokens) stays off."""
from __future__ import annotations

import os
import re

_ASK = re.compile(r"일본어|일어로|중국어|중문|한자|한문|일본 ?말|중국 ?말|日本語|日语|中文|汉语|漢語|漢字|汉字|japanese|chinese|kanji|hanzi",
                  re.IGNORECASE)
_HAN_KANA = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _last_user(messages) -> str:
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return _text(m.get("content"))
    return ""


def mix_kor_prompt(messages) -> bool:
    """True when the last user message holds a Hangul syllable: the filter's paragraph-start shift is on (Eke Hive
    hanja_korean_prompt)."""
    return bool(_HANGUL.search(_last_user(messages)))


def mix_foreign(messages) -> bool:
    """True when the last user message asks for Japanese / Chinese / Han, or is written in them without Hangul.
    BASALT_MIX_FOREIGN=0 turns the judgement off (every request keeps the unconditional list)."""
    if os.environ.get("BASALT_MIX_FOREIGN") == "0":
        return False
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            t = _text(m.get("content"))
            return bool(_ASK.search(t)) or (bool(_HAN_KANA.search(t)) and not _HANGUL.search(t))
    return False
