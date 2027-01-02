import unicodedata

import pytest

import pointblank._constants_translations as translations
from pointblank._constants import REPORTING_LANGUAGES

# The scripts of the languages that aren't written in the Latin script
SCRIPTS = {
    "ar": {"ARABIC"},
    "bg": {"CYRILLIC"},
    "el": {"GREEK"},
    "fa": {"ARABIC"},
    "he": {"HEBREW"},
    "hi": {"DEVANAGARI"},
    "ja": {"CJK", "HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA"},
    "ko": {"HANGUL"},
    "ru": {"CYRILLIC"},
    "th": {"THAI"},
    "uk": {"CYRILLIC"},
    "zh-Hans": {"CJK"},
    "zh-Hant": {"CJK"},
}


@pytest.mark.parametrize("lang", REPORTING_LANGUAGES)
def test_translations_have_no_letters_of_other_scripts(lang):
    allowed = {"LATIN"} | SCRIPTS.get(lang, set())

    for name, texts in vars(translations).items():
        if not name.isupper() or not isinstance(texts, dict):
            continue
        for key, entry in texts.items():
            text = entry.get(lang) if isinstance(entry, dict) else None
            if not isinstance(text, str):
                continue
            # The delta is a symbol in the texts
            others = [
                char
                for char in text.replace("Δ", "")
                if char.isalpha() and unicodedata.name(char).split()[0] not in allowed
            ]
            assert not others, f"{name}[{key!r}]: {others}"
