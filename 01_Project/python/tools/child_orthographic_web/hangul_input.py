"""Recognized Hangul units, retaining every modern conjoining jamo.

Grouping supplies character boundaries, never a missing sound. In particular,
ᅵᆯ is one incomplete syllable and 책ᄉ has an additional unfinished unit.
"""
import re
import unicodedata

HANGUL_CHARACTERS = '가-힣\u1100-\u1112\u1161-\u1175\u11a8-\u11c2'


def is_hangul_token(text):
    return bool(re.fullmatch(f'[{HANGUL_CHARACTERS}]+', text))


def has_uncomposed_jamo(text):
    return any(0x1100 <= ord(char) <= 0x11ff for char in unicodedata.normalize('NFC', text))


def syllable_units(text):
    """Group L? V? T? remnants without discarding or guessing a character."""
    text = unicodedata.normalize('NFC', text)
    units, index = [], 0
    while index < len(text):
        start = index
        code = ord(text[index])
        index += 1
        if 0x1100 <= code <= 0x1112:
            if index < len(text) and 0x1161 <= ord(text[index]) <= 0x1175:
                index += 1
            if index < len(text) and 0x11a8 <= ord(text[index]) <= 0x11c2:
                index += 1
        elif 0x1161 <= code <= 0x1175:
            if index < len(text) and 0x11a8 <= ord(text[index]) <= 0x11c2:
                index += 1
        units.append(text[start:index])
    return units
