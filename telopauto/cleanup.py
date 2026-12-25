"""フィラー除去とユーザー辞書置換(文単位・タイムコード維持)。"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

from .chars import Char, retime, strip_edges, text_of

FILLERS = {
    "弱": ["えーっと", "えーと", "ええと", "えっと", "えー"],
    "中": [
        "えーっと", "えーと", "ええと", "えっと", "えー",
        "あの、", "その、", "まぁ", "まあ、", "うーん",
    ],
    "強": [
        "えーっと", "えーと", "ええと", "えっと", "えー",
        "あの、", "その、", "まぁ", "まあ、", "うーん",
        "そうですね", "なんか、", "こう、",
    ],
}


# 形態素解析で「フィラー」と判定されたときだけ消す語
# (「あの店」の「あの」のように意味のある使い方は消さない)
TOKEN_FILLERS = {
    "弱": set(),
    "中": {"あの", "あのー", "その", "そのー", "まあ", "まぁ", "あー", "あ", "え"},
    "強": {"あの", "あのー", "その", "そのー", "まあ", "まぁ", "あー", "あ", "え", "そうですね", "なんか", "こう"},
}


def _remove_filler_tokens(text: str, level: str) -> str:
    targets = TOKEN_FILLERS.get(level, TOKEN_FILLERS["中"])
    if not targets or not text:
        return text
    from .linebreak import tokenize

    out = []
    for t in tokenize(text):
        if t.pos == "フィラー" and t.surface in targets:
            continue
        out.append(t.surface)
    return "".join(out)


# 指示語のフィラー: 「その人」「こういう」のように意味のある使い方は残し、
# 後ろに続く言葉から見て何も指していない「その」「あの」「こう」だけを消す
DEMONSTRATIVE_FILLERS = {"その", "あの"}
# 「そのくらい」「そのまま」などは指示語として残す
DEMONSTRATIVE_KEEP_NEXT = {"くらい", "ぐらい", "ほど", "まま", "よう", "ため", "うち", "ころ", "頃"}
# 「こう」の後ろがこれらの品詞なら何も指していない(「こう全然」「こうイケイケ」「こう、」)
# 直前にも指示語があれば、後の「その」「あの」は言い直し
DEMONSTRATIVE_BEFORE = {"その", "あの", "この", "そんな", "あんな", "こんな"}
KOU_FILLER_NEXT = {"副詞", "名詞", "形状詞", "連体詞", "接続詞", "感動詞", "代名詞"}


def _demonstrative_is_filler(prev, m, nxt) -> bool:
    if m.surface in DEMONSTRATIVE_FILLERS and m.pos == "連体詞":
        if nxt is None or nxt.pos == "補助記号":
            return True
        if nxt.surface in DEMONSTRATIVE_KEEP_NEXT:
            return False
        if nxt.pos == "名詞":
            if nxt.pos1 == "固有名詞" and nxt.pos2 == "人名":
                return True   # 「その吉住さんが」
            return prev is not None and prev.surface in DEMONSTRATIVE_BEFORE   # 「そんなその造反した人」
        return nxt.pos not in ("接頭辞", "代名詞")
    if m.surface == "こう" and m.pos == "副詞":
        return nxt is None or nxt.pos == "補助記号" or nxt.pos in KOU_FILLER_NEXT
    return False


def _remove_demonstrative_fillers(text: str) -> str:
    from .bunsetsu import analyze

    ms = analyze(text)
    content = [i for i, m in enumerate(ms) if m.pos != "空白"]
    drop = set()
    for k, i in enumerate(content):
        nxt = ms[content[k + 1]] if k + 1 < len(content) else None
        prev = ms[content[k - 1]] if k > 0 and content[k - 1] not in drop else None
        if _demonstrative_is_filler(prev, ms[i], nxt):
            drop.add(i)
            if nxt is not None and nxt.surface == "、":
                drop.add(content[k + 1])
    if not drop:
        return text
    return "".join(m.surface for i, m in enumerate(ms) if i not in drop)


def remove_fillers_text(text: str, level: str = "中", custom: Iterable[str] = ()) -> str:
    words = list(FILLERS.get(level, FILLERS["中"])) + [w for w in custom if w]
    for w in sorted(set(words), key=len, reverse=True):
        text = text.replace(w, "")
    # 「あ、」「え、」は文頭のみ削除(「ああ、」「ええ、」は残す)
    # 文頭に空白が残っていると判定できないため、先に取り除く
    text = text.lstrip()
    text = re.sub(r"^[あえ][、。]\s*", "", text)
    # 読点の付いていないフィラー(「あの例えば」の「あの」など)
    text = _remove_filler_tokens(text, level)
    if level in ("中", "強"):
        text = _remove_demonstrative_fillers(text)
    text = text.lstrip()
    # フィラー削除で残った文頭の読点
    text = re.sub(r"^[、\s]+", "", text)
    text = re.sub(r"、{2,}", "、", text)
    text = re.sub(r"\s+", " ", text)
    # Whisper が日本語の途中に入れる空白(間の目印)は字幕に出さない(英単語の間の空白は残す)
    text = re.sub(r"(?<=[^\x00-\x7F]) (?=[^\x00-\x7F])", "", text)
    return text


def remove_fillers(sentence: List[Char], level: str = "中", custom: Iterable[str] = ()) -> List[Char]:
    new_text = remove_fillers_text(text_of(sentence), level, custom)
    return strip_edges(retime(sentence, new_text))


def parse_dictionary(raw: str) -> Dict[str, str]:
    """「置換前=置換後」を改行または | 区切りで並べた文字列を辞書にする。"""
    result: Dict[str, str] = {}
    for item in re.split(r"[|\n]", raw or ""):
        item = item.strip()
        if "=" not in item:
            continue
        before, after = item.split("=", 1)
        before, after = before.strip(), after.strip()
        if before:
            result[before] = after
    return result


def parse_word_list(raw: str) -> List[str]:
    return [w.strip() for w in re.split(r"[,、，\n]", raw or "") if w.strip()]


def apply_dictionary(sentence: List[Char], dictionary: Dict[str, str]) -> List[Char]:
    text = text_of(sentence)
    new_text = text
    # 長い語から置換(短い語が先に当たって長い語が置換できなくなるのを防ぐ)
    for before in sorted(dictionary, key=len, reverse=True):
        new_text = new_text.replace(before, dictionary[before])
    if new_text == text:
        return sentence
    return retime(sentence, new_text)
