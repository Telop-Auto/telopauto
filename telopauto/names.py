"""人名の書き方を番組全体でそろえる(Gemini を使わないスクリプトでの処理)。

「大門幸恵さん」と「大門幸江さん」のように、名字が同じで名前の読みも同じなのに
字が違うものは、番組の中で先に出てきた書き方にそろえる。
「山形健一さん」と「山形圭一さん」のように読みが違うものは、同じ人か分からないので
そろえずに「要確認」として返す。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# 名前のあとに続くと「人の名前」だと分かる言葉
HONORIFICS = ("さん", "氏", "くん", "君", "ちゃん", "様", "さま", "議員", "先生", "候補")


def _full_names(text: str):
    """文の中の「名字+名前」を (開始位置, 名字, 名前, 名前の読み) で返す。"""
    from .bunsetsu import _tokenizer

    tk, mode = _tokenizer()
    ms = list(tk.tokenize(text, mode))
    out = []
    for k in range(len(ms) - 1):
        sur, given = ms[k], ms[k + 1]
        ps, pg = sur.part_of_speech(), given.part_of_speech()
        if not (ps[2] == "人名" and ps[3] == "姓"):
            continue
        if pg[0] != "名詞" or len(given.surface()) > 4:
            continue
        is_given = pg[2] == "人名" and pg[3] == "名"
        followed = k + 2 < len(ms) and ms[k + 2].surface() in HONORIFICS
        if not (is_given or followed):
            continue
        out.append((sur.begin(), sur.surface(), given.surface(), given.reading_form()))
    return out


def unify_names(texts: List[str]) -> Tuple[List[str], List[Tuple[str, str]], List[List[str]]]:
    """戻り値: (そろえた文, [(変えた書き方, そろえた書き方)], [[読みが違う同じ名字の書き方, ...]])"""
    first: Dict[Tuple[str, str], str] = {}      # (名字, 名前の読み) → 最初の書き方
    by_surname: Dict[str, List[str]] = {}
    found = []
    for t in texts:
        for _, sur, given, reading in _full_names(t):
            full = sur + given
            first.setdefault((sur, reading), full)
            names = by_surname.setdefault(sur, [])
            if full not in names:
                names.append(full)
            found.append((sur, reading, full))
    table = {}
    for sur, reading, full in found:
        canon = first[(sur, reading)]
        if full != canon:
            table[full] = canon
    review = []
    for sur, names in by_surname.items():
        canon = [n for n in names if n not in table]
        if len(canon) > 1:
            review.append(canon)
    if not table:
        return list(texts), [], review
    out = []
    for t in texts:
        for src in sorted(table, key=len, reverse=True):
            t = t.replace(src, table[src])
        out.append(t)
    return out, sorted(table.items()), review
