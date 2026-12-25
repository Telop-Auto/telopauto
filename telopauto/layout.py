"""文章 → 字幕ブロック(分割・改行・表示時間)→ SRT。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Sequence

from .chars import Char, strip_edges, text_of
from .linebreak import INF, NO_LINE_END, NO_LINE_START, display_len, display_text

# ---- 区切り方の重み(v2.1 で作り直し) ----
# 改行もテロップの区切りも「文節の切れ目」でだけ行い、切れ目ごとの「切れにくさ」s(bunsetsu.py)で選ぶ。
# テロップの区切りは改行よりずっと重く見る(文の途中でテロップが替わると読みにくいため)。
LINE_W = 0.6         # 改行のコスト: s^1.5 × LINE_W
BLOCK_W = 1.0        # テロップの区切りのコスト: s^1.7 × BLOCK_W
BLOCK_PENALTY = 3.0  # テロップを1枚増やすコスト(少ない枚数で収まるならそちらを選ぶ)
BALANCE_W = 0.25     # 2行の長さの差 1文字あたり
SHORT_LINE = 4       # これより短い行(1行の文字数の 1/4 以上)は避ける
SHORT_LINE_PENALTY = 4.0
SHORT_BLOCK_RATIO = 0.3   # 1枚の上限 × この割合(最低6文字)より短いテロップは避ける(文末・読点の後は除く)
SHORT_BLOCK_W = 3.0
NATURAL_END = 1.0    # 切れにくさがこれ以下なら、短いテロップでも自然な区切り
# 区切り位置の無音1秒あたりのボーナス(無音のところで分けやすくする)
GAP_BONUS_PER_SEC = 4.0
GAP_BONUS_MAX_SEC = 1.0
# 文節でどうしても収まらないとき(1行より長い語など)に、文字の間で切るコスト
CHAR_CUT = 20.0
# janome では語の途中になる Sudachi の文節の切れ目を、2段目で使うときの切れにくさ(下限)
JANOME_DISAGREE = 6.0


@dataclass
class LayoutSettings:
    max_chars_per_line: int = 20
    lines: int = 2
    block_max_chars: int = 40

    @property
    def block_limit(self) -> int:
        limit = self.max_chars_per_line * self.lines
        return max(1, min(self.block_max_chars, limit))


def _gap(chars: List[Char], i: int) -> float:
    """chars[i-1] と chars[i] の間の無音(秒)。"""
    if i <= 0 or i >= len(chars):
        return 0.0
    return max(0.0, chars[i]["s"] - chars[i - 1]["e"])


def _janome_boundaries(text: str) -> set:
    from .linebreak import tokenize

    return {t.start for t in tokenize(text)} | {len(text)}


def cut_strengths(
    text: str, max_chars: int, protected_words: Sequence[str] = (), janome_disagree: Optional[float] = None
) -> dict:
    """切ってよい位置 → 切れにくさ。ここに無い位置では切らない。

    janome_disagree: None なら janome で語の途中になる位置は使わない。
    数値なら、その位置もこの切れにくさ(以上)で使う(どこでも収まらないときの2段目)。
    """
    from .bunsetsu import bunsetsu, inner_costs, soft_fixed_floor, strength

    bs = bunsetsu(text, protected_words)
    out = {}
    for a, b in zip(bs, bs[1:]):
        out[b.start] = strength(a, b)
    for pos, v in soft_fixed_floor(text).items():
        if pos in out:
            out[pos] = max(out[pos], v)
    # 1行に入らない長い文節だけは、中で切ってもよい(高いコスト)
    for b in bs:
        if display_len(text[b.start:b.end]) > max_chars:
            for pos, c in inner_costs(b, max_chars).items():
                out.setdefault(pos, c)
    # もう一つの解析(janome)でも語の切れ目になっている位置だけを使う(解析の誤りで語の途中を切らないため)
    jb = _janome_boundaries(text)
    for pos in list(out):
        if pos not in jb and text[pos - 1] not in "、。 　" and text[pos] not in "、。 　":
            if janome_disagree is None:
                del out[pos]
            else:
                out[pos] = max(out[pos], janome_disagree)
    # 行頭・行末の禁則
    for pos in list(out):
        if not 0 < pos < len(text) or text[pos] in NO_LINE_START or text[pos - 1] in NO_LINE_END:
            del out[pos]
    return out


def split_sentence(
    chars: List[Char],
    settings: LayoutSettings,
    protected_words: Sequence[str] = (),
) -> List[dict]:
    """1文をテロップ(ブロック)に分け、各テロップを改行する。

    戻り値: [{"lines": [...], "chars": [...]}]
    """
    chars = strip_edges(chars)
    text = text_of(chars)
    if not text:
        return []
    mc = settings.max_chars_per_line
    s = cut_strengths(text, mc, protected_words)
    result = _partition(chars, text, s, settings)
    if result is None:
        # janome の解析の誤り(「かそう」を火葬、「なきゃいけないみたいな」を未知語など)で
        # 切れる所が足りないときは、Sudachi の文節の切れ目を janome に関係なく使う
        s = cut_strengths(text, mc, protected_words, janome_disagree=JANOME_DISAGREE)
        result = _partition(chars, text, s, settings)
    if result is None:
        # 文節では収まらない(1行より長い語など): 文字の間も高いコストで許す
        for p in range(1, len(text)):
            if p not in s and text[p] not in NO_LINE_START:
                s[p] = CHAR_CUT
        result = _partition(chars, text, s, settings)
    if result is None:
        result = _hard_cut(chars, text, settings)
    return result


def _wrap(text: str, s: dict, a: int, b: int, max_chars: int, max_lines: int):
    """text[a:b] を max_lines 行以内に改行する。戻り値 (コスト, [改行位置...])。収まらなければ INF。"""
    length = display_len(text[a:b])
    if length <= max_chars:
        return 0.0, []
    if max_lines < 2:
        return INF, []
    short = max(SHORT_LINE, round(max_chars * 0.25))
    best = (INF, [])
    for k in sorted(p for p in s if a < p < b):
        l1 = display_len(text[a:k])
        if l1 == 0:
            continue
        if l1 > max_chars:
            break
        sub, rest = _wrap(text, s, k, b, max_chars, max_lines - 1)
        if sub == INF:
            continue
        cost = s[k] ** 1.5 * LINE_W + sub
        if not rest:
            l2 = display_len(text[k:b])
            cost += BALANCE_W * abs(l1 - l2)
            if min(l1, l2) < short:
                cost += SHORT_LINE_PENALTY
        if cost < best[0]:
            best = (cost, [k] + rest)
    return best


def _partition(chars, text, s: dict, settings: LayoutSettings):
    """テロップの区切り方を動的計画法で選ぶ。収まらなければ None。"""
    n = len(text)
    limit = settings.block_limit
    max_chars = settings.max_chars_per_line
    max_lines = settings.lines
    short_block = min(limit, max(6, round(limit * SHORT_BLOCK_RATIO)))
    points = [0] + sorted(p for p in s if 0 < p < n) + [n]

    best = [INF] * len(points)
    back = [None] * len(points)
    best[0] = 0.0
    for jk in range(1, len(points)):
        j = points[jk]
        for ik in range(jk - 1, -1, -1):
            i = points[ik]
            length = display_len(text[i:j])
            if length > limit:
                break  # これより前から始めるとさらに長くなる
            if best[ik] == INF or length == 0:
                continue
            wcost, cuts = _wrap(text, s, i, j, max_chars, max_lines)
            if wcost == INF:
                continue
            cost = best[ik] + wcost + BLOCK_PENALTY
            # 文末や読点の後なら短いテロップでもよい(ただし「まあ」「はい」だけの2文字のテロップは避ける)
            natural_end = j == n or s.get(j, INF) <= 0.0 or (s.get(j, INF) <= NATURAL_END and length >= 4)
            if length < short_block and not natural_end:
                cost += (short_block - length) * SHORT_BLOCK_W
            if i > 0:
                cost += s[i] ** 1.7 * BLOCK_W - GAP_BONUS_PER_SEC * min(_gap(chars, i), GAP_BONUS_MAX_SEC)
            if cost < best[jk]:
                best[jk] = cost
                back[jk] = (ik, cuts)

    if best[-1] == INF:
        return None
    blocks = []
    jk = len(points) - 1
    while jk > 0:
        ik, cuts = back[jk]
        i, j = points[ik], points[jk]
        edges = [i] + cuts + [j]
        lines = [display_text(text[x:y]) for x, y in zip(edges, edges[1:])]
        blocks.append({"lines": [l for l in lines if l], "chars": chars[i:j]})
        jk = ik
    blocks.reverse()
    return [b for b in blocks if b["lines"]]


def _hard_cut(chars, text, settings: LayoutSettings):
    """最終手段:最大文字数で機械的に区切る。"""
    out = []
    step = settings.max_chars_per_line
    per_block = step * settings.lines
    for a in range(0, len(text), per_block):
        seg = text[a : a + per_block]
        lines = [seg[k : k + step] for k in range(0, len(seg), step)]
        lines = [display_text(l) for l in lines if display_text(l)]
        if lines:
            out.append({"lines": lines, "chars": chars[a : a + per_block]})
    return out


def layout(
    sentences: List[List[Char]],
    settings: LayoutSettings,
    protected_words: Sequence[str] = (),
) -> List[dict]:
    """文章のリストから字幕ブロックのリストを作る。

    戻り値: [{"text": "1行目\\n2行目", "start": 秒, "end": 秒}]
    """
    blocks = []
    for si, sent in enumerate(sentences):
        parts = []
        for b in split_sentence(sent, settings, protected_words):
            visible = [c for c in b["chars"] if c["c"] not in "、。" and not c["c"].isspace()]
            ref = visible or b["chars"]
            parts.append({"text": "\n".join(b["lines"]), "start": ref[0]["s"], "end": ref[-1]["e"], "sent": si})
        # 同じ文の中で分けたテロップは、言い終わりで消さずに次のテロップまでつなぐ(v1.5 と同じ)
        for a, b in zip(parts, parts[1:]):
            a["end"] = max(a["end"], b["start"])
        blocks.extend(parts)
    blocks.sort(key=lambda b: b["start"])
    blocks = merge_fast_blocks(blocks, settings)
    for b in blocks:
        b.pop("sent", None)
    return fix_timing(blocks)


# 1秒あたりの文字数がこれを超えるテロップは読み切れないので、となりのテロップと1枚にまとめる
FAST_CPS = 10.0
# となりのテロップとの間がこれより空いていたら、まとめない(話の切れ目)
MERGE_MAX_GAP = 0.5


def _cps(b: dict) -> float:
    return len(b["text"].replace("\n", "")) / max(b["end"] - b["start"], 1e-3)


def _merged_text(a: dict, b: dict, settings: LayoutSettings) -> Optional[str]:
    """a と b を1枚にしたときの文字。収まらなければ None。"""
    la, lb = a["text"].split("\n"), b["text"].split("\n")
    if len("".join(la + lb)) > settings.block_limit:
        return None
    if len(la) + len(lb) <= settings.lines:
        return "\n".join(la + lb)   # 行はそのまま、上下に重ねる
    if settings.lines == 1 and a.get("sent") == b.get("sent"):
        line = "".join(la + lb)      # 1行の設定では、同じ文の中だけ1行につなぐ
        if len(line) <= settings.max_chars_per_line:
            return line
    return None


def merge_fast_blocks(blocks: List[dict], settings: LayoutSettings) -> List[dict]:
    """読むのが速すぎるテロップを、となりのテロップと1枚にまとめる。"""
    out = [dict(b) for b in blocks]
    k = 0
    while k < len(out):
        b = out[k]
        if _cps(b) <= FAST_CPS:
            k += 1
            continue
        best = None
        for j in (k - 1, k + 1):
            if not 0 <= j < len(out):
                continue
            first, second = (out[j], b) if j < k else (b, out[j])
            if second["start"] - first["end"] > MERGE_MAX_GAP:
                continue
            text = _merged_text(first, second, settings)
            if text is None:
                continue
            merged = {"text": text, "start": first["start"], "end": max(first["end"], second["end"]),
                      "sent": first.get("sent")}
            if best is None or _cps(merged) < _cps(best[1]):
                best = (min(j, k), merged)
        if best is None:
            k += 1
            continue
        i, merged = best
        out[i : i + 2] = [merged]
        k = max(i - 1, 0)   # まとめたテロップをもう一度見る
    return out


# 次の字幕までの隙間がこれより短ければ、表示をつないで隙間を作らない(一瞬消えるちらつき防止)
CLOSE_GAP_SEC = 1.0


def fix_timing(
    blocks: List[dict],
    sec_per_char: float = 0.3,
    min_duration: float = 0.8,
    close_gap: float = CLOSE_GAP_SEC,
) -> List[dict]:
    """最低表示時間の確保と、前後の字幕の重なり防止。

    ・文字数 × sec_per_char(最低 min_duration)より短い字幕は終了を延ばす
    ・次の字幕までの隙間が close_gap 秒未満なら、次の字幕の開始までつなぐ
    ・ただし次の字幕の開始時刻は越えない
    """
    out = [dict(b) for b in blocks]
    for k, b in enumerate(out):
        nxt = out[k + 1]["start"] if k + 1 < len(out) else None
        chars = len(b["text"].replace("\n", ""))
        required = max(chars * sec_per_char, min_duration)
        if b["end"] - b["start"] < required:
            want = b["start"] + required
            b["end"] = min(want, nxt) if nxt is not None else want
        if nxt is not None and 0 < nxt - b["end"] < close_gap:
            b["end"] = nxt
        if nxt is not None and b["end"] > nxt:
            b["end"] = nxt
        if b["end"] <= b["start"]:
            b["end"] = b["start"] + 0.1
    return out


def sec_to_srt_time(sec: float) -> str:
    ms = int(round(max(sec, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(blocks: List[dict]) -> str:
    parts = []
    k = 0
    for b in blocks:
        if not b["text"].strip():
            continue
        k += 1
        parts.append(
            f"{k}\n{sec_to_srt_time(b['start'])} --> {sec_to_srt_time(b['end'])}\n{b['text']}"
        )
    return "\n\n".join(parts) + "\n"
