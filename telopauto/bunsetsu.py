"""文節(意味のまとまり)と、文節の間の「切れにくさ」。

テロップの区切り・改行は、この文節の切れ目でだけ行う(layout.py)。

1. Sudachi(長単位 C モード)で形態素に分け、付属語(助詞・助動詞・接尾辞・補助動詞など)を
   前の語にくっつけて文節にする。複合名詞(日本国内、316議席)や決まった言い回し
   (っていう、とはいえ、どういう)も1つの文節にする
2. 隣り合う文節の間ごとに「切れにくさ」(0=よく切れる 〜 10=ほぼ切らない)を付ける
   ・読点・文末・接続助詞(〜けど、〜ので)・接続詞の前: よく切れる
   ・「〜は」「〜を」など: 中くらい
   ・「〜の|名詞」「この|名詞」「〜と|思う」「〜した|こと」: 切れにくい

AI は使わず、品詞と語の並びだけで決める。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Sequence

INF = float("inf")

_tok = None


def _tokenizer():
    global _tok
    if _tok is None:
        try:
            from sudachipy import dictionary, tokenizer
        except ImportError:
            # 同じ Colab セッションで古い版から更新した場合(本体だけを入れ直すので辞書が入っていない)
            import subprocess
            import sys

            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sudachipy", "sudachidict_core"], check=True)
            from sudachipy import dictionary, tokenizer

        d = dictionary.Dictionary(dict="core")
        make = getattr(d, "tokenizer", None) or d.create   # 0.7 以降は tokenizer()
        _tok = (make(), tokenizer.Tokenizer.SplitMode.C)
    return _tok


@dataclass
class Morph:
    surface: str
    start: int
    end: int
    pos: str     # 品詞
    pos1: str    # 品詞細分類1
    pos2: str    # 品詞細分類2
    ctype: str   # 活用型
    cform: str   # 活用形
    base: str    # 辞書形

    @property
    def is_punct(self):
        return self.pos == "補助記号" or self.surface.isspace() or self.pos == "空白"


# 解析で別の語とくっつけられやすい語。前後で必ず区切ってから解析する（「まあそこで」→ まあ|そこで）
FORCE_WORDS = ("まあ",)


def analyze(text: str) -> List[Morph]:
    tk, mode = _tokenizer()
    cuts = {0, len(text)}
    for w in FORCE_WORDS:
        for mt in re.finditer(re.escape(w), text):
            cuts.update((mt.start(), mt.end()))
    cuts = sorted(cuts)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if a == b:
            continue
        for m in tk.tokenize(text[a:b], mode):
            p = m.part_of_speech()
            mo = Morph(m.surface(), a + m.begin(), a + m.end(), p[0], p[1], p[2], p[4], p[5], m.dictionary_form())
            if mo.surface in RETAG and out and out[-1].pos in RETAG[mo.surface][0]:
                mo.pos, mo.pos1 = RETAG[mo.surface][1]
            out.append(mo)
    return out


# 話し言葉で取り違えやすい語の付け直し: 表記 → (直前の品詞, (品詞, 細分類))
RETAG = {
    "だし": (("副詞", "名詞", "形状詞", "代名詞", "助詞"), ("助詞", "接続助詞")),   # そうだし（出汁ではない）
    "じゃあ": (("助動詞", "動詞", "形容詞", "助詞"), ("接続詞", "*")),            # 〜思いますじゃあ|まず
    "じゃ": (("助動詞",), ("接続詞", "*")),
}


# 前の語にくっつく「非自立可能」な動詞・形容詞（補助動詞・補助形容詞）
AUX_AFTER_TE = {"いる", "居る", "ある", "おる", "しまう", "仕舞う", "くる", "来る", "いく", "行く", "おく", "置く",
                "みる", "見る", "いける", "行ける", "いらっしゃる", "くださる", "下さる", "もらう", "貰う", "いただく", "頂く", "くれる",
                "あげる", "やる", "ほしい", "欲しい", "ない", "無い", "いい", "良い", "よい"}
AUX_AFTER_RENYO = {"なる", "成る", "すぎる", "過ぎる", "やすい", "易い", "にくい", "難い", "づらい", "辛い",
                   "始める", "出す", "続ける", "終わる", "切る", "合う", "ない", "無い", "得る", "かねる"}
# 形式名詞（前の語と強く結びつく）
FORMAL_NOUNS = {"こと", "事", "もの", "物", "わけ", "訳", "はず", "筈", "ため", "為", "よう", "様", "ところ", "所",
                "ふう", "風", "とき", "時", "ほう", "方", "つもり", "感じ", "まま", "うち", "ぐらい", "くらい", "分"}
CLAUSE_PARTICLES = {"だし", "けど", "けれど", "けれども", "けども", "が", "ので", "から", "し", "のに", "ても", "でも",
                    "たら", "ば", "なら", "ながら", "つつ", "と"}
NOUN_SUFFIX_LIKE = {"以上", "以下", "以外", "以内", "前後", "程度", "ごろ", "頃", "中", "前", "後", "内", "間",
                    "半", "ぶり", "全体", "自体", "同士", "通り", "次第", "直後", "直前", "当日"}
PERSON_SUFFIX = {"さん", "様", "さま", "氏", "君", "くん", "ちゃん", "たち", "達", "ら", "殿"}
QUOTE_VERBS = {"言う", "いう", "思う", "考える", "感じる", "聞く", "話す", "述べる", "申す", "おっしゃる", "仰る"}
FILLER_ADVERBS = {"まあ", "こう", "ま"}
DISCOURSE_ADVERBS = {"やっぱり", "やっぱ", "やはり", "例えば", "結局", "実際", "まず", "特に", "要するに",
                     "つまり", "むしろ", "逆に", "ちなみに", "もちろん", "本当に", "ただ"}

# 途中で絶対に切らない語句（1語として読むもの）
HARD_FIXED = [
    "にもかかわらず", "かもしれない", "かもしれません", "かも知れない", "とはいえ", "どちらかと言えば",
    "どちらかといえば", "どういう", "こういう", "そういう", "ああいう", "どういった", "こういった",
    "そういった", "ああいった", "もうすぐ", "どうしても", "もしかしたら", "もしかして", "なんていうか",
    "なんていうんですか", "なんて言うか", "っていう", "って言う", "について", "に関して", "に関する",
    "に対して", "に対する", "によって", "によると", "にとって", "において", "における", "をめぐって",
    "を通じて", "に向けて", "に基づいて",
]
# なるべく切らない言い回し（行が足りないときだけ切る）: 語句 → 中の切れにくさ
SOFT_FIXED = {
    "ということ": 7.0, "というのは": 7.0, "というか": 7.0, "として": 7.0, "と思います": 7.0, "と思う": 7.0,
    "と思って": 7.0, "と思っ": 7.0, "と言えば": 7.0, "といえば": 7.0, "じゃないか": 8.0, "じゃないですか": 8.0,
    "ではないか": 8.0, "んじゃないか": 8.0, "なければならない": 8.0, "なきゃいけない": 8.0,
    "ないといけない": 8.0, "なくてはいけない": 8.0, "てはいけない": 8.0, "ちゃいけない": 8.0,
    "ことができる": 7.0, "ことができ": 7.0, "ようになる": 7.0, "ようになっ": 7.0, "ようにする": 7.0,
    "わけではない": 8.0, "わけじゃない": 8.0,
}


@dataclass
class Bunsetsu:
    start: int
    end: int
    morphs: List[Morph] = field(default_factory=list)

    @property
    def head(self) -> Morph:
        for m in self.morphs:
            if not m.is_punct:
                return m
        return self.morphs[0]

    @property
    def last(self) -> Morph:
        for m in reversed(self.morphs):
            if not m.is_punct:
                return m
        return self.morphs[-1]

    @property
    def ends_with_punct(self) -> bool:
        return self.morphs[-1].surface in ("、", "。", "，", ",", "？", "！", "?", "!")


def _attaches(prev: Morph, m: Morph, prev_prev: Morph = None) -> bool:
    """m が前の文節の続き（付属語）か。"""
    if prev.is_punct:
        return False
    if prev.pos == "接頭辞":
        return True
    if m.is_punct:
        return m.surface not in (" ", "　")
    if m.surface in ("と", "って") and prev.surface == "か" and prev.pos == "助詞":
        return False  # 〜じゃないか|ということ（引用の「と」から新しいまとまり）
    if m.pos in ("助詞", "助動詞", "接尾辞"):
        return True
    if m.pos == "形状詞" and m.pos1 == "助動詞語幹":   # みたい・そう
        return True
    if m.pos in ("動詞", "形容詞") and m.pos1 == "非自立可能":
        if prev.surface in ("て", "で", "ちゃ", "じゃ", "ては", "では") and m.base in AUX_AFTER_TE:
            return True
        if prev.pos in ("動詞", "形容詞", "助動詞") and prev.cform.startswith("連用") and m.base in AUX_AFTER_RENYO:
            return True
        if prev.pos == "名詞" and m.base in ("する", "為る", "できる", "出来る"):  # 協力して
            return True
        if prev.pos == "形状詞" and m.base in ("する", "為る"):
            return True
        if prev.pos == "動詞" and prev.cform.startswith("連用") and m.base in ("する", "為る", "できる", "出来る"):
            return prev_prev is not None and prev_prev.pos == "接頭辞"   # お話しする、ご案内できる
        if m.base in ("いい", "良い", "よい") and prev.surface in ("ば", "ても", "でも", "たら"):
            return True   # すればいい
        if m.base in ("ない", "無い") and prev.surface in ("く", "じゃ", "では", "は", "も"):
            return prev.pos in ("助詞", "助動詞", "形容詞")
        return False
    if (m.pos == "名詞" and m.pos2 == "副詞可能" and prev.pos == "名詞" and prev.pos1 != "数詞"
            and m.base not in NOUN_SUFFIX_LIKE and len(m.surface) >= 2):
        return False  # ソーシャルアクション|本日は
    if m.pos == "名詞" and prev.pos in ("名詞", "接頭辞") and prev.pos1 != "助動詞語幹":
        return True  # 複合名詞（日本国内、316議席）
    if m.pos == "名詞" and prev.pos == "接尾辞" and prev.surface not in PERSON_SUFFIX:
        return True  # 史上初
    return False


def bunsetsu(text: str, protected: Sequence[str] = ()) -> List[Bunsetsu]:
    morphs = analyze(text)
    if not morphs:
        return []
    lock = _locked_positions(text, protected)
    out: List[Bunsetsu] = []
    cur = Bunsetsu(morphs[0].start, morphs[0].end, [morphs[0]])
    for i in range(1, len(morphs)):
        p, m = morphs[i - 1], morphs[i]
        pp = morphs[i - 2] if i >= 2 else None
        if _attaches(p, m, pp) or m.start in lock:
            cur.morphs.append(m)
            cur.end = m.end
        else:
            out.append(cur)
            cur = Bunsetsu(m.start, m.end, [m])
    out.append(cur)
    return out


def _locked_positions(text: str, protected: Sequence[str]) -> set:
    """決まった言い回しや登録語の途中の位置（ここで文節を分けない）。"""
    lock = set()
    for mt in re.finditer(r"[0-9０-９]+分の[0-9０-９]+|[0-9０-９]+[.．][0-9０-９]+", text):
        lock.update(range(mt.start() + 1, mt.end()))
    for w in list(HARD_FIXED) + [w.strip() for w in protected if len(w.strip()) >= 2]:
        for mt in re.finditer(re.escape(w), text):
            lock.update(range(mt.start() + 1, mt.end()))
    return lock


def tail3(ms):
    return "".join(m.surface for m in ms[-3:])


def strength(a: Bunsetsu, b: Bunsetsu) -> float:
    """文節 a と b の間の切れにくさ（0 よく切れる 〜 10 ほぼ切らない）。"""
    last, head = a.last, b.head
    if a.ends_with_punct:
        return 0.0 if a.morphs[-1].surface in ("。", "？", "！", "?", "!") else 0.5
    if last.pos in ("感動詞",) or last.pos1 == "フィラー":
        return 1.0
    if head.pos in ("接続詞", "感動詞") or head.pos1 == "フィラー":
        return 1.0
    if head.surface in ("と", "って", "とか") and last.surface == "か":
        return 6.0   # 〜じゃないか|ということの（行頭が「と」になるので、なるべく「と」の後ろで切る）
    if last.pos == "接続詞":
        return 3.0   # 接続詞は後ろにつける（〜思います|じゃあまず）
    adv_noun = head.pos == "名詞" and head.pos2 == "副詞可能" and head.base not in FORMAL_NOUNS
    ms = [m for m in a.morphs if not m.is_punct]
    tail2 = "".join(m.surface for m in ms[-2:])
    if tail2 == "とか" or (last.surface == "とか"):
        return 2.5
    if tail2 in ("ので", "んで", "てから", "でから") or (tail2.endswith("から") and len(ms) >= 2 and ms[-2].surface in ("て", "で")):
        return 1.5   # 〜ので|、〜てから|
    if last.pos == "助動詞" and last.surface == "に" and len(ms) >= 2 and ms[-2].pos == "形状詞":
        return 5.0   # 非常に|少ない（連用修飾）
    if last.pos == "助詞":
        s = last.surface
        if last.pos1 == "接続助詞":
            if s in ("て", "で"):
                return 2.5
            if s == "と" and head.base in QUOTE_VERBS:
                return 6.0
            return 1.5 if s in CLAUSE_PARTICLES else 2.5
        if last.pos1 == "終助詞":
            return 1.0
        if last.pos1 == "係助詞":
            return 3.0
        if last.pos1 == "副助詞":
            if s in ("って",) and head.base in QUOTE_VERBS:
                return 8.0
            if s in ("とか", "など", "なんか", "でも"):
                return 2.5
            return 3.5
        if last.pos1 == "格助詞":
            if s == "の":
                if head.base in FORMAL_NOUNS:
                    return 8.0   # 経済面の|ところで
                return 5.0 if head.pos in ("名詞", "代名詞", "接頭辞") else 4.5
            if s in ("と", "って") and head.base in QUOTE_VERBS:
                return 7.0
            if s == "と" and len(ms) >= 2 and ms[-2].pos in ("動詞", "形容詞", "助動詞") and ms[-2].cform.startswith("終止"):
                return 2.0   # 組み合わせると|(条件の「と」)
            if s == "に" and head.base in ("なる", "成る", "する"):
                return 6.0
            if s == "で" and len(ms) >= 2 and ms[-2].base in ("こと", "事", "わけ", "訳", "一方", "結果", "中", "上"):
                return 2.0   # ということで|、というわけで|
            if s in ("から", "まで") and head.pos1 == "数詞":
                return 6.0   # 高市政権から|1年
            return 4.0
        if last.pos1 == "準体助詞":
            return 5.0
        return 4.0
    if last.pos == "助動詞":
        if last.cform.startswith("終止") or re.search(r"(ました|ます|です|でした|ません)$", tail3(ms)):
            return 1.0   # 「〜です」「〜ました」（句点の付いていない文末）
        if last.cform.startswith("連体") and head.pos in ("名詞", "代名詞"):
            if adv_noun:
                return 3.0
            if head.base in FORMAL_NOUNS:
                return 9.0
            if last.ctype == "助動詞-タ":
                # 〜生んだ|党内も: 次の文節が「〜は／〜も」なら、新しい文の始まりのことが多い
                return 2.5 if b.last.pos1 == "係助詞" else 4.5
            return 5.0
        if last.cform.startswith("連用"):
            return 2.5
        return 4.0
    if last.pos in ("動詞", "形容詞"):
        if last.cform.startswith("連体") and head.pos in ("名詞", "代名詞"):
            if adv_noun:
                return 3.0
            if head.base in FORMAL_NOUNS:
                return 9.0
            return 3.0 if b.last.pos1 == "係助詞" else 5.0
        if last.cform.startswith("終止"):
            return 1.5
        if last.cform.startswith("連用"):
            return 2.5   # 連用中止（〜あり、〜し）
        return 4.0
    if last.pos == "連体詞":
        return 8.0
    if last.pos == "副詞":
        if last.surface in ("どう", "こう", "そう", "ああ") and head.pos == "動詞" and head.base in ("なる", "成る", "する", "為る", "思う", "言う", "いう", "考える", "見る"):
            return 8.0   # どう|なるのか
        if last.surface in FILLER_ADVERBS:
            return 1.5
        return 2.5 if last.surface in DISCOURSE_ADVERBS else 4.0
    if last.pos == "名詞" and last.pos2 == "副詞可能" and last.base not in FORMAL_NOUNS and head.pos not in ("助詞",):
        return 3.0   # 当時|すごく、今|全国の
    if last.pos in ("名詞", "代名詞", "形状詞", "接尾辞"):
        if adv_noun:
            return 2.0
        if head.pos in ("動詞", "形容詞"):
            return 7.0   # 助詞の省略（支出下がって、説得力あります）
        if head.pos in ("名詞", "代名詞"):
            return 5.0   # 名詞の並び（高市官邸プラス維新 バーサス）
        return 4.0
    return 4.0


def soft_fixed_floor(text: str) -> dict:
    """なるべく切らない言い回しの中の位置 → 最低の切れにくさ。"""
    out = {}
    for w, v in SOFT_FIXED.items():
        for mt in re.finditer(re.escape(w), text):
            for i in range(mt.start() + 1, mt.end()):
                out[i] = max(out.get(i, 0.0), v)
    return out


def inner_costs(b: Bunsetsu, max_chars: int) -> dict:
    """1行に収まらない長い文節の中で、やむを得ず切る位置のコスト。"""
    costs = {}
    for p, m in zip(b.morphs, b.morphs[1:]):
        if m.start in costs:
            continue
        if p.surface in ("て", "で") and p.pos == "助詞":
            costs[m.start] = 6.0      # 見て|いらっしゃいますか
        elif m.base in FORMAL_NOUNS or m.surface in ("ん", "の"):
            costs[m.start] = 9.0
        elif p.pos == "名詞" and m.pos == "名詞":
            costs[m.start] = 9.0      # 長い複合名詞
        elif m.pos == "助詞":
            costs[m.start] = 12.0
        else:
            costs[m.start] = 15.0
    return costs
