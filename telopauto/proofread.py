"""Gemini による誤字・誤変換の校正。

v1.5 からの変更点:
・字幕ブロックではなく「文」単位で送る(改行は Gemini に任せず、後で機械的に決める)
・結果は JSON で受け取り、番号のずれや欠けを検出しやすくした
・言い換えすぎた結果(元の文と大きく違う)は採用せず元の文を残す
・校正結果をキャッシュに保存し、やり直し時や上限エラー後の再実行で同じ文を再送しない
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from difflib import SequenceMatcher
from typing import Callable, Dict, List, Optional, Sequence

Log = Callable[[str], None]

PROMPT_VERSION = "1.7"
DEFAULT_MODEL = "gemini-3.5-flash"
BATCH_SIZE = 120
# 返事が壊れていたまとまりは半分に分けて送り直す。これより少なくなったら諦める
MIN_SPLIT = 15
# 返事に入っていない文がこの割合を超えたら、壊れた返事とみなす
MAX_MISSING_RATIO = 0.2

# 元の文との類似度がこれ未満、または長さがこの範囲外なら採用しない
MIN_SIMILARITY = 0.6
LENGTH_RATIO = (0.75, 1.3)


class QuotaExceeded(Exception):
    pass


# 1分あたりの上限に当たったときに待つ回数と、1回に待つ長さの上限(秒)
QUOTA_MAX_WAITS = 6
QUOTA_MAX_DELAY = 120


def quota_retry_delay(msg: str) -> Optional[int]:
    """上限エラーの文面から、待てば再開できる秒数を読む。1日の上限など、待っても再開できないときは None。"""
    if re.search(r"PerDay|per day|daily", msg, re.IGNORECASE):
        return None
    m = re.search(r"retry(?:Delay|_delay)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE) or \
        re.search(r"retry in (\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    if m:
        delay = int(float(m.group(1))) + 2
        return delay if delay <= QUOTA_MAX_DELAY else None
    if re.search(r"PerMinute|per minute", msg, re.IGNORECASE):
        return 60
    return None


# 用語集を作るときに一度に送る文字数の上限(53分の対談で約1.6万字)
GLOSSARY_MAX_CHARS = 60000


def build_glossary_prompt(texts: Sequence[str], assist_words: Sequence[str]) -> str:
    words = "\n".join(f"・{w}" for w in assist_words) or "(なし)"
    body = "\n".join(texts)
    return f"""あなたは日本語字幕の校正者です。
次は1本の番組を音声認識で文字にしたものです。全体を読んで、人名・団体名・地名・番組名などの固有名詞の書き方をそろえるための対応表を作ってください。

【対象にするもの】
・同じ人や物を指しているのに、書き方が文によって違っているもの(例: 同じ人の名前の漢字が違う、ひらがなと漢字が混ざっている)
・音声認識の誤変換で、明らかに別の字になっている固有名詞
・下の単語リストにある語の誤変換

【対象にしないもの】
・固有名詞でない言葉
・どちらが正しいか文脈から判断できないもの
・すでに全部同じ書き方でそろっているもの

【単語リスト】
{words}

【文字起こし】
{body}

【出力】
JSON 配列だけを出力してください。各要素は {{"from": "文字起こしの中にそのまま出てくる誤った書き方", "to": "正しい書き方", "reason": "短い理由"}} です。
from は文字起こしの中の文字列と1字も違わないようにし、to は from と置き換えてそのまま文として読める形にしてください(名字だけの from に名前を足さない)。
該当が無ければ [] を出力してください。"""


def parse_glossary(text: str) -> List[dict]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    out = []
    for item in json.loads(text):
        try:
            src, dst = str(item["from"]).strip(), str(item["to"]).strip()
        except (KeyError, TypeError):
            continue
        out.append({"from": src, "to": dst, "reason": str(item.get("reason", ""))})
    return out


def usable_glossary(entries: Sequence[dict], texts: Sequence[str]) -> List[dict]:
    """置き換えても安全な対応だけを残す。"""
    joined = "\n".join(texts)
    out, seen = [], set()
    for e in entries:
        src, dst = e["from"], e["to"]
        if not src or not dst or src == dst or src in seen:
            continue
        if src not in joined:
            continue   # 文字起こしに無い書き方
        if len(src) < 2 or (len(src) <= 2 and re.fullmatch(r"[ぁ-ゖー]+", src)):
            continue   # 短いひらがなは普通の言葉に当たってしまう
        if not (0.5 <= len(dst) / len(src) <= 2.0) or _adds_words(src, dst):
            continue   # 名前に名字を足す、などの書き足し
        if not _has_proper_noun(src):
            continue   # 「部屋」「講師」のような普通の言葉を番組全体で置き換えてしまわないように
        seen.add(src)
        out.append(e)
    return out


def _has_proper_noun(text: str) -> bool:
    from .bunsetsu import analyze

    return any(m.pos == "名詞" and m.pos1 == "固有名詞" for m in analyze(text))


def _reading(text: str) -> str:
    from .bunsetsu import _tokenizer

    tk, mode = _tokenizer()
    return "".join(m.reading_form() for m in tk.tokenize(text, mode))


def _adds_words(src: str, dst: str) -> bool:
    """「あさひ」→「黒田朝日」のように、読みをそのまま含んだうえで言葉を書き足しているか。"""
    if dst.startswith(src) or dst.endswith(src):
        return len(dst) > len(src)
    a, b = _reading(src), _reading(dst)
    return len(b) >= len(a) + 2 and (b.startswith(a) or b.endswith(a))


def apply_glossary(text: str, entries: Sequence[dict]) -> str:
    """from を to に置き換える。すでに正しく書かれている to の中は置き換えない。"""
    if not entries:
        return text
    keep = sorted({e["to"] for e in entries}, key=len, reverse=True)
    srcs = sorted((e["from"] for e in entries), key=len, reverse=True)
    table = {e["from"]: e["to"] for e in entries}
    pattern = re.compile("|".join(re.escape(w) for w in keep + srcs))
    return pattern.sub(lambda m: table.get(m.group(0), m.group(0)) if m.group(0) not in keep else m.group(0), text)


def build_prompt(items: List[dict], assist_words: Sequence[str]) -> str:
    words = "\n".join(f"・{w}" for w in assist_words) or "(なし)"
    data = json.dumps(items, ensure_ascii=False)
    return f"""あなたは日本語字幕の校正者です。
音声認識で作った字幕の文章リストを校正してください。

【やること】
・誤字脱字、音声認識の誤変換の修正
・漢字/かな表記の統一

【やらないこと】
・言い換え、要約、書き言葉への変換(話し言葉・口語はそのまま)
・フィラー(えー、あの 等)の削除
・句読点(、。)の追加・削除・移動
・文の結合や分割

【表記確認用の単語リスト】
次の語は正しい表記の参考です。文脈上その語の誤変換・表記揺れと判断できる場合だけ使ってください。
{words}

【入力】
各要素の id と text を持つ JSON 配列です。
{data}

【出力】
入力と同じ件数・同じ id の JSON 配列を出力してください。
各要素は {{"id": 番号, "text": "校正後の文"}} です。修正が無い文も元の text をそのまま入れてください。
JSON 以外は出力しないでください。"""


def _cache_key(model: str, assist_words: Sequence[str], text: str) -> str:
    raw = json.dumps([PROMPT_VERSION, model, sorted(assist_words), text], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _parse(text: str) -> Dict[int, str]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    result = {}
    for item in data:
        try:
            result[int(item["id"])] = str(item["text"])
        except (KeyError, TypeError, ValueError):
            continue
    return result


def acceptable(original: str, corrected: str) -> bool:
    if not corrected.strip():
        return False
    ratio = len(corrected) / max(len(original), 1)
    if not (LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]):
        return False
    return SequenceMatcher(None, original, corrected).ratio() >= MIN_SIMILARITY


class Proofreader:
    def __init__(self, client, model: str, assist_words: Sequence[str], cache: dict, log: Log = print):
        self.client = client
        self.model = model
        self.assist_words = list(assist_words)
        self.cache = cache
        self.log = log
        self.glossary: List[dict] = []
        self.sleep = time.sleep

    def _call(self, prompt: str) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(response_mime_type="application/json")
        wait = 10
        quota_waits = 0
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                text = resp.text
                if not text:
                    raise RuntimeError("Geminiの応答が空でした")
                return text
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                    # 1分あたりの上限なら、Gemini が示す時間だけ待てばまた使える。1日の上限なら待っても無駄
                    delay = quota_retry_delay(msg)
                    if delay is None or quota_waits >= QUOTA_MAX_WAITS:
                        raise QuotaExceeded(msg) from e
                    quota_waits += 1
                    self.log(f"  Gemini の1分あたりの利用上限に達しました。{delay}秒待って続けます({quota_waits}/{QUOTA_MAX_WAITS})")
                    self.sleep(delay)
                    attempt -= 1
                    continue
                retryable = any(
                    k in msg for k in ("500", "502", "503", "504", "UNAVAILABLE", "timeout", "Timeout", "空")
                )
                if not retryable or attempt == 5:
                    raise
                self.log(f"  Geminiが混み合っています。{wait}秒後に再試行します({attempt}/5)")
                self.sleep(wait)
                wait = min(wait * 2, 120)
        raise RuntimeError("unreachable")

    def run(self, texts: List[str], on_batch_done: Optional[Callable[[], None]] = None) -> List[Optional[str]]:
        """各文の校正結果を返す。校正できなかった文は None。"""
        results: List[Optional[str]] = [None] * len(texts)
        try:
            self.glossary = self.make_glossary(texts)
        except QuotaExceeded:
            self.log("⚠️ Gemini APIの利用上限に達しました。校正せずに続行します。")
            return results
        words = self.batch_words()
        pending = []
        for i, t in enumerate(texts):
            hit = self.cache.get(_cache_key(self.model, words, t))
            if hit is not None:
                results[i] = hit
            else:
                pending.append(i)

        if len(pending) < len(texts):
            self.log(f"  保存済みの校正結果を {len(texts) - len(pending)}文 再利用しました。")
        if not pending:
            return [apply_glossary(r, self.glossary) if r is not None else None for r in results]

        queue = [pending[k : k + BATCH_SIZE] for k in range(0, len(pending), BATCH_SIZE)]
        total = len(queue)
        rejected = 0
        sent = 0
        while queue:
            idxs = queue.pop(0)
            sent += 1
            self.log(f"  Gemini校正 {sent}/{total}...")
            items = [{"id": n, "text": texts[i]} for n, i in enumerate(idxs, start=1)]
            prompt = build_prompt(items, words)
            try:
                parsed = _parse(self._call(prompt))
                missing = sum(1 for n in range(1, len(idxs) + 1) if n not in parsed)
                if missing > len(idxs) * MAX_MISSING_RATIO:
                    raise ValueError(f"{missing}文の返事がありませんでした")
            except QuotaExceeded:
                self.log("⚠️ Gemini APIの利用上限に達しました。残りの文は校正せずに続行します。")
                self.log("   時間をおいて「SRT作成」を押し直すと、校正済みの文はそのままで残りだけ校正します。")
                break
            except Exception as e:
                if len(idxs) >= MIN_SPLIT * 2:
                    half = len(idxs) // 2
                    queue[:0] = [idxs[:half], idxs[half:]]
                    total += 1
                    self.log(f"  返事が読み取れなかったので、{len(idxs)}文を半分に分けて送り直します({type(e).__name__})")
                else:
                    self.log(f"⚠️ このまとまりは校正できませんでした({type(e).__name__})。元の文のまま続行します。")
                continue

            for n, i in enumerate(idxs, start=1):
                corrected = parsed.get(n)
                if corrected is None:
                    continue
                if not acceptable(texts[i], corrected):
                    rejected += 1
                    corrected = texts[i]
                results[i] = corrected
                self.cache[_cache_key(self.model, words, texts[i])] = corrected
            if on_batch_done:
                on_batch_done()
            if queue:
                self.sleep(2)

        if rejected:
            self.log(f"  元の文から変わりすぎた校正 {rejected}件 は採用せず、元の文を残しました。")
        return [apply_glossary(r, self.glossary) if r is not None else None for r in results]

    def batch_words(self) -> List[str]:
        """文ごとの校正に渡す単語リスト(ユーザーの単語 + 用語集の正しい書き方)。"""
        words = list(self.assist_words)
        for e in self.glossary:
            if e["to"] not in words:
                words.append(e["to"])
        return words

    def make_glossary(self, texts: List[str]) -> List[dict]:
        """番組全体を一度に読ませ、固有名詞の書き方の対応表を作る(番組内で表記をそろえるため)。"""
        if not texts:
            return []
        key = "glossary:" + _cache_key(self.model, self.assist_words, "\n".join(texts))
        entries = self.cache.get(key)
        if entries is None:
            body, size = [], 0
            for t in texts:
                size += len(t) + 1
                if size > GLOSSARY_MAX_CHARS:
                    break
                body.append(t)
            self.log("  Gemini で人名・固有名詞の書き方を確認しています...")
            try:
                entries = parse_glossary(self._call(build_glossary_prompt(body, self.assist_words)))
            except QuotaExceeded:
                raise
            except Exception as e:
                self.log(f"  ⚠️ 人名・固有名詞の確認はできませんでした({type(e).__name__})。文ごとの校正は続けます。")
                return []
            self.cache[key] = entries
        entries = usable_glossary(entries, texts)
        if entries:
            self.log("  人名・固有名詞の書き方を番組全体でそろえます(違っていたら単語リストに正しい書き方を入れてください):")
            for e in entries:
                n = sum(t.count(e["from"]) for t in texts)
                self.log(f"   ・{e['from']} → {e['to']}({n}か所)")
        return entries
