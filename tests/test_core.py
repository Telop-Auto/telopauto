import json

import numpy as np
import pytest

from telopauto.align import _fill_unknown, ctc_align
from telopauto.chars import make_chars, retime, split_sentences, text_of
from telopauto.cleanup import apply_dictionary, parse_dictionary, remove_fillers
from telopauto.layout import LayoutSettings, fix_timing, split_sentence, to_srt
from telopauto.linebreak import display_len
from telopauto.pipeline import Pipeline
from telopauto.settings import Settings


# ---------------- chars ----------------

def test_retime_keeps_unchanged_timings():
    chars = make_chars("厳選かけ流し", 0.0, 6.0)
    out = retime(chars, "源泉かけ流し")
    assert text_of(out) == "源泉かけ流し"
    # 置換部分は元の2文字分の時間を使う
    assert out[0]["s"] == 0.0 and out[1]["e"] == pytest.approx(2.0)
    # 変わっていない部分はそのまま
    assert out[2:] == chars[2:]


def test_retime_insert_and_delete():
    chars = make_chars("あいうえお", 0.0, 5.0)
    out = retime(chars, "あいXうお")
    assert text_of(out) == "あいXうお"
    assert all(a["s"] <= b["s"] for a, b in zip(out, out[1:]))


def test_split_sentences():
    chars = make_chars("こんにちは。今日は?はい!", 0, 12)
    assert [text_of(s) for s in split_sentences(chars)] == ["こんにちは。", "今日は?", "はい!"]


# ---------------- cleanup ----------------

def test_fillers_removed_with_timing():
    chars = make_chars("えーっと、あの、今日はですね。", 0, 15)
    out = remove_fillers(chars, "中")
    assert text_of(out) == "今日はですね。"
    assert out[0]["s"] == pytest.approx(chars[8]["s"])


def test_dictionary_across_old_line_break():
    # v1.5 では改行後に置換していたため「厳選かけ\n流し」が置換されなかった
    d = parse_dictionary("プレミア=Premiere | 厳選かけ流し=源泉かけ流し\nアイフォン=iPhone")
    assert d == {"プレミア": "Premiere", "厳選かけ流し": "源泉かけ流し", "アイフォン": "iPhone"}
    chars = make_chars("うちは厳選かけ流しの温泉です。", 0, 10)
    assert text_of(apply_dictionary(chars, d)) == "うちは源泉かけ流しの温泉です。"


# ---------------- align ----------------

def test_ctc_align_finds_token_positions():
    V, blank = 5, 0
    T = 20
    lp = np.full((T, V), np.log(0.01))
    lp[:, blank] = np.log(0.9)
    expected = {1: (3, 5), 2: (9, 11), 3: (15, 16)}
    for tok, (a, b) in expected.items():
        lp[a:b, tok] = np.log(0.95)
        lp[a:b, blank] = np.log(0.01)
    spans = ctc_align(lp, [1, 2, 3], blank)
    assert spans == [expected[1], expected[2], expected[3]]


def test_ctc_align_repeated_tokens_need_blank():
    lp = np.log(np.full((3, 3), 1 / 3))
    assert ctc_align(lp, [1, 1, 1], 0) is None  # 3トークン+間のblank2つ=5フレーム必要
    assert ctc_align(np.log(np.full((5, 3), 1 / 3)), [1, 1, 1], 0) is not None


def test_fill_unknown_interpolates():
    chars = [{"c": c, "s": 0.0, "e": 0.0} for c in "SNSも"]
    chars[3].update(s=2.0, e=2.2)
    _fill_unknown(chars, [False, False, False, True], 1.0, 3.0)
    assert [round(c["s"], 3) for c in chars[:3]] == [1.0, 1.333, 1.667]
    assert chars[2]["e"] == pytest.approx(2.0)


# ---------------- layout ----------------

ST2 = LayoutSettings(max_chars_per_line=20, lines=2, block_max_chars=40)


def _lines(text, settings=ST2, protected=()):
    return [b["lines"] for b in split_sentence(make_chars(text, 0, 10), settings, protected)]


def test_no_break_inside_word():
    # 「入ら|ない」のような単語途中の改行をしない
    (lines,) = _lines("特に平日はほとんど予約が入らない状態が続いてるんです")
    joined = "|".join(lines)
    assert "入ら|ない" not in joined


def test_protected_word_not_split():
    (lines,) = _lines("そうですねうちはやっぱり源泉かけ流しの温泉が一番の自慢なんですけど", protected=["源泉かけ流し"])
    assert "源泉かけ流し" in lines[0]  # 登録語の途中で切れない


def test_suru_verb_not_split():
    (lines,) = _lines("スタッフさんとかお客様に協力してもらって写真を撮ってもらったり")
    assert "協力|して" not in "|".join(lines)
    assert lines == ["スタッフさんとかお客様に協力してもらって", "写真を撮ってもらったり"]


def _all_cuts(text, settings):
    """全てのテロップの区切り・改行の位置を「前|後」の形で返す。"""
    blocks = split_sentence(make_chars(text, 0, 10), settings)
    flat = "".join("".join(b["lines"]) for b in blocks)
    cuts, pos = [], 0
    for b in blocks:
        for line in b["lines"]:
            pos += len(line)
            if pos < len(flat):
                cuts.append(flat[:pos][-6:] + "|" + flat[pos:pos + 6])
    return cuts


@pytest.mark.parametrize("settings", [LayoutSettings(20, 2, 40), LayoutSettings(16, 2, 32), LayoutSettings(13, 1, 13)])
@pytest.mark.parametrize("text,bad", [
    # v2.0 の実際の SRT で言葉の途中で切れていたもの
    ("高市さんの候補者の自民党の候補者のビラだけじゃなくていったら自由にどこに置くか", ["候補|者"]),
    ("佐藤さんはこの1年をどういうふうに見ていらっしゃいますか", ["どう|いう", "ふう|に"]),
    ("今日はちょっと日本国内のことについてお話を伺っていきたいと思います", ["日本|国内", "につ|いて", "に|ついて"]),
    ("本日は高市政権から1年今後の国会はどうなるのか皆さんとお話ししていきたいと思います", ["政|権", "から|1年", "どう|なる"]),
    ("もうもうすぐ受け取られたっていうお話もあったので本当に個人としての人気みたいな", ["受け取ら|れた", "って|いう", "もう|すぐ"]),
    ("そんなに簡単にいかない野党の言うこと聞かないといけないだからここの間にすごくね", ["聞か|ない", "ない|と"]),
    ("少しずつは下がってきているとはいえやっぱり高支持率を維持しているというのが", ["とは|いえ", "と|いう"]),
    ("だんだん夏あたりからあんまり見なくなったなっていう印象だったんですけども", ["見なく|なった", "って|いう"]),
    ("非常に強気にこだわってきたというのは一種のこだわりみたいなものなんじゃないかと", ["なん|じゃない"]),
    # janome の解析の誤り(未知語・「かそう」=火葬)で切れる所が無くなり、文字の途中で切っていた例
    ("それは厳しいことも言わなきゃいけないみたいなことをはっきりおっしゃって", ["いけな|い", "なきゃ|いけ"]),
    ("基盤があるわけじゃないですかそういうのなんでやらないのって思いますけどね", ["そう|いう"]),
    ("じゃあ今週のニュース振り返っていけたらなと思うんですけど", ["いけ|たら", "て|いけ"]),
])
def test_no_break_inside_phrase(text, bad, settings):
    cuts = _all_cuts(text, settings)
    for b in bad:
        a, z = b.split("|")
        assert not any(c.split("|")[0].endswith(a) and c.split("|")[1].startswith(z) for c in cuts), (b, cuts)


def test_block_cut_prefers_clause_boundary():
    # テロップの区切りは「〜けど|」「〜ので|」を選び、「〜を|動詞」の間では替えない
    blocks = split_sentence(make_chars(
        "ただ一方でやはりその強気さがいろんなところにハレーションを生んだ党内もそうだし国会運営もそうだし", 0, 10),
        LayoutSettings(20, 2, 40))
    assert ["".join(b["lines"]) for b in blocks] == [
        "ただ一方でやはりその強気さがいろんなところにハレーションを生んだ", "党内もそうだし国会運営もそうだし"]


def test_clause_boundary_preferred_over_balance():
    # 「〜ので|そこは」:節の切れ目を優先し、「そこは」を行末に取り残さない
    (lines,) = _lines("見てから予約する人が多いのでそこはやっぱり力を入れたいところですよね")
    assert lines == ["見てから予約する人が多いので", "そこはやっぱり力を入れたいところですよね"]


def test_blocks_in_sentence_are_connected():
    from telopauto.layout import layout

    sent = make_chars("はい例えば旅館の名前と温泉女子旅とか一人旅とかターゲットに合わせたキーワードを組み合わせると拡散しやすいです", 0, 16)
    # 「一人旅とか」の後に0.8秒の間を入れる
    for c in sent[24:]:
        c["s"] += 0.8
        c["e"] += 0.8
    blocks = layout([sent], LayoutSettings(20, 1, 20))
    for a, b in zip(blocks, blocks[1:]):
        assert a["end"] == pytest.approx(b["start"])  # 同じ文の中は隙間なくつながる
    assert all(len(b["text"]) >= 8 for b in blocks)  # 極端に短いブロックを作らない


def test_sentence_inference():
    from telopauto.sentences import build_sentences

    segs = []
    t = 0.0
    for text in ["こんにちは今日はお時間いただいてありがとうございます", "そうなんですよね私もやらなきゃと思ってはいるんですけど",
                 "考えたことなかったですなんか簡単で覚えやすいのがいいですよね", "投稿もなかなか続かなくて", "ああなるほど"]:
        segs.append({"chars": make_chars(text, t, t + len(text) * 0.15)})
        t += len(text) * 0.15 + 0.1
    sents = [text_of(s) for s in build_sentences(segs)]
    assert sents[0] == "こんにちは。"
    assert sents[1] == "今日はお時間いただいてありがとうございます。"
    assert sents[2] == "そうなんですよね。"
    assert any("いるんですけど、考えたことなかったです。" in x for x in sents)  # 区間の切れ目の「けど」には読点
    # Whisperの区間の切れ目でも、言い切りの後の相づちは別の文
    assert sents[-2].startswith("投稿もなかなか続かなくて")
    assert sents[-1].startswith("ああ")


def test_filler_without_comma():
    assert text_of(remove_fillers(make_chars("あの例えばですけど地域の", 0, 3), "中")) == "例えばですけど地域の"
    assert text_of(remove_fillers(make_chars("あの店に行った", 0, 3), "中")) == "あの店に行った"


def test_comma_is_preferred_and_hidden():
    (lines,) = _lines("最近はコロナの影響もあって、やっぱりお客様の数が減ってしまって")
    assert lines[0] == "最近はコロナの影響もあって"


@pytest.mark.parametrize("lines_setting", [1, 2])
def test_layout_invariants(lines_setting):
    st = LayoutSettings(max_chars_per_line=16, lines=lines_setting, block_max_chars=40)
    text = (
        "はい、例えば旅館の名前と温泉女子旅とか一人旅とか、ターゲットに合わせたキーワードを"
        "組み合わせると拡散しやすいですし、SNSでの反応も全然違ってくると思います。"
    )
    blocks = split_sentence(make_chars(text, 0, 30), st)
    shown = "".join("".join(b["lines"]) for b in blocks)
    assert shown == text.replace("、", "").replace("。", "")
    for b in blocks:
        assert len(b["lines"]) <= lines_setting
        assert all(display_len(l) <= 16 for l in b["lines"])


def test_fix_timing_and_srt():
    blocks = [
        {"text": "こんにちは", "start": 0.0, "end": 0.3},
        {"text": "今日は", "start": 1.0, "end": 1.5},
    ]
    fixed = fix_timing(blocks)
    assert fixed[0]["end"] == pytest.approx(1.0)  # 1.5秒欲しいが次の開始で止める
    srt = to_srt(fixed)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n\n2\n")


# ---------------- pipeline ----------------

class FakeGemini:
    def __init__(self, glossary=()):
        self.calls = 0
        self.glossary_calls = 0
        self.glossary = list(glossary)
        self.models = self

    def generate_content(self, model, contents, config=None):
        if "対応表" in contents:
            self.glossary_calls += 1
            g = json.dumps(self.glossary, ensure_ascii=False)

            class G:
                text = g

            return G()
        self.calls += 1
        data = json.loads(contents[contents.index("[{"): contents.index("}]") + 2])
        out = [{"id": d["id"], "text": d["text"].replace("厳選", "源泉")} for d in data]

        class R:
            text = json.dumps(out, ensure_ascii=False)

        return R()


SEGMENTS = [
    {"start": 0.0, "end": 2.0, "text": "えー、こんにちは。"},
    {"start": 2.0, "end": 9.0, "text": "うちはやっぱり厳選かけ流しの温泉が一番の自慢なんですけど、最近は予約が少ないんです。"},
]


def _fake_transcriber(calls):
    def f(pipe):
        calls.append("t")
        return SEGMENTS

    return f


def _fake_aligner(calls):
    def f(pipe, segs):
        calls.append("a")
        return [{**s, "chars": make_chars(s["text"], s["start"], s["end"]), "aligned": True} for s in segs]

    return f


def test_pipeline_reuses_stages(tmp_path):
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"fake audio")
    logs = []
    pipe = Pipeline(str(audio), work_root=str(tmp_path / "work"), log=logs.append)
    calls = []
    gemini = FakeGemini()
    kw = dict(transcriber=_fake_transcriber(calls), aligner=_fake_aligner(calls), gemini_client=gemini,
              output_dir=str(tmp_path))

    s = Settings(user_dictionary="")
    r1 = pipe.run(s, **kw)
    assert r1.reran == ["transcribe", "align", "cleanup", "proofread", "layout"]
    assert "源泉かけ流し" in r1.srt_text  # Gemini校正が反映
    assert "えー" not in r1.srt_text
    assert gemini.calls == 1

    # 行数だけ変更 → 分割・改行だけやり直し
    s.lines = 1
    r2 = pipe.run(s, **kw)
    assert r2.reran == ["layout"]
    assert calls == ["t", "a"]
    assert gemini.calls == 1
    assert all(len(b.split("\n")) == 3 for b in r2.srt_text.strip().split("\n\n"))

    # フィラー設定を変更 → 3以降をやり直し。Gemini は保存済みの結果を再利用
    s.filler_level = "強"
    r3 = pipe.run(s, **kw)
    assert r3.reran == ["cleanup", "proofread", "layout"]
    assert gemini.calls <= 2

    # 最初からやり直し
    r4 = pipe.run(s, force=True, **kw)
    assert r4.reran[0] == "transcribe"
    assert calls == ["t", "a", "t", "a"]


def test_ctc_align_long_segment():
    # 64文字以上の区間で桁あふれして均等割りに落ちていた不具合の再発防止
    rng = np.random.default_rng(0)
    T, N, V = 1500, 180, 300
    lp = rng.standard_normal((T, V))
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    tokens = list(rng.integers(1, V, N))
    spans = ctc_align(lp, tokens, 0)
    assert spans is not None and len(spans) == N
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_filler_after_leading_space():
    # 「…どうですか? あ、それは」のように文頭に空白が残っていても「あ、」を消す
    chars = make_chars(" あ、それはいいかもしれないですね。", 0, 5)
    assert text_of(remove_fillers(chars, "中")) == "それはいいかもしれないですね。"


def test_fillers_removed_before_sentence_inference():
    # 「えっと」の途中に句読点が入ってフィラーが消えなくなる不具合の再発防止
    from telopauto.sentences import build_sentences

    f = lambda piece: remove_fillers(piece, "中", ["えっと", "ええと"])
    sents = [text_of(f(s)) for s in build_sentences([{"chars": make_chars("こんにちはえっと今日はお時間いただいて", 0, 5)}], prefilter=f)]
    assert "".join(sents).replace("。", "").replace("、", "") == "こんにちは今日はお時間いただいて"


def test_short_gap_between_sentences_is_closed():
    blocks = [
        {"text": "はい", "start": 10.0, "end": 10.3},
        {"text": "こちらこそありがとうございます", "start": 11.5, "end": 13.0},
        {"text": "長い沈黙の後", "start": 20.0, "end": 21.0},
    ]
    fixed = fix_timing(blocks)
    assert fixed[0]["end"] == pytest.approx(11.5)  # 1秒未満の隙間はつなぐ(最低表示0.8秒→10.8、隙間0.7秒)
    assert fixed[1]["end"] < 20.0  # 長い沈黙では消える


def test_filler_marks_speaker_change():
    # 「…ありますし あ でも…」の「あ」は話者交代の目印。消す前に文の切れ目として使う
    from telopauto.layout import layout
    from telopauto.sentences import build_sentences

    f = lambda piece: remove_fillers(piece, "中")
    text = "やっぱりお客様のリアルな声が一番説得力ありますしあでもそういうのお願いするのって失礼じゃないですかね"
    sents = build_sentences([{"chars": make_chars(text, 0, 10)}], prefilter=f)
    assert [text_of(s) for s in sents][0].endswith("ありますし。")
    blocks = [b["text"] for b in layout(sents, LayoutSettings(20, 1, 20))]
    assert blocks == ["やっぱりお客様のリアルな声が", "一番説得力ありますし", "でもそういうのお願いするのって", "失礼じゃないですかね"]


@pytest.mark.parametrize("settings", [LayoutSettings(20, 2, 40), LayoutSettings(16, 2, 32)])
def test_no_line_start_with_quote_to(settings):
    """「〜か|とか」「〜のか|と」で、行頭が「と」にならない(1行に入る幅のとき)。"""
    text = "いくらお金引っ張ってくるかとか道路を作るかみたいなそういうゲームになるのって"
    cuts = _all_cuts(text, settings)
    assert not any(c.split("|")[0].endswith("か") and c.split("|")[1].startswith("と") for c in cuts), cuts


def _segs(parts):
    """[(文字列, 前の区間との間の秒数)] から Whisper の区間を作る。"""
    segs, t = [], 0.0
    for text, gap in parts:
        t += gap
        segs.append({"chars": make_chars(text, t, t + len(text) * 0.12)})
        t += len(text) * 0.12
    return segs


def test_pause_does_not_split_before_continuation():
    from telopauto.sentences import build_sentences

    sents = [text_of(s) for s in build_sentences(_segs([("区長にほぼほぼなる選挙", 0), ("っていう感じなんですよね", 1.2)]))]
    assert sents == ["区長にほぼほぼなる選挙っていう感じなんですよね"]


def test_short_fragment_joins_next_sentence():
    from telopauto.sentences import build_sentences

    sents = [text_of(s) for s in build_sentences(_segs([("今の", 0), ("地域ごとに根差してそれが", 1.3)]))]
    assert sents == ["今の地域ごとに根差してそれが"]


def test_complete_sentence_is_not_joined_with_new_speaker():
    from telopauto.sentences import build_sentences

    sents = [text_of(s) for s in build_sentences(_segs([("それちょっと面白いですね", 0), ("やった方がいいでしょ", 1.2)]))]
    assert len(sents) == 2


def test_whisper_spaces_are_removed_but_english_kept():
    assert text_of(remove_fillers(make_chars("ちょっと 居心地が悪い", 0, 3), "中")) == "ちょっと居心地が悪い"
    assert text_of(remove_fillers(make_chars("Telop Design Lab を使う", 0, 3), "中")) == "Telop Design Lab を使う"


def test_demonstrative_fillers_only_when_pointing_at_nothing():
    from telopauto.cleanup import remove_fillers_text as r

    assert r("こう全然美味しくいただきました", "中") == "全然美味しくいただきました"
    assert r("いや、その もちろん日本の政党です", "中") == "いや、もちろん日本の政党です"
    assert r("そのグイグイ来てほしい", "中") == "グイグイ来てほしい"
    assert r("そんなその造反した人たちに", "中") == "そんな造反した人たちに"
    for keep in ["その人がいなくなっても", "そのくらいしないと", "こういうことやってます", "こうやって反対意見を言った",
                 "その4人の方は", "あの店に行った", "その後首長になって", "そのまま帰った", "こうして見ると", "向こうの人は"]:
        assert r(keep, "中") == keep
    assert r("こう全然美味しく", "弱") == "こう全然美味しく"


def test_glossary_is_applied_safely():
    from telopauto.proofread import apply_glossary, usable_glossary

    texts = ["大門幸江さんという方です", "大門幸恵さんは", "あさひさんが走った", "黒田朝日さん"]
    entries = usable_glossary([
        {"from": "大門幸江", "to": "大門幸恵"},
        {"from": "あさひ", "to": "黒田朝日"},      # 名前を書き足すものは使わない
        {"from": "存在しない", "to": "何か"},
        {"from": "方です", "to": "日です"},          # 固有名詞でない言葉は使わない
    ], texts)
    assert [e["from"] for e in entries] == ["大門幸江"]
    assert apply_glossary("大門幸江さんと大門幸恵さん", entries) == "大門幸恵さんと大門幸恵さん"
    # 正しい書き方の中に誤った書き方が含まれていても二重に置き換えない
    assert apply_glossary("船田元さん", [{"from": "船田", "to": "船田元"}]) == "船田元さん"


def test_proofread_unifies_names_across_batches():
    from telopauto import proofread
    from telopauto.proofread import Proofreader

    texts = [f"{i}番目の話で大門幸江さんが話した" for i in range(proofread.BATCH_SIZE + 5)] + ["大門幸恵さん"]
    gemini = FakeGemini(glossary=[{"from": "大門幸江", "to": "大門幸恵", "reason": "同じ人"}])
    logs = []
    out = Proofreader(gemini, "m", [], {}, logs.append).run(texts)
    assert all("大門幸江" not in t for t in out)
    assert gemini.glossary_calls == 1 and gemini.calls == 2
    assert any("大門幸江 → 大門幸恵" in l for l in logs)


MINUTE_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota. Please retry in 41.5s.', "
              "'details': [{'violations': [{'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}, "
              "{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '41s'}]}}")
DAY_429 = MINUTE_429.replace("PerMinute", "PerDay")


def test_quota_retry_delay():
    from telopauto.proofread import quota_retry_delay

    assert quota_retry_delay(MINUTE_429) == 43
    assert quota_retry_delay(DAY_429) is None
    assert quota_retry_delay("429 RESOURCE_EXHAUSTED") is None


class LimitedGemini(FakeGemini):
    """最初の proofread 呼び出しの前に、1分あたりの上限エラーを n 回返す。"""

    def __init__(self, errors, **kw):
        super().__init__(**kw)
        self.errors = list(errors)

    def generate_content(self, model, contents, config=None):
        if self.errors and "対応表" not in contents:
            raise RuntimeError(self.errors.pop(0))
        return super().generate_content(model, contents, config)


def test_proofread_waits_out_per_minute_limit():
    from telopauto.proofread import Proofreader

    gemini = LimitedGemini([MINUTE_429, MINUTE_429])
    pr = Proofreader(gemini, "m", [], {}, lambda m: None)
    slept = []
    pr.sleep = slept.append
    out = pr.run(["厳選かけ流し"] * 3)
    assert out == ["源泉かけ流し"] * 3 and slept.count(43) == 2


def test_proofread_stops_on_daily_limit_but_unifies_names():
    from telopauto.proofread import Proofreader

    gemini = LimitedGemini([DAY_429], glossary=[{"from": "大門幸江", "to": "大門幸恵"}])
    pr = Proofreader(gemini, "m", [], {}, lambda m: None)
    pr.sleep = lambda s: None
    out = pr.run(["大門幸江さんです"])
    assert out == [None] and pr.glossary


def test_version_update_does_not_resend_to_gemini(tmp_path, monkeypatch):
    """版が上がって整形をやり直しても、文が同じなら Gemini には送り直さない(無料枠の節約)。"""
    import telopauto.pipeline as pl

    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"fake audio")
    pipe = Pipeline(str(audio), work_root=str(tmp_path / "work"), log=lambda m: None)
    gemini = FakeGemini()
    kw = dict(transcriber=_fake_transcriber([]), aligner=_fake_aligner([]), gemini_client=gemini,
              output_dir=str(tmp_path))
    s = Settings(user_dictionary="")
    r1 = pipe.run(s, **kw)
    assert gemini.calls == 1 and gemini.glossary_calls == 1

    monkeypatch.setattr(pl, "__version__", "99.0.0")
    r2 = pipe.run(s, **kw)
    assert "cleanup" in r2.reran and "proofread" in r2.reran
    assert gemini.calls == 1 and gemini.glossary_calls == 1
    assert r2.srt_text == r1.srt_text


def test_broken_reply_is_split_and_resent():
    from telopauto import proofread
    from telopauto.proofread import Proofreader

    class Flaky(FakeGemini):
        def generate_content(self, model, contents, config=None):
            if "対応表" not in contents and contents.count('"id"') > proofread.BATCH_SIZE // 2 + 1:   # 指示文の例にも1つある
                self.calls += 1

                class Bad:
                    text = "[{\"id\": 1, \"text\": \"途中で切れた"

                return Bad()
            return super().generate_content(model, contents, config)

    gemini = Flaky()
    pr = Proofreader(gemini, "m", [], {}, lambda m: None)
    pr.sleep = lambda s: None
    out = pr.run(["厳選かけ流し"] * proofread.BATCH_SIZE)
    assert out == ["源泉かけ流し"] * proofread.BATCH_SIZE
    assert gemini.calls == 3   # 壊れた1回 + 半分ずつ2回


def test_fast_telops_are_merged_with_neighbor():
    from telopauto.layout import merge_fast_blocks

    s = LayoutSettings(20, 2, 40)
    blocks = [
        {"text": "見たことないですね", "start": 0.0, "end": 0.62, "sent": 0},
        {"text": "メディアとかで", "start": 0.62, "end": 3.3, "sent": 1},
        {"text": "次の話です", "start": 5.0, "end": 6.0, "sent": 2},
    ]
    out = merge_fast_blocks(blocks, s)
    assert [b["text"] for b in out] == ["見たことないですね\nメディアとかで", "次の話です"]
    assert out[0]["start"] == 0.0 and out[0]["end"] == 3.3
    # 間があいていればまとめない
    blocks[1]["start"] = 1.5
    assert len(merge_fast_blocks(blocks, s)) == 3
    # 1行の設定では、別の文どうしはまとめない
    assert len(merge_fast_blocks(blocks[:1] + [dict(blocks[1], start=0.62)], LayoutSettings(20, 1, 20))) == 2


def test_names_with_same_reading_are_unified():
    from telopauto.names import unify_names

    texts = ["続いて大門幸恵さんという方ですね", "そして黒田朝日さん無所属なんですけども", "山形健一さんという方で",
             "じゃあ大門幸江さんね", "黒田あさひさん暮らせる新宿", "山形圭一さん日本のために", "吉住健一さんが出ています"]
    out, changes, review = unify_names(texts)
    assert out[3] == "じゃあ大門幸恵さんね" and out[4] == "黒田朝日さん暮らせる新宿"
    assert out[5] == texts[5]                      # 読みが違うのでそろえない
    assert ("大門幸江", "大門幸恵") in changes
    assert review == [["山形健一", "山形圭一"]]
    assert unify_names(["こんにちは"]) == (["こんにちは"], [], [])
