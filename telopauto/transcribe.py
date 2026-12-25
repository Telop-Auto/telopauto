"""Whisper による文字起こし。

標準は faster-whisper(CTranslate2)。モデルは OpenAI の Whisper と同じ重みで、
openai-whisper より高速。Colab に最初から入っている PyTorch / NumPy を
入れ替えないため、セッションの再起動が不要。

万一 faster-whisper が GPU で動かない場合は、Colab 標準の transformers で
同じ Whisper モデルを動かす方式に自動で切り替える。

戻り値は [{"start": 秒, "end": 秒, "text": 本文}] のリスト。
"""

from __future__ import annotations

import gc
import glob
import importlib
import os
import subprocess
import sys
from typing import Callable, List

import numpy as np

from .audio import SAMPLE_RATE

Log = Callable[[str], None]


CUBLAS12_PKG = "nvidia-cublas-cu12"


def _cuda_lib_dirs(pkg: str) -> List[str]:
    try:
        mod = importlib.import_module(pkg)
    except Exception:
        return []
    return [os.path.join(base, "lib") for base in getattr(mod, "__path__", [])]


def _has_cublas12() -> bool:
    return any(glob.glob(os.path.join(d, "libcublas.so.12*")) for d in _cuda_lib_dirs("nvidia.cublas"))


def _ensure_cublas12(log: Log) -> None:
    """faster-whisper(CTranslate2)は CUDA 12 の cuBLAS(libcublas.so.12)を使う。

    Colab の PyTorch が CUDA 13 版になると、この部品が入っていない。
    無ければ pip で入れる(CUDA 13 の部品とは別の場所に入るので、PyTorch には影響しない)。
    """
    if _has_cublas12():
        return
    log("  文字起こし用の部品(CUDA 12 の cuBLAS)を入れています...(初回のみ・1分ほど)")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", CUBLAS12_PKG],
        check=True,
        capture_output=True,
    )
    importlib.invalidate_caches()
    for name in [m for m in sys.modules if m == "nvidia.cublas" or m.startswith("nvidia.cublas.")]:
        del sys.modules[name]


def _preload_cuda_libs(log: Log = print) -> None:
    """pip で入っている cuBLAS / cuDNN を先に読み込む。

    CTranslate2 が「libcublas.so.12 / libcudnn_ops.so.9 が見つからない」で落ちるのを防ぐ。
    依存される側(cublasLt など)から読めるよう、読めなかったものはもう一度試す。
    """
    import ctypes

    try:
        _ensure_cublas12(log)
    except Exception as e:  # 入れられなくても、下の読み込みと transformers 版で続ける
        log(f"  ⚠️ cuBLAS 12 を入れられませんでした({type(e).__name__})")
    libs = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        for d in _cuda_lib_dirs(pkg):
            libs += sorted(glob.glob(os.path.join(d, "lib*.so*")))
    for _ in range(2):
        rest = []
        for so in libs:
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                rest.append(so)
        libs = rest
        if not libs:
            break


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _transcribe_faster_whisper(audio, model_size, device, log: Log) -> List[dict]:
    from faster_whisper import WhisperModel

    if device == "cuda":
        _preload_cuda_libs(log)
    compute_type = "float16" if device == "cuda" else "int8"
    log(f"Whisperモデル({model_size})を読み込んでいます...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    try:
        segments, info = model.transcribe(
            audio,
            language="ja",
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        out = []
        total = max(info.duration, 1e-6)
        last_report = 0.0
        for seg in segments:
            text = seg.text.strip()
            if text:
                out.append({"start": float(seg.start), "end": float(seg.end), "text": text})
            if seg.end - last_report >= 60 or seg.end >= total:
                last_report = seg.end
                log(f"  文字起こし中... {min(seg.end / total, 1.0) * 100:.0f}%")
        return out
    finally:
        del model
        _free_gpu()


def _transcribe_transformers(audio, model_size, device, log: Log) -> List[dict]:
    import torch
    from transformers import pipeline

    log(f"Whisperモデル({model_size}・transformers版)を読み込んでいます...")
    dtype = torch.float16 if device == "cuda" else torch.float32
    kwargs = dict(model=f"openai/whisper-{model_size}", device=0 if device == "cuda" else -1)
    try:
        asr = pipeline("automatic-speech-recognition", dtype=dtype, **kwargs)
    except TypeError:  # 古い transformers
        asr = pipeline("automatic-speech-recognition", torch_dtype=dtype, **kwargs)
    try:
        result = None
        # T4(15GB)では batch_size=8 でメモリが足りないことがあるので、足りなければ減らしてやり直す
        for batch_size in (8, 4, 2, 1):
            try:
                result = asr(
                    {"raw": audio, "sampling_rate": SAMPLE_RATE},
                    chunk_length_s=30,
                    batch_size=batch_size,
                    return_timestamps=True,
                    generate_kwargs={"language": "ja", "task": "transcribe"},
                )
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
            # except を抜けてから解放する(例外が途中のテンソルを掴んだままになるため)
            _free_gpu()
            log(f"  GPU のメモリが足りないため、一度に処理する量を減らしてやり直します(batch {batch_size // 2})")
        out = []
        duration = len(audio) / SAMPLE_RATE
        for ch in result.get("chunks", []):
            start, end = ch["timestamp"]
            start = float(start or 0.0)
            end = float(end if end is not None else duration)
            text = ch["text"].strip()
            if text:
                out.append({"start": start, "end": max(end, start), "text": text})
        return out
    finally:
        del asr
        _free_gpu()


def transcribe(audio: np.ndarray, model_size: str, device: str, log: Log = print) -> List[dict]:
    _free_gpu()  # 前回エラーで止まったときの残りを解放してから読み込む
    try:
        segments = _transcribe_faster_whisper(audio, model_size, device, log)
        log(f"文字起こし完了(faster-whisper):{len(segments)}区間")
        return segments
    except Exception as e:  # GPUライブラリの不整合など
        log(f"⚠️ faster-whisper で処理できませんでした({type(e).__name__}: {e})")
        log("   transformers 版に切り替えて続行します。")
        _free_gpu()
    segments = _transcribe_transformers(audio, model_size, device, log)
    log(f"文字起こし完了(transformers):{len(segments)}区間")
    return segments
