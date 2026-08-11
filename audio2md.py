#!/usr/bin/env python3
"""audio2md — 任意音频文件转 Markdown 文本

技术链: ffmpeg 提取音频 → FunASR chunked 转录 → 短语级 Markdown

用法:
    python3 audio2md.py speech.mp3
    python3 audio2md.py speech.mp3 -o report.md
    python3 audio2md.py speech.mp3 --chunk-duration 120 --force
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# FunASR guard
# ---------------------------------------------------------------------------

try:
    from funasr import AutoModel
except ImportError as exc:
    AutoModel = None
    _FUNASR_IMPORT_ERROR = exc
else:
    _FUNASR_IMPORT_ERROR = None


def _ensure_funasr() -> None:
    if AutoModel is not None:
        return
    sys.exit(
        "FunASR 未安装。请运行:\n"
        "  pip install funasr\n"
        f"导入错误: {_FUNASR_IMPORT_ERROR}"
    )


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.environ.get("FUNASR_MODEL", "paraformer-zh")
DEFAULT_VAD_MODEL = os.environ.get("FUNASR_VAD_MODEL", "fsmn-vad")
DEFAULT_PUNC_MODEL = os.environ.get("FUNASR_PUNC_MODEL", "ct-punc")

CJK_PUNCT = set("，。？！、；：""''（）【】…—～·《》〈〉「」『』")
LATIN_PUNCT = set(",.?!;:\"'()[]{}—–-…~/<>")
ALL_PUNCT = CJK_PUNCT | LATIN_PUNCT


# ===================================================================
# Part 1 — chunked 转录（来自 transcribe_chunked.py）
# ===================================================================


def extract_audio(audio_path: Path, dest: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(audio_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def detect_silences(
    audio_path: Path,
    min_duration: float = 0.8,
    threshold: int = -35,
) -> list[tuple[float, float]]:
    cmd = [
        "ffmpeg", "-i", str(audio_path), "-af",
        f"silencedetect=noise={threshold}dB:d={min_duration}",
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stderr = result.stderr
    silences = []
    starts = re.findall(r"silence_start: ([\d.]+)", stderr)
    ends = re.findall(r"silence_end: ([\d.]+)", stderr)
    for s, e in zip(starts, ends):
        silences.append((float(s), float(e)))
    if len(starts) > len(ends) and starts:
        silences.append((float(starts[-1]), float("inf")))
    return silences


def find_split_points(
    silences: list[tuple[float, float]],
    audio_duration: float,
    target_chunk: float = 60.0,
    min_chunk: float = 20.0,
) -> list[float]:
    if not silences:
        points = []
        t = target_chunk
        while t < audio_duration - min_chunk:
            points.append(t)
            t += target_chunk
        return points
    split_points = []
    last_split = 0.0
    for s_start, s_end in silences:
        elapsed = s_start - last_split
        if elapsed >= target_chunk * 0.7:
            mid = (s_start + min(s_end, s_start + 2.0)) / 2.0
            split_points.append(mid)
            last_split = mid
        elif elapsed >= target_chunk * 1.5:
            mid = (s_start + min(s_end, s_start + 2.0)) / 2.0
            split_points.append(mid)
            last_split = mid
    return split_points


def extract_chunk(audio_path: Path, start: float, end: float, dest: Path) -> None:
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(audio_path),
        "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _is_punct(ch: str) -> bool:
    return ch in ALL_PUNCT


def normalize_chunk_result(
    payload: object,
    time_offset: float,
) -> tuple[list[dict], str]:
    words: list[dict] = []
    blocks = payload if isinstance(payload, list) else [payload]
    full_text = ""
    for block in blocks:
        if not isinstance(block, dict):
            continue
        text = str(block.get("text", "")).strip()
        timestamps = block.get("timestamp", [])
        if not text or not timestamps:
            continue
        full_text += text
        token_spans: list[tuple[float, float]] = []
        for item in timestamps:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            st, et = float(item[0]), float(item[1])
            if st > 50 or et > 50:
                st /= 1000.0
                et /= 1000.0
            token_spans.append((st + time_offset, et + time_offset))
        if not token_spans:
            continue
        speech_chars = [ch for ch in text if not ch.isspace() and not _is_punct(ch)]
        n_ts = len(token_spans)
        n_speech = len(speech_chars)
        if n_speech == 0:
            continue
        if abs(n_ts - n_speech) > n_ts * 0.1:
            all_chars = [ch for ch in text if not ch.isspace()]
            for idx, (st, et) in enumerate(token_spans):
                ch = all_chars[idx] if idx < len(all_chars) else ""
                if ch:
                    words.append({
                        "type": "word", "text": ch,
                        "start": round(st, 3), "end": round(et, 3),
                        "speaker_id": None,
                    })
            continue
        ts_idx = 0
        text_no_space = [ch for ch in text if not ch.isspace()]
        for ch in text_no_space:
            if _is_punct(ch):
                if words:
                    words[-1]["text"] += ch
                    words[-1]["end"] = max(
                        words[-1]["end"],
                        token_spans[min(ts_idx, n_ts - 1)][0] if ts_idx < n_ts else words[-1]["end"],
                    )
                continue
            if ts_idx < n_ts:
                st, et = token_spans[ts_idx]
                words.append({
                    "type": "word", "text": ch,
                    "start": round(st, 3), "end": round(et, 3),
                    "speaker_id": None,
                })
                ts_idx += 1
            else:
                if words:
                    words[-1]["text"] += ch
    return words, full_text


def run_transcription(
    audio_path: Path,
    cache_dir: Path,
    model_name: str = DEFAULT_MODEL,
    vad_model: str | None = DEFAULT_VAD_MODEL,
    punc_model: str | None = DEFAULT_PUNC_MODEL,
    chunk_duration: float = 60.0,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    _ensure_funasr()

    cache_dir.mkdir(parents=True, exist_ok=True)
    json_path = cache_dir / f"{audio_path.stem}.json"

    if json_path.exists() and not force:
        if verbose:
            print(f"[audio2md] 使用缓存: {json_path.name}")
        return json_path

    t0 = time.time()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        wav_path = tmp / f"{audio_path.stem}.wav"

        if verbose:
            print(f"[audio2md] 提取音频 → {audio_path.name}", flush=True)
        extract_audio(audio_path, wav_path)
        duration = get_audio_duration(wav_path)
        size_mb = wav_path.stat().st_size / (1024 * 1024)

        if verbose:
            print(f"[audio2md] 音频: {size_mb:.1f} MB, 时长 {duration:.0f}s", flush=True)
            print(f"[audio2md] 检测静音边界…", flush=True)

        silences = detect_silences(wav_path)
        split_points = find_split_points(silences, duration, target_chunk=chunk_duration)
        boundaries = [0.0] + split_points + [duration]
        chunks = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

        if verbose:
            print(f"[audio2md] 分为 {len(chunks)} 个 chunk（目标 {chunk_duration}s）", flush=True)

        kwargs: dict = {"model": model_name}
        if vad_model:
            kwargs["vad_model"] = vad_model
        if punc_model:
            kwargs["punc_model"] = punc_model
        model = AutoModel(**kwargs)

        all_words: list[dict] = []
        all_raw = []
        prev_end: float | None = None

        for i, (cs, ce) in enumerate(chunks):
            chunk_path = tmp / f"chunk_{i:04d}.wav"
            extract_chunk(wav_path, cs, ce, chunk_path)

            if verbose:
                print(
                    f"  [{i+1}/{len(chunks)}] {cs:.0f}s – {ce:.0f}s "
                    f"({ce - cs:.0f}s)",
                    flush=True,
                )

            raw = model.generate(input=str(chunk_path), batch_size_s=300)
            all_raw.append({"chunk_start": cs, "chunk_end": ce, "result": raw})
            chunk_words, _ = normalize_chunk_result(raw, time_offset=cs)

            if chunk_words:
                if prev_end is not None and chunk_words[0]["start"] > prev_end:
                    all_words.append({
                        "type": "spacing", "text": "",
                        "start": round(prev_end, 3),
                        "end": round(chunk_words[0]["start"], 3),
                        "speaker_id": None,
                    })
                all_words.extend(chunk_words)
                prev_end = chunk_words[-1]["end"]

            chunk_path.unlink()

    all_words.sort(key=lambda w: (w["start"], w["end"]))

    payload = {
        "provider": "funasr_chunked",
        "model": model_name,
        "audio_duration": duration,
        "num_chunks": len(chunks),
        "words": all_words,
    }

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    dt = time.time() - t0
    word_count = sum(1 for w in all_words if w.get("type") == "word")

    if verbose:
        kb = json_path.stat().st_size / 1024
        print(f"[audio2md] 转录完成 → {json_path.name} ({kb:.0f} KB, {word_count} 词, {dt:.0f}s)")

    return json_path


# ===================================================================
# Part 2 — 打包为 Markdown（来自 pack_transcripts.py）
# ===================================================================


def _fmt_time(seconds: float) -> str:
    return f"{seconds:06.2f}"


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m}m {s:04.1f}s"


def group_into_phrases(
    words: list[dict],
    silence_threshold: float = 0.5,
) -> list[dict]:
    phrases: list[dict] = []
    current_words: list[dict] = []
    current_start: float | None = None
    current_speaker: str | None = None

    def flush() -> None:
        nonlocal current_words, current_start, current_speaker
        if not current_words:
            return
        text_parts = []
        for w in current_words:
            t = w.get("type", "word")
            raw = (w.get("text") or "").strip()
            if not raw:
                continue
            if t == "audio_event":
                if not raw.startswith("("):
                    raw = f"({raw})"
            text_parts.append(raw)
        if not text_parts:
            current_words, current_start, current_speaker = [], None, None
            return
        text = " ".join(text_parts)
        text = text.replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
        end_time = current_words[-1].get("end", current_words[-1].get("start", current_start or 0.0))
        phrases.append({
            "start": current_start,
            "end": end_time,
            "text": text,
            "speaker_id": current_speaker,
        })
        current_words, current_start, current_speaker = [], None, None

    prev_end: float | None = None

    for w in words:
        t = w.get("type", "word")
        if t == "spacing":
            start = w.get("start")
            end = w.get("end")
            if start is not None and end is not None and end - start >= silence_threshold:
                flush()
            continue
        start = w.get("start")
        if start is None:
            continue
        speaker = w.get("speaker_id")
        if current_speaker is not None and speaker is not None and speaker != current_speaker:
            flush()
        if prev_end is not None and start - prev_end >= silence_threshold:
            flush()
        if current_start is None:
            current_start = start
            current_speaker = speaker
        current_words.append(w)
        prev_end = w.get("end", start)

    flush()
    return phrases


def render_markdown(
    name: str,
    phrases: list[dict],
    silence_threshold: float,
) -> str:
    if not phrases:
        duration = 0.0
    else:
        duration = phrases[-1]["end"] - phrases[0]["start"]

    lines = [
        f"# {name}",
        "",
        f"转录时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"时长: {_fmt_duration(duration)}",
        f"短语数: {len(phrases)}（分段阈值 ≥ {silence_threshold:.1f}s 停顿）",
        "",
        "---",
        "",
    ]

    for p in phrases:
        tag = f"[{_fmt_time(p['start'])}-{_fmt_time(p['end'])}]"
        lines.append(f"{tag}  {p['text']}")

    return "\n".join(lines) + "\n"


def json_to_markdown(
    json_path: Path,
    output_path: Path,
    silence_threshold: float = 0.5,
) -> Path:
    data = json.loads(json_path.read_text())
    words = data.get("words", [])
    phrases = group_into_phrases(words, silence_threshold)
    md = render_markdown(json_path.stem, phrases, silence_threshold)
    output_path.write_text(md)
    return output_path


# ===================================================================
# Part 3 — CLI
# ===================================================================


def main() -> None:
    ap = argparse.ArgumentParser(
        description="audio2md — 任意音频文件转 Markdown 文本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python3 audio2md.py speech.mp3
  python3 audio2md.py speech.mp3 -o report.md
  python3 audio2md.py recording.m4a --chunk-duration 90 --force
        """.strip(),
    )
    ap.add_argument("audio", type=Path, help="音频文件路径（MP3 / WAV / M4A / AAC 等）")
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="输出 Markdown 路径（默认: <音频文件名>.md）",
    )
    ap.add_argument(
        "--cache-dir", type=Path, default=None,
        help="转录缓存目录（默认: <音频文件所在目录>/.audio2md_cache）",
    )
    ap.add_argument(
        "--chunk-duration", type=float, default=60.0,
        help="分块转录的目标时长，秒（默认: 60）",
    )
    ap.add_argument(
        "--silence-threshold", type=float, default=0.5,
        help="短语分段静音阈值，秒（默认: 0.5）",
    )
    ap.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"FunASR 模型名（默认: {DEFAULT_MODEL}）",
    )
    ap.add_argument(
        "--force", action="store_true",
        help="强制重新转录，忽略缓存",
    )
    args = ap.parse_args()

    audio_path = args.audio.resolve()
    if not audio_path.exists():
        sys.exit(f"文件不存在: {audio_path}")

    cache_dir = (args.cache_dir or (audio_path.parent / ".audio2md_cache")).resolve()
    output_path = (args.output or (audio_path.parent / f"{audio_path.stem}.md")).resolve()

    print(f"[audio2md] 输入: {audio_path.name}")
    print(f"[audio2md] 输出: {output_path}")
    print()

    json_path = run_transcription(
        audio_path=audio_path,
        cache_dir=cache_dir,
        model_name=args.model,
        chunk_duration=args.chunk_duration,
        force=args.force,
    )

    print()
    print(f"[audio2md] 生成 Markdown…", flush=True)
    json_to_markdown(json_path, output_path, silence_threshold=args.silence_threshold)

    kb = output_path.stat().st_size / 1024
    print(f"[audio2md] 完成 → {output_path} ({kb:.0f} KB)")


if __name__ == "__main__":
    main()
